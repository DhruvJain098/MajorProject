import argparse
import ast
import csv
import os
import random
import sys
import traceback
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from torch.optim import AdamW


DATA_DIR = Path("CUAD_v1")
MASTER_CSV = DATA_DIR / "master_clauses.csv"
TXT_DIR = DATA_DIR / "full_contract_txt"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--max-rows', type=int, default=None, help='Max rows from master CSV to use')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--model-name', type=str, default='Rakib/roberta-base-on-cuad')
    p.add_argument('--output-dir', type=str, default='roberta-cuad-finetuned-cuadv1')
    return p.parse_args()


def find_text_file(filename_base: str):
    if not TXT_DIR.exists():
        return None
    candidates = [filename_base, Path(filename_base).stem]
    for cand in candidates:
        for ext in (".txt", ".pdf.txt", ".pdf"):
            p = TXT_DIR / (cand + ext)
            if p.exists():
                return p
    for p in TXT_DIR.iterdir():
        if p.name.startswith(filename_base) or p.name.startswith(Path(filename_base).stem):
            return p
    return None


def parse_answer_cell(cell: str):
    if cell is None:
        return None
    cell = str(cell).strip()
    if not cell or cell in ("[]", "['']"):
        return None
    try:
        if cell.startswith("["):
            val = ast.literal_eval(cell)
            if isinstance(val, (list, tuple)) and len(val) > 0:
                return str(val[0])
        return cell
    except Exception:
        return cell


def build_examples(max_rows=None):
    examples = []
    with open(MASTER_CSV, newline='', encoding='utf-8', errors='replace') as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            filename = row.get('Filename') or row.get('File') or f'row{i}'
            txt_path = find_text_file(filename)
            context = ""
            if txt_path:
                try:
                    context = txt_path.read_text(encoding='utf-8', errors='ignore')
                except Exception:
                    context = ""
            for key, val in row.items():
                if not key or not key.endswith('-Answer'):
                    continue
                q = key.replace('-Answer', '').strip()
                ans = parse_answer_cell(val)
                if not ans:
                    continue
                start = context.find(ans) if context else -1
                if start == -1:
                    start = context.lower().find(ans.lower()) if context else -1
                if start == -1:
                    continue
                ex = {
                    'id': f"{i}-{q}",
                    'title': filename,
                    'context': context,
                    'question': q,
                    'answers': {'text': [ans], 'answer_start': [start]},
                }
                examples.append(ex)
    return examples


class QADataset(Dataset):
    def __init__(self, features):
        # features: list of dicts with tensors: input_ids, attention_mask, start_positions, end_positions
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]


def prepare_features(examples, tokenizer, max_length=384, doc_stride=128):
    """Convert examples to tokenized features with start/end token positions (no sliding windows for speed)."""
    features = []
    for ex in examples:
        encoding = tokenizer(
            ex['question'], ex['context'],
            truncation='only_second',
            max_length=max_length,
            return_offsets_mapping=True,
            padding='max_length',
        )

        input_ids = torch.tensor(encoding['input_ids'], dtype=torch.long)
        attention_mask = torch.tensor(encoding['attention_mask'], dtype=torch.long)
        offsets = encoding['offset_mapping']
        
        # determine which tokens belong to the context
        seq_ids = None
        try:
            seq_ids = encoding.sequence_ids()
        except Exception:
            seq_ids = [None] * len(offsets)
        
        answer_text = ex['answers']['text'][0]
        answer_start_char = ex['answers']['answer_start'][0]
        answer_end_char = answer_start_char + len(answer_text)

        # find token indices of answer span in this example
        token_start_index = 0
        token_end_index = 0
        for idx_tok, (ofs_start, ofs_end) in enumerate(offsets):
            # only consider tokens from the context (sequence id == 1)
            if seq_ids is not None and seq_ids[idx_tok] != 1:
                continue
            if ofs_start <= answer_start_char < ofs_end:
                token_start_index = idx_tok
            if ofs_start < answer_end_char <= ofs_end:
                token_end_index = idx_tok
        
        features.append({
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'start_positions': torch.tensor(token_start_index, dtype=torch.long),
            'end_positions': torch.tensor(token_end_index, dtype=torch.long),
        })
    return features


def collate_fn(batch):
    input_ids = torch.stack([b['input_ids'] for b in batch])
    attention_mask = torch.stack([b['attention_mask'] for b in batch])
    start_positions = torch.stack([b['start_positions'] for b in batch])
    end_positions = torch.stack([b['end_positions'] for b in batch])
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'start_positions': start_positions,
        'end_positions': end_positions,
    }


def train(examples, model_name='Rakib/roberta-base-on-cuad', output_dir='roberta-cuad-finetuned-cuadv1', epochs=2, batch_size=8):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    random.shuffle(examples)
    n = len(examples)
    split = int(n * 0.9)
    train_ex = examples[:split]
    val_ex = examples[split:]

    # prepare tokenized features with sliding windows to correctly map answer spans
    print('Preparing tokenized features (this may take a moment)...')
    train_features = prepare_features(train_ex, tokenizer)
    val_features = prepare_features(val_ex, tokenizer)

    train_ds = QADataset(train_features)
    val_ds = QADataset(val_features)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    optim = AdamW(model.parameters(), lr=3e-5)

    model.train()
    total_batches = len(train_loader)
    total_steps = max(1, total_batches * epochs)
    step_counter = 0
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, batch in enumerate(train_loader):
            optim.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            try:
                outputs = model(**inputs)
            except Exception:
                print('Error during model forward/backward:')
                traceback.print_exc()
                return
            loss = outputs.loss
            loss.backward()
            optim.step()
            total_loss += loss.item()
            step_counter += 1
            epoch_pct = (batch_idx + 1) / max(1, total_batches) * 100
            overall_pct = step_counter / total_steps * 100
            print(
                f'Epoch {epoch+1}/{epochs} - batch {batch_idx+1}/{total_batches} '
                f'({epoch_pct:.1f}% epoch, {overall_pct:.1f}% total) - loss: {loss.item():.4f}',
                end='\r'
            )
        print(f'\nEpoch {epoch+1}/{epochs} - total loss: {total_loss:.4f}')

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print('Saved model to', output_dir)
    print('Training completed successfully')


def main():
    args = parse_args()
    print('Building examples from', MASTER_CSV)
    examples = build_examples(max_rows=args.max_rows)
    print('Found', len(examples), 'QA examples (answer spans matched in text)')
    if len(examples) < 10:
        print('Not enough matched examples to train. Exiting.')
        return
    train(examples, model_name=args.model_name, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
