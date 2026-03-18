import re
import string
import torch
from collections import Counter
from transformers import pipeline
from finetune_cuad_from_master import build_examples

MODEL_DIR = 'roberta-cuad-finetuned-cuadv1'


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        return text.translate(str.maketrans('', '', string.punctuation))

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return (2 * precision * recall) / (precision + recall)


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def main(max_rows=None, sample_limit=None):
    examples = build_examples(max_rows=max_rows)
    if not examples:
        print('No examples found.')
        return

    # split 90/10 as in training
    n = len(examples)
    split = int(n * 0.9)
    val_ex = examples[split:]
    if sample_limit:
        val_ex = val_ex[:sample_limit]

    device = 0 if torch.cuda.is_available() else -1
    nlp = pipeline('question-answering', model=MODEL_DIR, tokenizer=MODEL_DIR, device=device)

    total_em = 0
    total_f1 = 0.0
    count = 0

    for ex in val_ex:
        q = ex['question']
        ctx = ex['context']
        gt = ex['answers']['text'][0]
        try:
            out = nlp(question=q, context=ctx)
        except Exception as e:
            print('Inference error, skipping:', e)
            continue
        pred = out.get('answer', '') or ''
        em = 1 if exact_match_score(pred, gt) else 0
        f1 = f1_score(pred, gt)
        total_em += em
        total_f1 += f1
        count += 1

    if count == 0:
        print('No predictions.')
        return

    em_pct = 100.0 * total_em / count
    f1_pct = 100.0 * total_f1 / count
    print(f'Validation examples: {count}')
    print(f'Exact Match (EM): {em_pct:.2f}%')
    print(f'F1: {f1_pct:.2f}%')


if __name__ == '__main__':
    # run on full validation split; set sample_limit to a smaller number for quick run
    main(max_rows=None, sample_limit=500)
