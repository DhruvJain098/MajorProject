import torch
from transformers import pipeline
from finetune_cuad_from_master import build_examples

MODEL_DIR = 'roberta-cuad-finetuned-cuadv1'


def run_diag(sample_limit=20):
    examples = build_examples(max_rows=None)
    if not examples:
        print('No examples found')
        return
    n = len(examples)
    split = int(n * 0.9)
    val_ex = examples[split:][:sample_limit]

    device = 0 if torch.cuda.is_available() else -1
    nlp = pipeline('question-answering', model=MODEL_DIR, tokenizer=MODEL_DIR, device=device)

    for ex in val_ex:
        q = ex['question']
        ctx = ex['context']
        gt = ex['answers']['text'][0]
        out = None
        try:
            out = nlp(question=q, context=ctx)
        except Exception as e:
            print('Inference error:', e)
            continue
        pred = out.get('answer', '') or ''
        score = out.get('score', 0.0)
        # find predicted span in context
        pred_start = ctx.find(pred) if pred else -1
        pred_end = pred_start + len(pred) if pred_start != -1 else -1
        # check GT presence
        gt_start = ctx.find(gt) if gt else -1
        gt_end = gt_start + len(gt) if gt_start != -1 else -1

        print('ID:', ex['id'])
        print('Question:', q)
        print('GT:', repr(gt), 'GT found at:', gt_start, gt_end)
        print('Pred:', repr(pred), 'score:', f'{score:.4f}', 'Pred span:', pred_start, pred_end)
        print('GT normalized in pred normalized?:', normalize_in_pred(gt, pred))
        print('-' * 60)


def normalize_in_pred(gt, pred):
    if not gt or not pred:
        return False
    a = ''.join(ch.lower() for ch in gt if ch.isalnum())
    b = ''.join(ch.lower() for ch in pred if ch.isalnum())
    return a in b or b in a


if __name__ == '__main__':
    run_diag(sample_limit=20)
