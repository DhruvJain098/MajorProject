import torch
from transformers import pipeline
from finetune_cuad_from_master import build_examples

MODEL_DIR = 'roberta-cuad-finetuned-cuadv1'

def main():
    examples = build_examples(max_rows=200)
    if not examples:
        print('No examples found to test.')
        return
    test_examples = examples[:5]

    device = 0 if torch.cuda.is_available() else -1
    nlp = pipeline('question-answering', model=MODEL_DIR, tokenizer=MODEL_DIR, device=device)

    for ex in test_examples:
        q = ex['question']
        ctx = ex['context']
        gt = ex['answers']['text'][0]
        try:
            out = nlp(question=q, context=ctx)
        except Exception as e:
            print('Error during inference:', e)
            continue
        print('ID:', ex['id'])
        print('Question:', q)
        print('Predicted:', out.get('answer'))
        print('Score:', out.get('score'))
        print('Ground-truth:', gt)
        print('-' * 40)

if __name__ == '__main__':
    main()
