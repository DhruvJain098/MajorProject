"""
Evaluation script for the fine-tuned CUAD model
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    DataCollatorWithPadding
)
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "./roberta-cuad-finetuned"
CUAD_DATA_PATH = "./CUAD_v1/CUAD_v1.json"

def normalize_answer(s):
    """Normalize answer text for evaluation"""
    import string
    import re
    
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    
    def white_space_fix(text):
        return ' '.join(text.split())
    
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    
    def lower(text):
        return text.lower()
    
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_exact(a_gold, a_pred):
    """Compute exact match score"""
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))

def compute_f1(a_gold, a_pred):
    """Compute F1 score"""
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()
    
    common = set(gold_toks) & set(pred_toks)
    if len(common) == 0:
        return 0
    
    precision = len(common) / len(pred_toks)
    recall = len(common) / len(gold_toks)
    f1 = 2 * (precision * recall) / (precision + recall)
    
    return f1

def load_cuad_from_json(json_path, data_split="dev"):
    """Load CUAD dataset from local JSON file"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    examples = []
    for article in data.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "")
            for qa in paragraph.get("qas", []):
                question = qa.get("question", "")
                answers = qa.get("answers", [])
                
                if answers:
                    answer_text = answers[0].get("text", "")
                    examples.append({
                        "question": question,
                        "context": context,
                        "answers": {"text": [answer_text]}
                    })
    
    logger.info(f"Loaded {len(examples)} examples from {json_path}")
    return examples

def evaluate_model(model_path=MODEL_PATH):
    """Evaluate the fine-tuned model on CUAD dev set"""
    
    logger.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForQuestionAnswering.from_pretrained(model_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    logger.info("Loading CUAD dataset from local file...")
    if not Path(CUAD_DATA_PATH).exists():
        logger.error(f"CUAD data file not found: {CUAD_DATA_PATH}")
        logger.info("Please ensure CUAD_v1.json is in the CUAD_v1/ directory")
        return None
    
    examples = load_cuad_from_json(CUAD_DATA_PATH)
    
    logger.info(f"Evaluating on {len(examples)} examples...")
    
    exact_matches = []
    f1_scores = []
    
    for example in tqdm(examples, desc="Evaluating"):
        question = example["question"].strip()
        context = example["context"]
        answer_text = example["answers"]["text"][0] if example["answers"]["text"] else ""
        
        # Tokenize
        inputs = tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
        
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        
        # Convert logits to probabilities using softmax
        start_probs = F.softmax(start_logits, dim=-1)
        end_probs = F.softmax(end_logits, dim=-1)
        
        # Get best prediction
        start_idx = torch.argmax(start_probs)
        end_idx = torch.argmax(end_probs)
        
        # Extract answer
        if start_idx <= end_idx:
            answer_tokens = inputs["input_ids"][0][start_idx:end_idx + 1]
            pred_answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
        else:
            pred_answer = ""
        
        # Compute metrics
        em = compute_exact(answer_text, pred_answer)
        f1 = compute_f1(answer_text, pred_answer)
        
        exact_matches.append(em)
        f1_scores.append(f1)
    
    # Calculate averages
    avg_em = np.mean(exact_matches) * 100
    avg_f1 = np.mean(f1_scores) * 100
    
    logger.info("\n" + "="*50)
    logger.info("Evaluation Results:")
    logger.info("="*50)
    logger.info(f"Exact Match (EM):  {avg_em:.2f}%")
    logger.info(f"F1 Score:          {avg_f1:.2f}%")
    logger.info("="*50)
    
    return {
        "exact_match": avg_em,
        "f1_score": avg_f1,
        "num_examples": len(examples)
    }

if __name__ == "__main__":
    results = evaluate_model()
