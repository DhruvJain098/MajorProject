"""
Compare original fine-tuned model vs enhanced trained model
"""

import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

class QAModel:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.eval()
        self.device = device
    
    def extract_answer(self, question, document):
        inputs = self.tokenizer(
            question, document,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        start_idx = torch.argmax(outputs.start_logits[0])
        end_idx = torch.argmax(outputs.end_logits[0])
        
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        
        confidence = ((outputs.start_logits[0][start_idx] + outputs.end_logits[0][end_idx]) / 2).item()
        
        return {"answer": answer, "confidence": confidence}

# Test documents
TESTS = [
    {
        "context": "The monthly fee for services is $5,000, payable within 30 days of invoice.",
        "question": "What is the monthly fee?",
        "expected": "$5,000"
    },
    {
        "context": "Employee shall serve as Senior Software Developer reporting to VP of Engineering.",
        "question": "What position does the employee hold?",
        "expected": "Senior Software Developer"
    },
    {
        "context": "This agreement is valid for 5 years from the date of signing.",
        "question": "How long is the agreement valid?",
        "expected": "5 years"
    },
]

def main():
    logger.info("="*70)
    logger.info("MODEL COMPARISON: Original vs Enhanced")
    logger.info("="*70)
    
    logger.info("\nLoading models...")
    original = QAModel("./roberta-cuad-finetuned")
    enhanced = QAModel("./roberta-cuad-trained-enhanced")
    logger.info("✓ Models loaded\n")
    
    for i, test in enumerate(TESTS, 1):
        logger.info(f"📝 Test {i}:")
        logger.info(f"   Question: {test['question']}")
        logger.info(f"   Expected: {test['expected']}")
        
        orig_result = original.extract_answer(test['question'], test['context'])
        enh_result = enhanced.extract_answer(test['question'], test['context'])
        
        logger.info(f"\n   Original Model:")
        logger.info(f"     Answer: '{orig_result['answer']}'")
        logger.info(f"     Confidence: {orig_result['confidence']:.4f}")
        
        logger.info(f"\n   Enhanced Model:")
        logger.info(f"     Answer: '{enh_result['answer']}'")
        logger.info(f"     Confidence: {enh_result['confidence']:.4f}")
        
        orig_correct = test['expected'].lower() in orig_result['answer'].lower()
        enh_correct = test['expected'].lower() in enh_result['answer'].lower()
        
        logger.info(f"\n   {'✓' if enh_correct else '✗'} Enhanced vs {'✓' if orig_correct else '✗'} Original")
        logger.info()
    
    logger.info("="*70)
    logger.info("✅ COMPARISON COMPLETE")
    logger.info("="*70)

if __name__ == "__main__":
    main()
