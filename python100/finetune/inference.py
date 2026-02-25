"""
Inference script for using the fine-tuned CUAD model
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "./roberta-cuad-finetuned"

class CUADQAInference:
    def __init__(self, model_path=MODEL_PATH):
        """Initialize the inference model"""
        logger.info(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded on device: {self.device}")
    
    def predict(self, question, context, top_k=1):
        """
        Predict answer to a question given a context
        
        Args:
            question (str): The question to answer
            context (str): The context/contract text
            top_k (int): Number of top predictions to return
            
        Returns:
            list: List of tuples (answer_text, score, start, end)
        """
        # Tokenize inputs
        inputs = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
          
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        
        # Convert logits to probabilities using softmax
        start_probs = F.softmax(start_logits, dim=-1)
        end_probs = F.softmax(end_logits, dim=-1)
        
        # Find all valid (start, end) pairs with reasonable scores
        input_ids = inputs["input_ids"][0]
        answers = []
        
        # Get top candidates
        (start_indices,) = torch.where(start_probs > 0.01)  # Threshold to filter
        (end_indices,) = torch.where(end_probs > 0.01)
        
        for start_idx in start_indices[:20]:  # Limit search space
            for end_idx in end_indices[:20]:
                if start_idx <= end_idx < len(input_ids):
                    # Extract answer tokens
                    answer_tokens = input_ids[start_idx:end_idx + 1]
                    answer_text = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
                    
                    # Skip empty or special token-only answers
                    if not answer_text.strip() or answer_text in ["[CLS]", "[SEP]", "[PAD]"]:
                        continue
                    
                    # Calculate confidence as product of probabilities (normalized)
                    start_prob = start_probs[start_idx].item()
                    end_prob = end_probs[end_idx].item()
                    # Geometric mean of probabilities
                    score = (start_prob * end_prob) ** 0.5
                    
                    answers.append({
                        "text": answer_text,
                        "score": score,
                        "start": start_idx.item(),
                        "end": end_idx.item()
                    })
        
        # Sort by score descending and return top-k
        answers = sorted(answers, key=lambda x: x["score"], reverse=True)[:top_k]
        
        # If no answers found above threshold, return best single prediction
        if not answers:
            start_idx = torch.argmax(start_logits)
            end_idx = torch.argmax(end_logits)
            
            if start_idx <= end_idx:
                answer_tokens = input_ids[start_idx:end_idx + 1]
                answer_text = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
                score = start_probs[start_idx].item() * end_probs[end_idx].item()
                
                answers.append({
                    "text": answer_text,
                    "score": score,
                    "start": start_idx.item(),
                    "end": end_idx.item()
                })
        
        return answers

def main():
    """Interactive question answering interface"""
    logger.info("Initializing CUAD QA inference...")
    qa = CUADQAInference()
    
    print("\n" + "="*70)
    print("CUAD Question Answering System")
    print("="*70)
    print("Instructions:")
    print("1. Paste your contract text when prompted")
    print("2. Ask questions about the contract")
    print("3. Type 'new' to input a new contract")
    print("4. Type 'quit' to exit")
    print("="*70 + "\n")
    
    context = ""
    
    while True:
        # Get contract text
        if not context:
            print("Paste the contract text (type 'END' on a new line when done):")
            lines = []
            while True:
                line = input()
                if line == "END":
                    break
                lines.append(line)
            context = "\n".join(lines)
            
            if not context.strip():
                print("Error: No context provided. Try again.\n")
                continue
            
            print(f"\nContract loaded ({len(context)} characters)\n")
        
        # Question answering loop
        while True:
            question = input("Question (or 'new' for new contract, 'quit' to exit): ").strip()
            
            if question.lower() == "quit":
                print("Exiting...")
                return
            
            if question.lower() == "new":
                context = ""
                break
            
            if not question:
                print("Please enter a question.\n")
                continue
            
            # Get predictions
            print("\nFinding answer...")
            answers = qa.predict(question, context, top_k=3)
            
            if answers:
                print("\nTop Answers:")
                for i, ans in enumerate(answers, 1):
                    confidence_pct = ans['score'] * 100
                    print(f"{i}. '{ans['text']}' (confidence: {confidence_pct:.2f}%)")
            else:
                print("No answer found.")
            
            print()

if __name__ == "__main__":
    main()
