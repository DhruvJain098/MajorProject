"""
Test the fine-tuned model with sample documents and questions
"""

import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "./roberta-cuad-finetuned"

class DocumentQA:
    def __init__(self, model_path=MODEL_PATH):
        """Initialize the QA model"""
        logger.info(f"Loading model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.eval()
        self.device = device
        logger.info(f"Model loaded on {device}")
    
    def extract_answer(self, question, document):
        """Extract answer from document"""
        inputs = self.tokenizer(
            question,
            document,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        
        start_idx = torch.argmax(start_logits)
        end_idx = torch.argmax(end_logits)
        
        # Extract answer text
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
        answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
        
        # Get confidence score
        start_score = start_logits[start_idx].item()
        end_score = end_logits[end_idx].item()
        confidence = (start_score + end_score) / 2
        
        return {
            "answer": answer,
            "confidence": confidence,
            "start_pos": start_idx.item(),
            "end_pos": end_idx.item()
        }

# Sample documents
SAMPLE_DOCUMENTS = {
    "employment": """
    EMPLOYMENT AGREEMENT
    
    This Employment Agreement ("Agreement") is entered into as of March 15, 2023, 
    between TechCorp Inc. ("Company") and John Smith ("Employee").
    
    1. Position: Senior Software Developer
    2. Salary: $120,000 per annum, payable bi-weekly
    3. Benefits: Health insurance, 401(k) matching (5%), paid time off (20 days/year)
    4. Employment Term: At-will, either party may terminate with 2 weeks written notice
    5. Confidentiality: Employee agrees not to disclose proprietary information
    6. Non-Compete: Non-compete clause applies for 1 year after termination within 50-mile radius
    """,
    
    "service": """
    SERVICE AGREEMENT
    
    This Service Agreement ("Agreement") is made as of January 1, 2023, 
    between CloudServices LLC ("Provider") and Enterprise Corp ("Client").
    
    Services: 24/7 IT Support and System Maintenance
    Response Time: 1 hour for critical issues, 4 hours for standard issues
    Monthly Fee: $5,000
    Payment Terms: Net 30 days
    Minimum Contract Term: 1 year with auto-renewal unless 30 days notice is given
    Support Includes: Help desk support, system monitoring, security patches
    """,
    
    "nda": """
    NON-DISCLOSURE AGREEMENT
    
    This Non-Disclosure Agreement ("NDA") is entered into on February 2023
    between TechInnovate Inc. ("Discloser") and Global Partners ("Recipient").
    
    Confidential Information includes: trade secrets, business plans, client lists, 
    software code, financial information, and technical data.
    
    Obligations:
    - Recipient shall not disclose confidential information to third parties
    - Information must be protected using reasonable security measures
    - Duration: This agreement is valid for 5 years from date of signing
    - Exceptions: Publicly available information is not covered
    - Termination: Upon written request or agreement termination
    """
}

def main():
    logger.info("Loading fine-tuned model...")
    qa = DocumentQA()
    
    print("\n" + "="*70)
    print("DOCUMENT QUESTION ANSWERING SYSTEM")
    print("="*70)
    print("\nAvailable Sample Documents:")
    print("  1. employment - Employment Agreement")
    print("  2. service - Service Agreement")
    print("  3. nda - Non-Disclosure Agreement")
    print("\nType 'quit' to exit")
    print("="*70)
    
    while True:
        print("\nSelect document (1-3) or 'quit':")
        choice = input("> ").strip().lower()
        
        if choice == "quit":
            print("Goodbye!")
            break
        
        # Map choices to documents
        doc_map = {
            "1": "employment",
            "2": "service", 
            "3": "nda",
            "employment": "employment",
            "service": "service",
            "nda": "nda"
        }
        
        if choice not in doc_map:
            print("Invalid choice. Please select 1-3 or 'quit'")
            continue
        
        doc_type = doc_map[choice]
        document = SAMPLE_DOCUMENTS[doc_type]
        
        print(f"\n--- {doc_type.upper()} DOCUMENT ---")
        print(document[:200] + "...\n")
        
        # Ask questions about the document
        while True:
            question = input("Ask a question (or 'back' to change document): ").strip()
            
            if question.lower() == "back":
                break
            
            if not question:
                print("Please enter a question")
                continue
            
            print("\nProcessing...")
            result = qa.extract_answer(question, document)
            
            print(f"\n✓ Answer: {result['answer']}")
            print(f"  Confidence: {result['confidence']:.4f}")
            print()

if __name__ == "__main__":
    main()
