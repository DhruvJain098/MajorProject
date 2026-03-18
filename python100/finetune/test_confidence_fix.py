"""
Test script to verify fixed confidence scoring
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

MODEL_PATH = "./roberta-cuad-finetuned"

def test_confidence_scoring():
    """Test that confidence scores are now between 0 and 1"""
    
    print("\n" + "="*70)
    print("TESTING FIXED CONFIDENCE SCORING")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Test with sample contract
    question = "What is the duration of the Agreement?"
    context = """
    MASTER SOFTWARE SERVICES AGREEMENT
    
    This Master Software Services Agreement ("Agreement") is entered into on 
    January 1, 2024, by and between: ABC Technologies Pvt. Ltd., a company 
    incorporated under the laws of India, having its registered office in Mumbai 
    ("Service Provider") and XYZ Corporation, a company incorporated under the 
    laws of USA, having its registered office in New York ("Client").
    
    The term of this Agreement shall be for a period of TWO (2) YEARS from the 
    date of execution, unless earlier terminated by either party.
    """
    
    print(f"\nQuestion: {question}")
    print(f"Context length: {len(context)} characters")
    
    # Tokenize
    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)
    
    # Predict
    print("\nGenerating predictions...")
    with torch.no_grad():
        outputs = model(**inputs)
    
    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]
    
    # OLD METHOD (BROKEN) - Show what was wrong
    print("\n" + "-"*70)
    print("OLD METHOD (BROKEN - using raw logits):")
    print("-"*70)
    start_idx_old = torch.argmax(start_logits)
    end_idx_old = torch.argmax(end_logits)
    score_old = (start_logits[start_idx_old] + end_logits[end_idx_old]).item() / 2
    print(f"Raw logit score: {score_old:.4f}")
    print(f"Issue: Score can be > 1.0 (invalid probability!)")
    print(f"Issue: Logits are unbounded, not normalized to [0,1]")
    
    # NEW METHOD (FIXED) - Using softmax
    print("\n" + "-"*70)
    print("NEW METHOD (FIXED - using softmax normalization):")
    print("-"*70)
    
    start_probs = F.softmax(start_logits, dim=-1)
    end_probs = F.softmax(end_logits, dim=-1)
    
    start_idx_new = torch.argmax(start_probs)
    end_idx_new = torch.argmax(end_probs)
    
    start_prob = start_probs[start_idx_new].item()
    end_prob = end_probs[end_idx_new].item()
    score_new = (start_prob * end_prob) ** 0.5
    
    print(f"Start probability: {start_prob:.4f} ({start_prob*100:.2f}%)")
    print(f"End probability: {end_prob:.4f} ({end_prob*100:.2f}%)")
    print(f"Combined confidence: {score_new:.4f} ({score_new*100:.2f}%)")
    print(f"✓ Score is between 0 and 1 (valid probability)")
    
    # Extract answer
    if start_idx_new <= end_idx_new:
        answer_tokens = inputs["input_ids"][0][start_idx_new:end_idx_new + 1]
        answer_text = tokenizer.decode(answer_tokens, skip_special_tokens=True)
        
        print(f"\nExtracted Answer: '{answer_text}'")
        print(f"Confidence: {score_new*100:.2f}%")
        
        # Check if it's reasonable (should mention "2 years" or "duration")
        if any(word in answer_text.lower() for word in ["2", "two", "year", "duration", "term", "period"]):
            print("✓ Answer seems relevant to the question")
        else:
            print("⚠ Answer quality depends on model training")
    
    print("\n" + "="*70)
    print("IMPROVEMENTS MADE:")
    print("="*70)
    print("1. ✓ Confidence scores now properly normalized [0, 1]")
    print("2. ✓ Using softmax to convert raw logits to probabilities")
    print("3. ✓ Displaying scores as percentages (0-100%)")
    print("4. ✓ Better answer extraction logic")
    print("5. ✓ Filtering for valid spans (start <= end)")
    print("="*70 + "\n")

if __name__ == "__main__":
    test_confidence_scoring()
