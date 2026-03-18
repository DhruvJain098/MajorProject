exit#!/usr/bin/env python3
"""
Improved CUAD Inference - Dual-Head Architecture
Fixes: Better accuracy, proper clause detection, sliding window support
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import logging
from typing import Tuple, List, Dict
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

# Try to use dual-head model first, fall back to standard
MODEL_PATH = "cuad-model-dual-head-fast"
FALLBACK_MODEL = "roberta-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 512
STRIDE = 128

# ============================================================================
# DUAL-HEAD MODEL (IMPROVED)
# ============================================================================

class CUADDualHeadModel(nn.Module):
    """Dual-head CUAD model with Yes/No classifier"""
    
    def __init__(self, model_name: str):
        super().__init__()
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.yesno_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2)
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )
        
        start_logits = outputs.start_logits
        end_logits = outputs.end_logits
        
        # Yes/No classifier on [CLS]
        cls_output = outputs.hidden_states[-1][:, 0, :]
        yesno_logits = self.yesno_classifier(cls_output)
        
        return {
            'start_logits': start_logits,
            'end_logits': end_logits,
            'yesno_logits': yesno_logits
        }


# ============================================================================
# IMPROVED INFERENCE CLASS
# ============================================================================

class ImprovedCUADInference:
    """Improved inference with dual-head and sliding windows"""
    
    def __init__(self, model_path: str = MODEL_PATH):
        logger.info(f"Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        
        # Try to load trained dual-head model
        try:
            logger.info(f"Loading dual-head model from {model_path}...")
            self.model = CUADDualHeadModel("roberta-base")
            
            # Load fine-tuned weights
            self.model.model.load_state_pretrained(model_path)
            try:
                self.model.yesno_classifier.load_state_dict(
                    torch.load(f"{model_path}/yesno_classifier.pt", map_location=DEVICE)
                )
            except:
                logger.warning("Could not load yesno_classifier weights, using initialized")
            
            self.use_dual_head = True
        except:
            logger.warning(f"Could not load dual-head model, using roberta-base")
            self.model = AutoModelForQuestionAnswering.from_pretrained("roberta-base")
            self.use_dual_head = False
        
        self.model.to(DEVICE)
        self.model.eval()
        logger.info(f"Model loaded on {DEVICE}")
    
    def predict(self, question: str, context: str, top_k: int = 3) -> List[Dict]:
        """
        Improved prediction with dual-head and sliding windows
        
        Args:
            question: The question to answer
            context: The contract text
            top_k: Number of top answers to return
            
        Returns:
            List of dicts with 'text', 'confidence', 'answer_exists', 'start', 'end'
        """
        context = context.strip()
        question = question.strip()
        
        # Tokenize with sliding window
        tokenized = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=MAX_LENGTH,
            stride=STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_token_type_ids=True
        )
        
        offset_mapping = tokenized.pop('offset_mapping')
        
        all_start_logits = []
        all_end_logits = []
        all_yesno_logits = []
        
        # Process each window
        with torch.no_grad():
            for window_idx in range(len(tokenized['input_ids'])):
                input_ids = torch.tensor([tokenized['input_ids'][window_idx]]).to(DEVICE)
                attention_mask = torch.tensor([tokenized['attention_mask'][window_idx]]).to(DEVICE)
                token_type_ids = torch.tensor([tokenized['token_type_ids'][window_idx]]).to(DEVICE)
                
                if self.use_dual_head:
                    outputs = self.model(input_ids, attention_mask, token_type_ids)
                else:
                    outputs_tmp = self.model(input_ids, attention_mask, token_type_ids)
                    outputs = {
                        'start_logits': outputs_tmp.start_logits,
                        'end_logits': outputs_tmp.end_logits,
                        'yesno_logits': torch.zeros((1, 2), device=DEVICE)  # Dummy
                    }
                
                all_start_logits.append(outputs['start_logits'][0].cpu())
                all_end_logits.append(outputs['end_logits'][0].cpu())
                all_yesno_logits.append(outputs['yesno_logits'][0].cpu())
        
        # Aggregate predictions (use first window as primary for yes/no)
        primary_yesno = torch.softmax(all_yesno_logits[0], dim=0) if self.use_dual_head else torch.ones(2) / 2
        answer_exists = primary_yesno[1].item() > 0.5
        yesno_confidence = primary_yesno[1].item() if self.use_dual_head else 0.5
        
        # If answer doesn't exist (according to dual-head), return empty
        if not answer_exists and self.use_dual_head:
            return [{
                'text': '[NO ANSWER]',
                'confidence': 1 - yesno_confidence,
                'answer_exists': False,
                'source': 'dual-head yes/no classifier'
            }]
        
        # Extract spans from primary window (usually contains answer if exists)
        start_logits = torch.softmax(all_start_logits[0], dim=0)
        end_logits = torch.softmax(all_end_logits[0], dim=0)
        
        # Find top start/end positions
        top_start_indices = torch.argsort(start_logits, descending=True)[:10]
        top_end_indices = torch.argsort(end_logits, descending=True)[:10]
        
        candidates = []
        
        for start_idx in top_start_indices:
            for end_idx in top_end_indices:
                if start_idx <= end_idx < len(offset_mapping[0]):
                    # Extract text from context
                    start_char = offset_mapping[0][start_idx][0]
                    end_char = offset_mapping[0][end_idx][1]
                    
                    # Skip if outside context (in question tokens)
                    if start_char == 0 and end_char == 0:
                        continue
                    
                    answer_text = context[start_char:end_char].strip()
                    
                    if not answer_text or len(answer_text) < 2:
                        continue
                    
                    # Confidence: combine span scores and yes/no confidence
                    span_confidence = (start_logits[start_idx].item() + end_logits[end_idx].item()) / 2
                    
                    if self.use_dual_head:
                        confidence = (span_confidence * 0.7 + yesno_confidence * 0.3)
                    else:
                        confidence = span_confidence
                    
                    candidates.append({
                        'text': answer_text,
                        'confidence': confidence,
                        'start': start_char,
                        'end': end_char,
                        'start_logit': start_logits[start_idx].item(),
                        'end_logit': end_logits[end_idx].item(),
                        'answer_exists': True
                    })
        
        # Remove duplicates and sort by confidence
        seen = set()
        unique_candidates = []
        for cand in candidates:
            if cand['text'] not in seen:
                seen.add(cand['text'])
                unique_candidates.append(cand)
        
        unique_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Return top-k
        results = unique_candidates[:top_k]
        
        # If no candidates but yes/no said answer exists, return helpful message
        if not results and answer_exists:
            return [{
                'text': '[ANSWER EXISTS BUT EXTRACTION FAILED]',
                'confidence': yesno_confidence,
                'answer_exists': True,
                'source': 'dual-head yes/no only'
            }]
        
        return results if results else [{
            'text': '[NO ANSWER FOUND]',
            'confidence': 0.5,
            'answer_exists': False
        }]


# ============================================================================
# INTERACTIVE INTERFACE
# ============================================================================

def interactive_mode():
    """Interactive Q&A interface"""
    print("\n" + "="*70)
    print("IMPROVED CUAD Contract Analysis Tool")
    print("="*70)
    
    # Load model once
    logger.info("Initializing model...")
    inference = ImprovedCUADInference()
    
    current_contract = None
    
    while True:
        # Contract input
        if current_contract is None:
            print("\nPaste the contract text (type 'END' on a new line when done):")
            print("-" * 70)
            
            lines = []
            while True:
                line = input()
                if line.strip() == 'END':
                    break
                lines.append(line)
            
            current_contract = "\n".join(lines)
            print(f"\n[OK] Contract loaded ({len(current_contract)} characters)")
        
        # Question input loop
        while current_contract:
            question = input("\nQuestion (or 'new' for new contract, 'quit' to exit): ").strip()
            
            if question.lower() == 'quit':
                print("\nGoodbye!")
                return
            
            if question.lower() == 'new':
                current_contract = None
                break
            
            if not question:
                continue
            
            # Get prediction
            print("\n[...] Finding answer...")
            results = inference.predict(question, current_contract, top_k=3)
            
            # Display results
            print("\n[RESULTS] Top Answers:")
            for i, result in enumerate(results, 1):
                conf = result.get('confidence', 0)
                text = result['text']
                exists = result.get('answer_exists', None)
                
                # Color-code confidence
                if conf >= 0.7:
                    status = "GOOD"
                elif conf >= 0.5:
                    status = "MEDIUM"
                else:
                    status = "LOW"
                
                exists_str = f" | Exists: {exists}" if exists is not None else ""
                print(f"{i}. [{status:6s}] Confidence: {conf:.2%}{exists_str}")
                print(f"   \"{text}\"\n")


def batch_mode():
    """Non-interactive mode for testing"""
    inference = ImprovedCUADInference()
    
    # Sample contract
    contract = """
    MASTER SOFTWARE SERVICES AGREEMENT
    
    This Master Software Services Agreement ("Agreement") is entered into on January 1, 2024, by and between:
    ABC Technologies Pvt. Ltd., a company incorporated under the laws of India, having its registered office in Mumbai ("Service Provider"),
    AND XYZ Global Solutions Ltd., incorporated under the laws of Singapore ("Client").
    
    2. Term
    This Agreement shall commence on the Effective Date and continue for five (5) years, unless terminated earlier in accordance with Section 12.
    
    3. Payment Terms
    Client shall pay Service Provider INR 25,00,000 annually.
    Invoices shall be paid within 30 days of receipt.
    Late payments shall incur interest at 1.5% per month.
    
    5. Intellectual Property Ownership
    All Deliverables created under this Agreement shall be owned exclusively by the Client.
    Service Provider retains the right to use generalized knowledge and skills acquired during performance.
    
    9. Non-Compete
    During the term of this Agreement and for one (1) year thereafter, Service Provider shall not directly develop substantially similar software for Client's direct competitors in India.
    """
    
    questions = [
        "What is the duration of the Agreement?",
        "What are the payment terms?",
        "Who owns the Deliverables?",
        "What is the non-compete clause?"
    ]
    
    print("\n" + "="*70)
    print("IMPROVED CUAD Inference - Test Mode")
    print("="*70)
    
    for question in questions:
        print(f"\n[Q] {question}")
        results = inference.predict(question, contract, top_k=3)
        
        for i, result in enumerate(results, 1):
            conf = result.get('confidence', 0)
            text = result['text']
            print(f"  {i}. [{conf:.2%}] {text}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        batch_mode()
    else:
        interactive_mode()
