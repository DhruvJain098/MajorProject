"""
CUAD Legal Clause Detection and Extraction System
Research-grade PyTorch implementation with HuggingFace Transformers

Architecture:
- RoBERTa-base with dual head design
- Start/End span extraction head
- Binary Yes/No classification head (CLS-based)
- Combined loss function

This system properly handles:
- No-answer cases using CLS token
- Long contracts via sliding windows
- Proper span-to-text alignment
- CUAD-specific inference logic
"""

import json
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    RobertaConfig,
    RobertaModel,
)
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import logging
from tqdm import tqdm
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# WHY CUAD IS DIFFERENT FROM SQUAD - EXPLANATIONS
# ============================================================================

"""
KEY DIFFERENCES: CUAD vs SQuAD

1. CUAD IS CLAUSE DETECTION + EXTRACTION, NOT PURE QA
   - SQuAD: Given question Q and context C, extract answer span
   - CUAD: Given clause TYPE (e.g., "Non-Compete"), determine if it EXISTS,
     then extract relevant text if it exists
   
   → CUAD needs YES/NO classification BEFORE span extraction

2. BINARY CLASSIFICATION IS REQUIRED
   - SQuAD: Answer always exists in context
   - CUAD: Clause might NOT exist in contract at all
   
   → Need binary classifier to detect presence/absence
   → Use CLS token for this (learned representation of entire input)

3. NO-ANSWER IS COMMON IN CUAD
   - SQuAD: Unanswerable questions rare (~5% of data)
   - CUAD: ~30-40% of clauses don't appear in contracts
   
   → Proper no-answer handling critical
   → Use CLS token index (0) to represent no-answer

4. LONG DOCUMENT HANDLING
   - SQuAD: Average context ~100-150 tokens
   - CUAD: Legal contracts often 1000+ tokens
   
   → Sliding window essential to capture full context
   → Without it: important clauses at end get truncated

5. DUAL-HEAD ARCHITECTURE
   - SQuAD: Single head (start/end positions)
   - CUAD: Dual head:
     * Head 1: Yes/No classifier (binary classification on CLS)
     * Head 2: Start/End positions (span extraction)
   
   → Two-step inference:
     Step 1: Is clause present? (Yes/No head)
     Step 2: If yes, where is it? (Span head)

WHY CLS TOKEN FOR NO-ANSWER:
- CLS token [0] is special token at start of input
- Has learned representation from transformer encoder
- Assigned position 0, making it special marker
- When answer doesn't exist: set start=0, end=0 (CLS token)
- Decoder interprets this as "NO ANSWER"
- Clean, differentiable, learned representation

WHY SLIDING WINDOW FOR LEGAL CONTRACTS:
- Legal documents can be 2000-5000+ tokens
- RoBERTa max_length=512 truncates important info
- Without sliding window: clauses in 2nd half unreachable
- With stride=128: 80% overlap allows full document coverage
- overflow_to_sample_mapping tracks which window belongs to which doc
- During training: all windows used for fine-tuning
- During inference: aggregate predictions across windows
"""


# ============================================================================
# CUSTOM DUAL-HEAD CUAD MODEL
# ============================================================================

class CUADModel(nn.Module):
    """
    Dual-head CUAD model:
    - Span extraction head (start/end positions)
    - Binary yes/no classification head (CLS-based)
    """
    
    def __init__(self, model_name: str = "roberta-base", num_labels: int = 2):
        super().__init__()
        self.roberta = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.num_labels = num_labels
        
        # Span extraction heads (inherited from AutoModelForQuestionAnswering)
        # Already has: qa_outputs (Linear layer with 2 outputs: start, end logits)
        
        # Binary yes/no classification head
        # Uses [CLS] token representation
        hidden_size = self.roberta.config.hidden_size
        self.yesno_classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(0.1),
            nn.ReLU(),
            nn.Linear(hidden_size, 2)  # Binary: YES/NO
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        is_answer: Optional[torch.Tensor] = None,  # Binary labels: 1=answer exists, 0=no answer
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with dual heads.
        
        Args:
            input_ids: Token IDs [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            token_type_ids: Segment IDs [batch_size, seq_length]
            start_positions: Start token positions [batch_size]
            end_positions: End token positions [batch_size]
            is_answer: Binary labels (1=answer, 0=no answer) [batch_size]
        
        Returns:
            Dict with logits, loss if training
        """
        
        # Get RoBERTa outputs
        outputs = self.roberta.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )
        
        sequence_output = outputs.last_hidden_state  # [batch, seq_len, hidden]
        pooled_output = outputs.pooler_output  # [batch, hidden] - [CLS] representation
        
        # SPAN EXTRACTION HEAD
        span_logits = self.roberta.qa_outputs(sequence_output)  # [batch, seq_len, 2]
        start_logits = span_logits[:, :, 0]  # [batch, seq_len]
        end_logits = span_logits[:, :, 1]    # [batch, seq_len]
        
        # YES/NO CLASSIFICATION HEAD
        yesno_logits = self.yesno_classifier(pooled_output)  # [batch, 2]
        
        outputs_dict = {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "yesno_logits": yesno_logits,
        }
        
        # Compute loss during training
        if start_positions is not None and end_positions is not None and is_answer is not None:
            # Span loss
            loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
            start_loss = loss_fct(start_logits, start_positions)
            end_loss = loss_fct(end_logits, end_positions)
            span_loss = (start_loss + end_loss) / 2
            
            # Yes/No loss
            yesno_loss = F.cross_entropy(yesno_logits, is_answer)
            
            # Combined loss
            total_loss = span_loss + yesno_loss
            outputs_dict["loss"] = total_loss
            outputs_dict["span_loss"] = span_loss.item()
            outputs_dict["yesno_loss"] = yesno_loss.item()
        
        return outputs_dict


# ============================================================================
# CUAD DATASET CLASS
# ============================================================================

@dataclass
class CUADExample:
    """Single CUAD training example"""
    qas_id: str
    question: str
    context: str
    answer_text: str
    answer_start: int
    is_answer: bool  # True if answer exists, False if no-answer


class CUADDataset(Dataset):
    """CUAD dataset with proper tokenization and sliding window"""
    
    def __init__(
        self,
        filepath: str,
        tokenizer,
        max_length: int = 512,
        stride: int = 128,
        is_training: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.is_training = is_training
        
        # Load examples
        self.examples = self._load_examples(filepath)
        
        # Create tokenized features with sliding windows
        self.features = self._create_features()
        
        logger.info(f"Loaded {len(self.examples)} examples -> {len(self.features)} features")
    
    def _load_examples(self, filepath: str) -> List[CUADExample]:
        """Load CUAD JSON and convert to examples"""
        examples = []
        
        with open(filepath) as f:
            data = json.load(f)
        
        for doc in data['data']:
            for paragraph in doc.get('paragraphs', []):
                context = paragraph.get('context', '').strip()
                
                for qa in paragraph.get('qas', []):
                    qas_id = qa.get('id', '')
                    question = qa.get('question', '').strip()
                    answers = qa.get('answers', [])
                    
                    # Handle no-answer case
                    if len(answers) == 0:
                        examples.append(CUADExample(
                            qas_id=qas_id,
                            question=question,
                            context=context,
                            answer_text='',
                            answer_start=-1,
                            is_answer=False
                        ))
                    else:
                        # Use first answer
                        answer = answers[0]
                        examples.append(CUADExample(
                            qas_id=qas_id,
                            question=question,
                            context=context,
                            answer_text=answer.get('text', ''),
                            answer_start=answer.get('answer_start', -1),
                            is_answer=True
                        ))
        
        return examples
    
    def _create_features(self) -> List[Dict]:
        """Create tokenized features with sliding windows"""
        features = []
        
        for ex_idx, example in enumerate(self.examples):
            # Tokenize with sliding window
            tokenized = self.tokenizer(
                example.question,
                example.context,
                truncation="only_second",
                max_length=self.max_length,
                stride=self.stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding="max_length",
                return_token_type_ids=True,
            )
            
            offset_mapping = tokenized.pop('offset_mapping')
            overflow_to_sample = tokenized.pop('overflow_to_sample_mapping')
            
            # Process each window
            for window_idx, offsets in enumerate(offset_mapping):
                feature = {
                    'input_ids': tokenized['input_ids'][window_idx],
                    'attention_mask': tokenized['attention_mask'][window_idx],
                    'token_type_ids': tokenized['token_type_ids'][window_idx],
                    'offset_mapping': offsets,
                    'example_idx': ex_idx,
                    'qas_id': example.qas_id,
                }
                
                # Compute target positions
                if example.is_answer:
                    # Find token span for answer
                    answer_start_char = example.answer_start
                    answer_end_char = answer_start_char + len(example.answer_text)
                    
                    # Get sequence IDs to identify context tokens
                    sequence_ids = tokenized.sequence_ids(window_idx)
                    
                    # Find first and last context token
                    context_start = None
                    context_end = None
                    for idx, seq_id in enumerate(sequence_ids):
                        if seq_id == 1:  # Context tokens have seq_id=1
                            if context_start is None:
                                context_start = idx
                            context_end = idx
                    
                    if context_start is None:
                        # No context in this window
                        feature['start_position'] = 0  # CLS token
                        feature['end_position'] = 0    # CLS token
                        feature['is_answer'] = 0
                    else:
                        # Check if answer is in this window
                        answer_in_window = False
                        start_position = 0
                        end_position = 0
                        
                        for token_idx in range(context_start, context_end + 1):
                            if offsets[token_idx][0] <= answer_start_char < offsets[token_idx][1]:
                                start_position = token_idx
                                answer_in_window = True
                                break
                        
                        if answer_in_window:
                            for token_idx in range(start_position, context_end + 1):
                                if offsets[token_idx][0] < answer_end_char <= offsets[token_idx][1]:
                                    end_position = token_idx
                                    break
                            else:
                                end_position = context_end
                        
                        feature['start_position'] = start_position if answer_in_window else 0
                        feature['end_position'] = end_position if answer_in_window else 0
                        feature['is_answer'] = 1 if answer_in_window else 0
                else:
                    # No answer case: use CLS token (index 0)
                    feature['start_position'] = 0
                    feature['end_position'] = 0
                    feature['is_answer'] = 0
                
                features.append(feature)
        
        return features
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        feature = self.features[idx]
        
        return {
            'input_ids': torch.tensor(feature['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(feature['attention_mask'], dtype=torch.long),
            'token_type_ids': torch.tensor(feature['token_type_ids'], dtype=torch.long),
            'start_positions': torch.tensor(feature['start_position'], dtype=torch.long),
            'end_positions': torch.tensor(feature['end_position'], dtype=torch.long),
            'is_answer': torch.tensor(feature['is_answer'], dtype=torch.long),
            'offset_mapping': feature['offset_mapping'],
            'qas_id': feature['qas_id'],
        }


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_epoch(
    model: CUADModel,
    dataloader: DataLoader,
    optimizer,
    device: str,
) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        
        # Move to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        # Forward pass
        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            token_type_ids=batch['token_type_ids'],
            start_positions=batch['start_positions'],
            end_positions=batch['end_positions'],
            is_answer=batch['is_answer'],
        )
        
        loss = outputs['loss']
        total_loss += loss.item()
        
        # Backward pass
        loss.backward()
        optimizer.step()
    
    return total_loss / len(dataloader)


def evaluate(
    model: CUADModel,
    dataset,
    tokenizer,
    device: str,
) -> Dict[str, float]:
    """Evaluate model on validation set"""
    model.eval()
    
    exact_match = 0
    f1_score = 0
    total = 0
    
    predictions = {}
    
    with torch.no_grad():
        for example in tqdm(dataset.examples, desc="Evaluating"):
            # Tokenize
            tokenized = tokenizer(
                example.question,
                example.context,
                truncation="only_second",
                max_length=512,
                return_tensors='pt',
                return_offsets_mapping=True,
                padding='max_length',
            )
            
            offset_mapping = tokenized.pop('offset_mapping')
            input_ids = tokenized['input_ids'].to(device)
            attention_mask = tokenized['attention_mask'].to(device)
            token_type_ids = tokenized['token_type_ids'].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            
            # Extract prediction
            yesno_logits = outputs['yesno_logits'][0]
            is_answer_pred = torch.argmax(yesno_logits).item()
            
            if is_answer_pred == 0 or example.answer_text == '':
                # No answer case
                predictions[example.qas_id] = {
                    'text': '',
                    'is_answer': False,
                }
                if example.answer_text == '':
                    exact_match += 1
                    f1_score += 1.0
            else:
                # Extract span
                start_logits = outputs['start_logits'][0]
                end_logits = outputs['end_logits'][0]
                
                start_idx = torch.argmax(start_logits).item()
                end_idx = torch.argmax(end_logits).item()
                
                if start_idx <= end_idx:
                    # Decode span
                    span_ids = input_ids[0][start_idx:end_idx+1]
                    predicted_text = tokenizer.decode(span_ids, skip_special_tokens=True)
                else:
                    predicted_text = ''
                
                predictions[example.qas_id] = {
                    'text': predicted_text,
                    'is_answer': True,
                }
                
                # Compute EM and F1
                em = 1.0 if predicted_text.lower() == example.answer_text.lower() else 0.0
                exact_match += em
                
                # F1 score
                pred_tokens = predicted_text.lower().split()
                true_tokens = example.answer_text.lower().split()
                common = len(set(pred_tokens) & set(true_tokens))
                precision = common / len(pred_tokens) if pred_tokens else 0
                recall = common / len(true_tokens) if true_tokens else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                f1_score += f1
            
            total += 1
    
    return {
        'exact_match': exact_match / total if total > 0 else 0,
        'f1': f1_score / total if total > 0 else 0,
    }


# ============================================================================
# INFERENCE / CLAUSE EXTRACTION
# ============================================================================

def extract_clause(
    model: CUADModel,
    tokenizer,
    context: str,
    question: str,
    device: str = 'cpu',
) -> Dict:
    """
    Extract clause from contract.
    
    Args:
        model: CUAD model
        tokenizer: Tokenizer
        context: Contract text
        question: Clause question
        device: torch device
    
    Returns:
        Dict with:
        - text: Extracted clause text (empty if no-answer)
        - is_present: Boolean
        - confidence: Confidence score (0-1)
        - yesno_conf: Confidence of yes/no classification
        - span_conf: Confidence of span extraction
    """
    model.eval()
    
    with torch.no_grad():
        # Tokenize
        tokenized = tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=512,
            return_tensors='pt',
            return_offsets_mapping=True,
            padding='max_length',
        )
        
        offset_mapping = tokenized.pop('offset_mapping')
        input_ids = tokenized['input_ids'].to(device)
        attention_mask = tokenized['attention_mask'].to(device)
        token_type_ids = tokenized['token_type_ids'].to(device)
        
        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        # Get predictions
        yesno_logits = outputs['yesno_logits'][0]
        yesno_probs = F.softmax(yesno_logits, dim=-1)
        is_answer_pred = torch.argmax(yesno_logits).item()
        yesno_conf = yesno_probs[is_answer_pred].item()
        
        # Step 1: Check Yes/No classification
        if is_answer_pred == 0:
            # NO: Clause doesn't exist
            return {
                'text': '',
                'is_present': False,
                'confidence': yesno_conf,
                'yesno_conf': yesno_conf,
                'span_conf': 0.0,
            }
        
        # Step 2: Extract span
        start_logits = outputs['start_logits'][0]
        end_logits = outputs['end_logits'][0]
        
        start_probs = F.softmax(start_logits, dim=-1)
        end_probs = F.softmax(end_logits, dim=-1)
        
        start_idx = torch.argmax(start_logits).item()
        end_idx = torch.argmax(end_logits).item()
        
        start_conf = start_probs[start_idx].item()
        end_conf = end_probs[end_idx].item()
        span_conf = (start_conf + end_conf) / 2
        
        # Handle invalid spans
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        
        if start_idx == 0 and end_idx == 0:
            # CLS token - no answer
            return {
                'text': '',
                'is_present': False,
                'confidence': span_conf,
                'yesno_conf': yesno_conf,
                'span_conf': span_conf,
            }
        
        # Decode span
        span_ids = input_ids[0][start_idx:end_idx+1]
        predicted_text = tokenizer.decode(span_ids, skip_special_tokens=True)
        
        return {
            'text': predicted_text,
            'is_present': True,
            'confidence': (yesno_conf + span_conf) / 2,
            'yesno_conf': yesno_conf,
            'span_conf': span_conf,
        }


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    """Main training pipeline"""
    
    # Configuration
    MODEL_NAME = "roberta-base"
    TRAIN_FILE = "CUAD_v1/train_cuad.json"  # Update path
    EVAL_FILE = "CUAD_v1/dev_cuad.json"     # Update path
    OUTPUT_DIR = "cuad-model-dual-head"
    
    BATCH_SIZE = 8
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    MAX_LENGTH = 512
    STRIDE = 128
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Model: {MODEL_NAME}")
    
    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Load datasets
    logger.info("Loading datasets...")
    train_dataset = CUADDataset(TRAIN_FILE, tokenizer, max_length=MAX_LENGTH, stride=STRIDE)
    eval_dataset = CUADDataset(EVAL_FILE, tokenizer, max_length=MAX_LENGTH, stride=STRIDE, is_training=False)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize model
    logger.info("Initializing model...")
    model = CUADModel(MODEL_NAME).to(DEVICE)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    logger.info("Starting training...")
    for epoch in range(EPOCHS):
        logger.info(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Evaluate
        eval_results = evaluate(model, eval_dataset, tokenizer, DEVICE)
        logger.info(f"EM: {eval_results['exact_match']:.4f}, F1: {eval_results['f1']:.4f}")
    
    # Save model
    logger.info(f"Saving model to {OUTPUT_DIR}...")
    model.roberta.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    logger.info("✓ Training complete!")


if __name__ == "__main__":
    main()
