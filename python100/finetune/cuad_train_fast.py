#!/usr/bin/env python3
"""
CUAD Dual-Head System - Fast Training Version
Optimized for quick iteration and validation
"""

import json
import logging
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm

# Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4
LEARNING_RATE = 3e-5
NUM_EPOCHS = 1  # Fast iteration: just 1 epoch for validation
MAX_LENGTH = 512
STRIDE = 128
MODEL_NAME = "roberta-base"
OUTPUT_DIR = "cuad-model-dual-head-fast"
TRAIN_FILE = "CUAD_v1/train_cuad.json"
DEV_FILE = "CUAD_v1/dev_cuad.json"

# For fast iteration, use subset of data
USE_SUBSET = True  # Set to False for full training
SUBSET_SIZE = 2000  # Use first 2000 QAs for testing

logger.info(f"Device: {DEVICE}")
logger.info(f"Using subset: {USE_SUBSET} (size: {SUBSET_SIZE})" if USE_SUBSET else "Using full dataset")

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class CUADExample:
    """Single CUAD QA example"""
    qas_id: str
    question: str
    context: str
    answer_text: str
    answer_start: int
    is_answer: bool  # False if answer doesn't exist (no-answer case)


class CUADDataset(Dataset):
    """CUAD Dataset with sliding windows and proper target computation"""
    
    def __init__(self, filepath: str, tokenizer, max_length=512, stride=128, subset_qa=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        # Load examples
        examples = self._load_examples(filepath, subset_qa)
        logger.info(f"Loaded {len(examples)} examples from {filepath}")
        
        # Create features
        self.features = self._create_features(examples)
        logger.info(f"Created {len(self.features)} features (windows)")
    
    def _load_examples(self, filepath: str, subset_qa: Optional[int] = None) -> List[CUADExample]:
        """Load CUAD JSON and convert to examples"""
        examples = []
        qa_count = 0
        
        with open(filepath) as f:
            data = json.load(f)
        
        for doc in data['data']:
            for paragraph in doc.get('paragraphs', []):
                context = paragraph.get('context', '').strip()
                
                for qa in paragraph.get('qas', []):
                    if subset_qa and qa_count >= subset_qa:
                        return examples
                    
                    qas_id = qa.get('id', '')
                    question = qa.get('question', '').strip()
                    answers = qa.get('answers', [])
                    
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
                        answer = answers[0]
                        examples.append(CUADExample(
                            qas_id=qas_id,
                            question=question,
                            context=context,
                            answer_text=answer.get('text', ''),
                            answer_start=answer.get('answer_start', -1),
                            is_answer=True
                        ))
                    
                    qa_count += 1
        
        return examples
    
    def _create_features(self, examples: List[CUADExample]) -> List[Dict]:
        """Create tokenized features with sliding windows"""
        features = []
        
        for ex_idx, example in enumerate(tqdm(examples, desc="Creating features")):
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
            
            for window_idx, offsets in enumerate(offset_mapping):
                feature = {
                    'input_ids': torch.tensor(tokenized['input_ids'][window_idx]),
                    'attention_mask': torch.tensor(tokenized['attention_mask'][window_idx]),
                    'token_type_ids': torch.tensor(tokenized['token_type_ids'][window_idx]),
                    'offset_mapping': offsets,
                    'example_idx': ex_idx,
                    'qas_id': example.qas_id,
                }
                
                # Compute targets
                if example.is_answer:
                    answer_start_char = example.answer_start
                    answer_end_char = answer_start_char + len(example.answer_text)
                    
                    sequence_ids = tokenized.sequence_ids(window_idx)
                    
                    # Find context span
                    context_start = None
                    context_end = None
                    for idx, seq_id in enumerate(sequence_ids):
                        if seq_id == 1:
                            if context_start is None:
                                context_start = idx
                            context_end = idx
                    
                    if context_start is None:
                        feature['start_position'] = 0
                        feature['end_position'] = 0
                        feature['is_answer'] = 0
                    else:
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
                        
                        feature['start_position'] = start_position if answer_in_window else 0
                        feature['end_position'] = end_position if answer_in_window else 0
                        feature['is_answer'] = 1 if answer_in_window else 0
                else:
                    # No-answer case
                    feature['start_position'] = 0  # CLS token
                    feature['end_position'] = 0    # CLS token
                    feature['is_answer'] = 0
                
                features.append(feature)
        
        return features
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = self.features[idx]
        return {
            'input_ids': feature['input_ids'],
            'attention_mask': feature['attention_mask'],
            'token_type_ids': feature['token_type_ids'],
            'start_positions': feature['start_position'],
            'end_positions': feature['end_position'],
            'is_answer': feature['is_answer'],
        }


# ============================================================================
# MODEL
# ============================================================================

class CUADModel(nn.Module):
    """Dual-head CUAD Model"""
    
    def __init__(self, model_name: str):
        super().__init__()
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.1)
        self.yesno_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2)
        )
    
    def forward(self, input_ids, attention_mask, token_type_ids,
                start_positions=None, end_positions=None, is_answer=None):
        """
        Args:
            input_ids: Token indices
            attention_mask: Attention mask
            token_type_ids: Token type IDs (question vs context)
            start_positions: Ground truth start position (for training)
            end_positions: Ground truth end position (for training)
            is_answer: Ground truth yes/no (for training)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            start_positions=start_positions,
            end_positions=end_positions,
            output_hidden_states=True
        )
        
        start_logits = outputs.start_logits
        end_logits = outputs.end_logits
        span_loss = outputs.loss if start_positions is not None else None
        
        # Yes/No classifier on [CLS] token
        cls_output = outputs.hidden_states[-1][:, 0, :]  # [CLS] from last layer
        cls_output = self.dropout(cls_output)
        yesno_logits = self.yesno_classifier(cls_output)
        
        # Combined loss
        if is_answer is not None and span_loss is not None:
            criterion = nn.CrossEntropyLoss()
            yesno_loss = criterion(yesno_logits, torch.tensor(is_answer, device=yesno_logits.device))
            total_loss = span_loss + yesno_loss
        else:
            total_loss = None
        
        return {
            'start_logits': start_logits,
            'end_logits': end_logits,
            'yesno_logits': yesno_logits,
            'loss': total_loss
        }


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, train_loader, optimizer, scheduler, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    for batch_idx, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch['token_type_ids'].to(device)
        start_positions = batch['start_positions'].to(device)
        end_positions = batch['end_positions'].to(device)
        is_answer = batch['is_answer'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            start_positions=start_positions,
            end_positions=end_positions,
            is_answer=is_answer
        )
        
        loss = outputs['loss']
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(train_loader)


def evaluate(model, eval_loader, device):
    """Evaluate on dev set"""
    model.eval()
    total_em = 0
    total_f1 = 0
    count = 0
    
    with torch.no_grad():
        progress_bar = tqdm(eval_loader, desc="Evaluating")
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            
            start_logits = outputs['start_logits'].cpu().numpy()
            end_logits = outputs['end_logits'].cpu().numpy()
            yesno_logits = outputs['yesno_logits'].cpu().numpy()
            
            for i in range(len(batch['input_ids'])):
                # Predictions
                start_pred = np.argmax(start_logits[i])
                end_pred = np.argmax(end_logits[i])
                yesno_pred = np.argmax(yesno_logits[i])
                
                # Simple metric
                if yesno_pred == 0:  # NO answer
                    em = 1 if batch['is_answer'][i].item() == 0 else 0
                    f1 = 1 if batch['is_answer'][i].item() == 0 else 0
                else:  # YES answer
                    em = 1 if (start_pred == batch['start_positions'][i].item() and
                              end_pred == batch['end_positions'][i].item() and
                              batch['is_answer'][i].item() == 1) else 0
                    f1 = em  # Simplified for quick evaluation
                
                total_em += em
                total_f1 += f1
                count += 1
    
    return total_em / count if count > 0 else 0, total_f1 / count if count > 0 else 0


# ============================================================================
# MAIN
# ============================================================================

def main():
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Batch size: {BATCH_SIZE}")
    logger.info(f"Epochs: {NUM_EPOCHS}")
    
    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # Load datasets
    logger.info("Loading train dataset...")
    subset_size = SUBSET_SIZE if USE_SUBSET else None
    train_dataset = CUADDataset(TRAIN_FILE, tokenizer, MAX_LENGTH, STRIDE, subset_size)
    
    logger.info("Loading dev dataset...")
    val_subset_size = subset_size // 5 if USE_SUBSET else None
    dev_dataset = CUADDataset(DEV_FILE, tokenizer, MAX_LENGTH, STRIDE, val_subset_size)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, num_workers=0)
    
    # Load model
    logger.info("Loading model...")
    model = CUADModel(MODEL_NAME).to(DEVICE)
    
    # Setup optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training loop
    logger.info(f"Starting training for {NUM_EPOCHS} epoch(s)...")
    for epoch in range(NUM_EPOCHS):
        logger.info(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Evaluate
        em, f1 = evaluate(model, dev_loader, DEVICE)
        logger.info(f"Dev EM: {em:.4f}, F1: {f1:.4f}")
    
    # Save model
    logger.info(f"Saving model to {OUTPUT_DIR}...")
    model.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # Also save yesno classifier
    torch.save(model.yesno_classifier.state_dict(), f"{OUTPUT_DIR}/yesno_classifier.pt")
    
    logger.info("Training complete!")
    logger.info(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
