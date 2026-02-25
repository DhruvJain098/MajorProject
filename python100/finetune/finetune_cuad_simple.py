"""
Manual fine-tuning of Rakib/roberta-base-on-cuad model without Trainer API
"""

import os
import torch
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    set_seed,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
import logging
from torch.utils.data import DataLoader
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

set_seed(42)

# Configuration
MODEL_NAME = "Rakib/roberta-base-on-cuad"
MAX_LENGTH = 256
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 2e-5
WARMUP_STEPS = 50
OUTPUT_DIR = "./roberta-cuad-finetuned"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

device = torch.device("cpu")  # Use CPU
logger.info(f"Using device: {device}")

def create_sample_dataset():
    """Create sample QA dataset"""
    logger.info("Creating sample dataset...")
    
    data = {
        "context": [
            "This Agreement is entered into effective as of January 1, 2023 between Company A and Company B. "
            "The parties hereby agree to perform services. Company A shall provide consulting services. "
            "Company B shall pay Company A $10,000 monthly. The term is one year. "
            "Either party may terminate with 30 days notice.",
            
            "The Software License Agreement governs use. "
            "The licensee is granted non-exclusive license. "
            "Software is provided as-is without warranty. "
            "Fees are $1,000 per year.",
            
            "Employment Agreement effective March 15, 2023. "
            "Position: Senior Developer. Base salary: $120,000 per annum. "
            "Full-time employment. Benefits include health insurance and 401k matching. "
            "Either party may terminate with 2 weeks notice.",
            
            "Service Agreement for IT Support. Provider provides 24/7 support. "
            "Response time: 1 hour for critical issues. "
            "Monthly fee: $5,000. Minimum contract term: 1 year.",
            
            "The Non-Disclosure Agreement requires confidential information protection. "
            "Recipient shall not disclose without written consent. "
            "This agreement survives for 3 years after termination."
        ],
        
        "question": [
            "What is the monthly compensation?",
            "Is the software provided with warranty?",
            "What is the employee's salary?",
            "What is the response time?",
            "How long does NDA survive?"
        ],
        
        "id": ["q1", "q2", "q3", "q4", "q5"],
        "title": ["Service", "License", "Employment", "IT", "NDA"],
        
        "answers": [
            {"answer_start": [185], "text": ["$10,000"]},
            {"answer_start": [105], "text": ["as-is without warranty"]},
            {"answer_start": [155], "text": ["$120,000"]},
            {"answer_start": [90], "text": ["1 hour"]},
            {"answer_start": [230], "text": ["3 years"]}
        ]
    }
    
    dataset = Dataset.from_dict(data)
    split = dataset.train_test_split(test_size=0.2, seed=42)
    
    return DatasetDict({'train': split['train'], 'validation': split['test']})

def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH):
    """Preprocess QA data"""
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]
    answers = examples["answers"]
    
    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        padding="max_length",
        return_offsets_mapping=True,
    )
    
    offset_mapping = tokenized.pop("offset_mapping")
    start_positions = []
    end_positions = []
    
    for i, offsets in enumerate(offset_mapping):
        answer = answers[i]
        
        if len(answer["answer_start"]) == 0:
            start_positions.append(0)
            end_positions.append(0)
        else:
            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            
            token_start_index = 0
            while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                token_start_index += 1
            
            token_end_index = len(offsets) - 1
            while token_end_index >= 0 and offsets[token_end_index][1] > end_char:
                token_end_index -= 1
            
            start_positions.append(max(0, token_start_index))
            end_positions.append(min(len(offsets) - 1, token_end_index + 1))
    
    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    
    return tokenized

def main():
    logger.info("="*70)
    logger.info("CUAD Fine-Tuning (Manual PyTorch)")
    logger.info("="*70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model and tokenizer
    logger.info("\nStep 1: Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model.to(device)
    logger.info("✓ Model loaded")
    
    # Create dataset
    logger.info("\nStep 2: Creating dataset...")
    dataset = create_sample_dataset()
    logger.info(f"✓ Dataset created: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    
    # Preprocess
    logger.info("\nStep 3: Preprocessing data...")
    train_dataset = dataset['train'].map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset['train'].column_names
    )
    logger.info("✓ Preprocessing complete")
    
    # Add torch format
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'start_positions', 'end_positions'])
    
    # DataLoader
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_dataloader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps
    )
    
    # Training loop
    logger.info("\nStep 4: Training...")
    logger.info("="*70)
    
    model.train()
    total_loss = 0
    
    for epoch in range(EPOCHS):
        logger.info(f"\nEpoch {epoch+1}/{EPOCHS}")
        progress_bar = tqdm(train_dataloader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})
    
    # Save model
    logger.info("\nStep 5: Saving model...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info(f"✓ Model saved to {OUTPUT_DIR}")
    
    logger.info("\n" + "="*70)
    logger.info("✓ FINE-TUNING COMPLETED SUCCESSFULLY")
    logger.info("="*70)
    logger.info(f"Total training loss: {total_loss:.4f}")
    logger.info(f"Model saved to: {OUTPUT_DIR}")
    logger.info("="*70)

if __name__ == "__main__":
    main()
