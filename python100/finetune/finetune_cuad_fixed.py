"""
Fine-tuning Rakib/roberta-base-on-cuad model with improved dataset handling
"""

import os
import sys
import json
import torch
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set seed for reproducibility
set_seed(42)

# Configuration
MODEL_NAME = "Rakib/roberta-base-on-cuad"
MAX_LENGTH = 256  # Reduced for faster training
STRIDE = 128

# Adjust batch size based on available GPU memory
if torch.cuda.is_available():
    BATCH_SIZE = 8
else:
    BATCH_SIZE = 2  # Smaller for CPU

EPOCHS = 1
LEARNING_RATE = 2e-5
WARMUP_STEPS = 100
OUTPUT_DIR = "./roberta-cuad-finetuned"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

logger.info(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
logger.info(f"Batch Size: {BATCH_SIZE}")

def create_sample_dataset():
    """Create a sample QA dataset for demonstration"""
    logger.info("Creating sample QA dataset for training...")
    
    # Sample data based on legal contracts
    data = {
        "context": [
            "This Agreement is entered into effective as of January 1, 2023 between Company A and Company B. "
            "The parties hereby agree to perform services as outlined herein. Company A shall provide consulting services. "
            "Company B shall pay Company A monthly compensation of $10,000. The term of this agreement shall be one year from the effective date. "
            "Either party may terminate with 30 days written notice.",
            
            "The Software License Agreement governs the use of the Software. "
            "The licensee is granted a non-exclusive, non-transferable license to use the Software. "
            "The software is provided as-is without warranty. The licensee shall not reverse engineer the software. "
            "Fees are $1,000 per year. This agreement terminates on breach.",
            
            "Employment Agreement between Company and Employee effective March 15, 2023. "
            "Employee position: Senior Developer. Base salary: $120,000 per annum. "
            "Employee shall work full-time. Benefits include health insurance and 401k matching. "
            "Either party may terminate employment with 2 weeks notice. Confidentiality obligations apply after termination.",
            
            "Service Agreement for IT Support Services. Provider shall provide 24/7 support. "
            "Response time: 1 hour for critical issues. Support hours included in subscription. "
            "Monthly fee: $5,000. Minimum contract term: 1 year. Auto-renewal unless cancelled 30 days prior.",
            
            "The Non-Disclosure Agreement requires that all confidential information be protected. "
            "Confidential information includes trade secrets and proprietary data. "
            "Recipient shall not disclose to third parties without written consent. "
            "This agreement survives for 3 years after termination of relationship."
        ],
        
        "question": [
            "What is the monthly compensation amount?",
            "Is the software provided with warranty?",
            "What is the employee's salary?",
            "What is the response time for critical issues?",
            "How long does the NDA survive?"
        ],
        
        "id": ["q1", "q2", "q3", "q4", "q5"],
        
        "title": ["Service Agreement", "License", "Employment", "IT Support", "NDA"],
        
        "answers": [
            {"answer_start": [230], "text": ["$10,000"]},
            {"answer_start": [95], "text": ["as-is without warranty"]},
            {"answer_start": [165], "text": ["$120,000"]},
            {"answer_start": [95], "text": ["1 hour"]},
            {"answer_start": [245], "text": ["3 years"]}
        ]
    }
    
    # For streaming dataset
    dataset = Dataset.from_dict(data)
    
    # Split into train and validation
    split = dataset.train_test_split(test_size=0.2, seed=42)
    
    return DatasetDict({
        'train': split['train'],
        'validation': split['test']
    })

def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH, stride=STRIDE):
    """Preprocess dataset for question answering"""
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]
    answers = examples["answers"]
    
    # Tokenize
    tokenized_examples = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    
    offset_mapping = tokenized_examples.pop("offset_mapping")
    sample_map = tokenized_examples.pop("overflow_to_sample_mapping")
    
    start_positions = []
    end_positions = []
    
    for i, offsets in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        
        if len(answer["answer_start"]) == 0:
            start_positions.append(0)
            end_positions.append(0)
        else:
            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            
            sequence_ids = tokenized_examples.sequence_ids(i)
            
            # Find context span
            token_start_index = 0
            while sequence_ids[token_start_index] != 1:
                token_start_index += 1
            
            token_end_index = len(offsets) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1
            
            # Check if answer is in context
            if offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char:
                while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                    token_start_index += 1
                
                while token_end_index >= 0 and offsets[token_end_index][1] > end_char:
                    token_end_index -= 1
                
                start_positions.append(token_start_index)
                end_positions.append(token_end_index + 1)
            else:
                start_positions.append(0)
                end_positions.append(0)
    
    tokenized_examples["start_positions"] = start_positions
    tokenized_examples["end_positions"] = end_positions
    
    return tokenized_examples

def main():
    logger.info("="*70)
    logger.info("CUAD Model Fine-Tuning with Sample Dataset")
    logger.info("="*70)
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info("="*70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # Load tokenizer and model
        logger.info("\n[Step 1/5] Loading tokenizer and model...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        logger.info("✓ Model and tokenizer loaded")
        
        # Create sample dataset
        logger.info("[Step 2/5] Creating sample dataset...")
        dataset = create_sample_dataset()
        logger.info(f"✓ Dataset created: {len(dataset['train'])} training,  {len(dataset['validation'])} validation examples")
        
        # Preprocess
        logger.info("[Step 3/5] Preprocessing dataset...")
        processed_datasets = dataset.map(
            lambda x: preprocess_function(x, tokenizer),
            batched=True,
            remove_columns=dataset["train"].column_names,
            desc="Tokenizing dataset"
        )
        logger.info("✓ Dataset preprocessed")
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            warmup_steps=WARMUP_STEPS,
            weight_decay=0.01,
            logging_steps=1,
            save_steps=2,
            save_total_limit=2,
            load_best_model_at_end=False,
            push_to_hub=False,
            fp16=False,  # Disable mixed precision for compatibility
        )
        
        # Create trainer
        logger.info("[Step 4/5] Creating trainer...")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=processed_datasets["train"],
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
        logger.info("✓ Trainer created")
        
        # Train
        logger.info("[Step 5/5] Starting training...\n")
        train_result = trainer.train()
        
        # Save
        logger.info(f"\nSaving model to {OUTPUT_DIR}...")
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        logger.info("✓ Model saved")
        
        logger.info("\n" + "="*70)
        logger.info("✓ FINE-TUNING COMPLETED SUCCESSFULLY")
        logger.info("="*70)
        if hasattr(train_result, 'training_loss'):
            logger.info(f"Final Training Loss: {train_result.training_loss:.4f}")
        logger.info(f"Model saved to: {OUTPUT_DIR}")
        logger.info("="*70)
        
        return trainer
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
