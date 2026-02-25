"""
Fine-tuning Rakib/roberta-base-on-cuad model on CUAD (Contract Understanding Attentive Dataset)
"""

import os
import sys
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed
)
import logging
from tqdm import tqdm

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
DATASET_NAME = "cuad"
MAX_LENGTH = 384
STRIDE = 128

# Adjust batch size based on available GPU memory
if torch.cuda.is_available():
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    if gpu_memory < 4:
        BATCH_SIZE = 4
    elif gpu_memory < 8:
        BATCH_SIZE = 8
    else:
        BATCH_SIZE = 16
else:
    BATCH_SIZE = 4  # Smaller batch size for CPU

EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
OUTPUT_DIR = "./roberta-cuad-finetuned"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

logger.info(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
logger.info(f"Batch Size: {BATCH_SIZE}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

def load_and_prepare_dataset():
    """Load CUAD dataset and split into train/validation"""
    logger.info(f"Loading {DATASET_NAME} dataset...")
    
    try:
        dataset = load_dataset(DATASET_NAME)
        logger.info(f"Dataset loaded successfully")
        logger.info(f"Dataset splits: {dataset.keys()}")
        if 'train' in dataset:
            logger.info(f"Train size: {len(dataset['train'])}")
        if 'dev' in dataset or 'validation' in dataset:
            val_key = 'dev' if 'dev' in dataset else 'validation'
            logger.info(f"Validation size: {len(dataset[val_key])}")
        
        return dataset
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.info("Attempting with streaming mode...")
        dataset = load_dataset(DATASET_NAME, streaming=True)
        return dataset

def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH, stride=STRIDE):
    """Preprocess dataset for question answering task"""
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]
    answers = examples["answers"]
    
    # Tokenize with padding and truncation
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
    
    # Map token indices to character positions
    offset_mapping = tokenized_examples.pop("offset_mapping")
    sample_map = tokenized_examples.pop("overflow_to_sample_mapping")
    
    # Initialize start and end positions
    start_positions = []
    end_positions = []
    
    for i, offsets in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        
        # Handle case where answer is empty
        if len(answer["answer_start"]) == 0:
            start_positions.append(0)
            end_positions.append(0)
        else:
            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            
            # Find token index corresponding to answer position
            sequence_ids = tokenized_examples.sequence_ids(i)
            
            # Find start position
            token_start_index = 0
            while sequence_ids[token_start_index] != 1:
                token_start_index += 1
            
            # Find end position
            token_end_index = len(offsets) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1
            
            # Check if answer is in the span
            if offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char:
                # Find answer start token
                while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                    token_start_index += 1
                
                # Find answer end token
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
    logger.info("Starting CUAD Fine-tuning Pipeline")
    logger.info("="*70)
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Dataset: {DATASET_NAME}")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info("="*70)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load tokenizer and model
    try:
        logger.info("\n[Step 1/5] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        logger.info("✓ Tokenizer loaded")
        
        logger.info("[Step 2/5] Loading model...")
        model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        logger.info("✓ Model loaded")
        
        # Move model to device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.error("Please check your internet connection and try again")
        sys.exit(1)
    
    # Load dataset
    try:
        logger.info("[Step 3/5] Loading CUAD dataset...")
        dataset = load_and_prepare_dataset()
        logger.info("✓ Dataset loaded")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        sys.exit(1)
    
    # Preprocess dataset
    try:
        logger.info("[Step 4/5] Preprocessing dataset...")
        processed_datasets = dataset.map(
            lambda x: preprocess_function(x, tokenizer),
            batched=True,
            remove_columns=dataset["train"].column_names if hasattr(dataset, '__getitem__') else None,
            desc="Running tokenizer on dataset",
            batch_size=100
        )
        logger.info("✓ Dataset preprocessed")
    except Exception as e:
        logger.error(f"Failed to preprocess dataset: {e}")
        sys.exit(1)
    
    # Prepare data collator
    data_collator = DataCollatorWithPadding(tokenizer)
    
    # Training arguments with optimized settings
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,
        save_steps=500,
        eval_steps=500,
        evaluation_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        push_to_hub=False,
        fp16=torch.cuda.is_available(),
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
    )
    
    # Create trainer
    try:
        logger.info("[Step 5/5] Setting up trainer...")
        
        # Get dataset splits
        train_dataset = processed_datasets["train"] if "train" in processed_datasets else processed_datasets[0]
        eval_key = "dev" if "dev" in processed_datasets else ("validation" if "validation" in processed_datasets else None)
        eval_dataset = processed_datasets[eval_key] if eval_key else None
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
        logger.info("✓ Trainer created")
        
    except Exception as e:
        logger.error(f"Failed to create trainer: {e}")
        sys.exit(1)
    
    # Fine-tune the model
    try:
        logger.info("\n" + "="*70)
        logger.info("STARTING FINE-TUNING")
        logger.info("="*70)
        train_result = trainer.train()
        logger.info("✓ Fine-tuning completed")
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        logger.info("Saving checkpoint...")
        trainer.save_model(f"{OUTPUT_DIR}/interrupted_checkpoint")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)
    
    # Save the model
    try:
        logger.info(f"\nSaving model to {OUTPUT_DIR}...")
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        logger.info("✓ Model saved")
    except Exception as e:
        logger.error(f"Failed to save model: {e}")
        sys.exit(1)
    
    # Evaluate on dev set
    try:
        logger.info("Evaluating on validation set...")
        eval_result = trainer.evaluate()
        logger.info("✓ Evaluation completed")
    except Exception as e:
        logger.warning(f"Evaluation failed: {e}")
        eval_result = {}
    
    # Print results
    logger.info("\n" + "="*70)
    logger.info("TRAINING COMPLETED SUCCESSFULLY")
    logger.info("="*70)
    if train_result:
        logger.info(f"Training Loss: {train_result.training_loss:.4f}")
    if eval_result:
        for key, value in eval_result.items():
            if isinstance(value, (int, float)):
                logger.info(f"{key}: {value:.4f}")
    logger.info(f"Model saved to: {OUTPUT_DIR}")
    logger.info("="*70)
    
    return trainer, eval_result

if __name__ == "__main__":
    main()
