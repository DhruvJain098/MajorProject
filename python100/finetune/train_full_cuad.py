"""
Fine-tuning on Full CUAD Dataset
"""

import os
import torch
import json
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict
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
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

set_seed(42)

# Configuration
MODEL_NAME = "Rakib/roberta-base-on-cuad"
MAX_LENGTH = 384
STRIDE = 128
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
OUTPUT_DIR = "./roberta-cuad-trained-full"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")
if torch.cuda.is_available():
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

def load_cuad_dataset():
    """Load CUAD dataset - try multiple approaches"""
    logger.info("Attempting to load CUAD dataset...")
    
    try:
        # Try loading from HuggingFace
        logger.info("Loading from HuggingFace Hub...")
        dataset = load_dataset("cuad", cache_dir=CACHE_DIR)
        logger.info(f"✓ Dataset loaded successfully")
        logger.info(f"  Train: {len(dataset['train'])} examples")
        logger.info(f"  Validation: {len(dataset.get('dev', dataset.get('validation', {})))} examples")
        return dataset
    
    except Exception as e:
        logger.warning(f"Failed to load from Hub: {e}")
        logger.info("Trying alternative source...")
        
        # Alternative: Download from GitHub
        try:
            import urllib.request
            import json
            
            logger.info("Downloading CUAD from GitHub...")
            
            # Download train file
            train_url = "https://raw.githubusercontent.com/ThoughtfulAI/CUAD-V1/main/CUADv1.json"
            train_file = os.path.join(CACHE_DIR, "cuad_train.json")
            
            if not os.path.exists(train_file):
                logger.info("Downloading training data...")
                urllib.request.urlretrieve(train_url, train_file)
                logger.info("✓ Downloaded")
            
            # Load from JSON
            with open(train_file, 'r') as f:
                data = json.load(f)
            
            # Convert to HF dataset format
            logger.info("Converting to dataset format...")
            examples = []
            for doc in data['data']:
                for para in doc['paragraphs']:
                    context = para['context']
                    for qa in para['qas']:
                        examples.append({
                            'id': qa['id'],
                            'title': doc['title'],
                            'context': context,
                            'question': qa['question'],
                            'answers': {
                                'answer_start': [ans['answer_start'] for ans in qa['answers']],
                                'text': [ans['text'] for ans in qa['answers']]
                            }
                        })
            
            logger.info(f"✓ Loaded {len(examples)} examples from GitHub")
            
            # Create dataset
            dataset = Dataset.from_dict({
                'id': [ex['id'] for ex in examples],
                'title': [ex['title'] for ex in examples],
                'context': [ex['context'] for ex in examples],
                'question': [ex['question'] for ex in examples],
                'answers': [ex['answers'] for ex in examples]
            })
            
            # Split into train/validation
            split = dataset.train_test_split(test_size=0.1, seed=42)
            dataset = DatasetDict({
                'train': split['train'],
                'validation': split['test']
            })
            
            logger.info(f"✓ Dataset ready: {len(dataset['train'])} train, {len(dataset['validation'])} validation")
            return dataset
            
        except Exception as e2:
            logger.error(f"Failed to download from GitHub: {e2}")
            raise

def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH, stride=STRIDE):
    """Preprocess QA examples"""
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]
    answers = examples["answers"]
    
    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    
    offset_mapping = tokenized.pop("offset_mapping")
    sample_map = tokenized.pop("overflow_to_sample_mapping")
    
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
            
            sequence_ids = tokenized.sequence_ids(i)
            
            # Find context tokens
            token_start_index = 0
            while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
                token_start_index += 1
            
            token_end_index = len(offsets) - 1
            while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
                token_end_index -= 1
            
            # Find answer span
            if offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char:
                while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                    token_start_index += 1
                
                while token_end_index >= 0 and offsets[token_end_index][1] > end_char:
                    token_end_index -= 1
                
                start_positions.append(max(0, token_start_index))
                end_positions.append(min(len(offsets) - 1, token_end_index + 1))
            else:
                start_positions.append(0)
                end_positions.append(0)
    
    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    
    return tokenized

def main():
    logger.info("="*70)
    logger.info("FULL CUAD DATASET FINE-TUNING")
    logger.info("="*70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model and tokenizer
    logger.info("\n[Step 1/4] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model.to(device)
    logger.info("✓ Model loaded")
    
    # Load dataset
    try:
        logger.info("\n[Step 2/4] Loading CUAD dataset...")
        dataset = load_cuad_dataset()
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Please check internet connection or try manual download")
        return
    
    # Preprocess
    logger.info("\n[Step 3/4] Preprocessing dataset...")
    logger.info("This may take a few minutes...")
    
    train_dataset = dataset['train'].map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset['train'].column_names,
        desc="Processing training data"
    )
    
    validation_dataset = dataset.get('validation', dataset.get('dev')).map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset['validation'].column_names if 'validation' in dataset else dataset['dev'].column_names,
        desc="Processing validation data"
    )
    
    logger.info(f"✓ Preprocessing complete")
    logger.info(f"  Train: {len(train_dataset)} examples")
    logger.info(f"  Validation: {len(validation_dataset)} examples")
    
    # Set torch format
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'start_positions', 'end_positions'])
    validation_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'start_positions', 'end_positions'])
    
    # DataLoader
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)
    
    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_dataloader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=total_steps
    )
    
    # Training loop
    logger.info("\n[Step 4/4] Training...")
    logger.info("="*70)
    
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        logger.info(f"\n📊 Epoch {epoch+1}/{EPOCHS}")
        
        # Training
        model.train()
        total_train_loss = 0
        progress_bar = tqdm(train_dataloader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model(**batch)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            avg_train_loss = total_train_loss / (batch_idx + 1)
            progress_bar.set_postfix({"loss": f"{avg_train_loss:.4f}"})
        
        # Validation
        model.eval()
        total_val_loss = 0
        progress_bar = tqdm(val_dataloader, desc="Validating")
        
        with torch.no_grad():
            for batch in progress_bar:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_dataloader)
        avg_train_loss = total_train_loss / len(train_dataloader)
        
        logger.info(f"  Train Loss: {avg_train_loss:.4f}")
        logger.info(f"  Val Loss:   {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            logger.info(f"  ✓ Saving best model (val_loss: {avg_val_loss:.4f})")
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
    
    logger.info("\n" + "="*70)
    logger.info("✅ TRAINING COMPLETED")
    logger.info("="*70)
    logger.info(f"Best Validation Loss: {best_val_loss:.4f}")
    logger.info(f"Model saved to: {OUTPUT_DIR}")
    logger.info("="*70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
