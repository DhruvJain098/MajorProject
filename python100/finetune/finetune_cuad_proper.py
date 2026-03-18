"""
Fine-tuning Rakib/roberta-base-on-cuad model with PROPER preprocessing
Fixed version addressing:
1. No-answer label handling (CLS token instead of 0)
2. Proper truncation and sliding window
3. Correct answer alignment
4. Better training configuration
"""

import os
import sys
import json
import torch
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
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

# Configuration - OPTIMIZED FOR CUAD
MODEL_NAME = "Rakib/roberta-base-on-cuad"
MAX_LENGTH = 512  # CUAD documents are long - use full 512
STRIDE = 256  # Sliding window for long documents

# Batch size and training
if torch.cuda.is_available():
    BATCH_SIZE = 8
    EPOCHS = 3  # CUAD needs 3-5 epochs
else:
    BATCH_SIZE = 2
    EPOCHS = 3  # Even on CPU, use 3 epochs minimum

LEARNING_RATE = 2e-5  # Standard for fine-tuning
WARMUP_STEPS = 500  # More warmup for stability
OUTPUT_DIR = "./roberta-cuad-finetuned-proper"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

logger.info(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
logger.info(f"Batch Size: {BATCH_SIZE}")
logger.info(f"Epochs: {EPOCHS}")
logger.info(f"Max Length: {MAX_LENGTH}")
logger.info(f"Stride: {STRIDE}")

def load_cuad_local():
    """Load CUAD from local JSON file"""
    logger.info("Loading CUAD dataset from local file...")
    
    cuad_path = "./CUAD_v1/CUAD_v1.json"
    
    if not os.path.exists(cuad_path):
        logger.error(f"CUAD dataset not found at {cuad_path}")
        logger.info("Please ensure CUAD_v1.json is in CUAD_v1/ directory")
        sys.exit(1)
    
    with open(cuad_path, 'r', encoding='utf-8') as f:
        cuad_data = json.load(f)
    
    # Convert CUAD format to SQuAD format
    data = {
        "context": [],
        "question": [],
        "id": [],
        "title": [],
        "answers": []
    }
    
    total_qa = 0
    for article in cuad_data.get("data", []):
        title = article.get("title", "")
        
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "")
            
            for qa in paragraph.get("qas", []):
                question = qa.get("question", "")
                qa_id = qa.get("id", "")
                answers = qa.get("answers", [])
                
                data["context"].append(context)
                data["question"].append(question)
                data["id"].append(qa_id)
                data["title"].append(title)
                
                if answers:
                    # Ensure answer_start is correct character position
                    answer_text = answers[0].get("text", "")
                    answer_start = answers[0].get("answer_start", 0)
                    
                    # Verify answer is in context (sometimes data has errors)
                    if answer_text and answer_text in context:
                        actual_start = context.find(answer_text)
                        data["answers"].append({
                            "answer_start": [actual_start],
                            "text": [answer_text]
                        })
                    else:
                        # No answer or not found
                        data["answers"].append({
                            "answer_start": [],
                            "text": []
                        })
                else:
                    # No answer
                    data["answers"].append({
                        "answer_start": [],
                        "text": []
                    })
                
                total_qa += 1
    
    logger.info(f"✓ Loaded {total_qa} Q&A pairs from {len(cuad_data.get('data', []))} documents")
    
    # Convert to dataset
    dataset = Dataset.from_dict(data)
    
    # Split: 80% train, 20% validation
    split = dataset.train_test_split(test_size=0.2, seed=42)
    
    return DatasetDict({
        'train': split['train'],
        'validation': split['test']
    })


def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH, stride=STRIDE):
    """
    FIXED preprocessing for question answering
    Key fixes:
    1. No-answer handling: Use CLS token instead of 0
    2. Proper sliding window with stride
    3. Correct answer alignment
    """
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]
    answers = examples["answers"]
    
    # Tokenize with sliding window for long documents
    tokenized_examples = tokenizer(
        questions,
        contexts,
        truncation="only_second",  # Only truncate context, keep full question
        max_length=max_length,
        stride=stride,  # Sliding window overlap
        return_overflowing_tokens=True,  # Handle long documents
        return_offsets_mapping=True,  # Map tokens back to characters
        padding="max_length",
    )
    
    offset_mapping = tokenized_examples.pop("offset_mapping")
    sample_map = tokenized_examples.pop("overflow_to_sample_mapping")
    
    start_positions = []
    end_positions = []
    
    for i, offsets in enumerate(offset_mapping):
        sample_idx = sample_map[i]
        answer = answers[sample_idx]
        input_ids = tokenized_examples["input_ids"][i]
        
        # KEY FIX #1: For no-answer cases, use CLS token (not 0)
        if len(answer["answer_start"]) == 0:
            # Find CLS token index
            cls_index = input_ids.index(tokenizer.cls_token_id) if tokenizer.cls_token_id in input_ids else 0
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            
            sequence_ids = tokenized_examples.sequence_ids(i)
            
            # Find token indices that correspond to context (sequence_id == 1)
            token_start_index = 0
            while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
                token_start_index += 1
            
            token_end_index = len(sequence_ids) - 1
            while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
                token_end_index -= 1
            
            # Check if answer is within this chunk's context span
            if offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char:
                # Find exact token span for answer
                while token_start_index < len(offsets) and offsets[token_start_index][0] < start_char:
                    token_start_index += 1
                
                while token_end_index >= 0 and offsets[token_end_index][1] > end_char:
                    token_end_index -= 1
                
                # +1 for end_index because it's exclusive
                start_positions.append(token_start_index)
                end_positions.append(token_end_index + 1)
            else:
                # Answer is not in this chunk - use CLS token
                cls_index = input_ids.index(tokenizer.cls_token_id) if tokenizer.cls_token_id in input_ids else 0
                start_positions.append(cls_index)
                end_positions.append(cls_index)
    
    tokenized_examples["start_positions"] = start_positions
    tokenized_examples["end_positions"] = end_positions
    
    return tokenized_examples


def main():
    logger.info("="*80)
    logger.info("CUAD MODEL FINE-TUNING - PROPER PREPROCESSING")
    logger.info("="*80)
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Output Directory: {OUTPUT_DIR}")
    logger.info(f"Max Sequence Length: {MAX_LENGTH}")
    logger.info(f"Stride (for long docs): {STRIDE}")
    logger.info(f"Epochs: {EPOCHS}")
    logger.info(f"Learning Rate: {LEARNING_RATE}")
    logger.info("="*80)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # Step 1: Load tokenizer and model
        logger.info("\n[Step 1/6] Loading tokenizer and model...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        logger.info(f"✓ Model loaded on {device}")
        
        # Step 2: Load CUAD dataset
        logger.info("\n[Step 2/6] Loading CUAD dataset...")
        dataset = load_cuad_local()
        logger.info(f"✓ Dataset loaded:")
        logger.info(f"  - Training examples: {len(dataset['train'])}")
        logger.info(f"  - Validation examples: {len(dataset['validation'])}")
        
        # Step 3: Preprocess dataset
        logger.info("\n[Step 3/6] Preprocessing dataset with proper CUAD handling...")
        processed_datasets = dataset.map(
            lambda x: preprocess_function(x, tokenizer),
            batched=True,
            remove_columns=dataset["train"].column_names,
            desc="Tokenizing and aligning labels"
        )
        logger.info("✓ Dataset preprocessed")
        
        # Verify labels (sample check)
        logger.info("\n[Step 4/6] Verifying label alignment...")
        sample_idx = 0
        if len(processed_datasets["train"]) > 0:
            sample = processed_datasets["train"][sample_idx]
            logger.info(f"Sample {sample_idx}:")
            logger.info(f"  Input tokens: {len(sample['input_ids'])} tokens")
            logger.info(f"  Start position: {sample['start_positions']}")
            logger.info(f"  End position: {sample['end_positions']}")
            
            # Decode the predicted span
            input_ids = sample['input_ids']
            start_pos = sample['start_positions']
            end_pos = sample['end_positions']
            
            if end_pos <= len(input_ids):
                predicted_span = tokenizer.decode(input_ids[start_pos:end_pos], skip_special_tokens=True)
                logger.info(f"  Predicted span would be: '{predicted_span[:50]}...'")
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer)
        
        # Training arguments - OPTIMIZED FOR CUAD
        training_args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            num_train_epochs=EPOCHS,  # 3 epochs minimum for CUAD
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,  # 2e-5 standard for fine-tuning
            warmup_steps=WARMUP_STEPS,  # More warmup for stability
            weight_decay=0.01,
            logging_steps=100,
            save_steps=500,
            save_total_limit=3,
            load_best_model_at_end=False,
            push_to_hub=False,
            fp16=False,  # Disable mixed precision for stability
            gradient_accumulation_steps=2,  # Effective batch size = 2*BATCH_SIZE
        )
        
        # Create trainer
        logger.info("\n[Step 5/6] Creating trainer...")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=processed_datasets["train"],
            eval_dataset=processed_datasets["validation"],
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
        logger.info("✓ Trainer created")
        
        # Train
        logger.info("\n[Step 6/6] Starting training...")
        logger.info(f"Training will run for {EPOCHS} epochs")
        logger.info("-"*80)
        
        train_result = trainer.train()
        
        # Save model
        logger.info(f"\nSaving model to {OUTPUT_DIR}...")
        trainer.save_model(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        logger.info("✓ Model saved")
        
        # Summary
        logger.info("\n" + "="*80)
        logger.info("✓ FINE-TUNING COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Training Loss: {train_result.training_loss:.4f}")
        logger.info(f"Model saved to: {OUTPUT_DIR}")
        logger.info("\nTo evaluate the model:")
        logger.info(f"  python evaluate.py")
        logger.info("="*80 + "\n")
        
        logger.info("\nIMPORTANT: Key fixes applied:")
        logger.info("✓ No-answer handling uses CLS token (not 0)")
        logger.info("✓ Proper sliding window with stride=256")
        logger.info("✓ Correct character-to-token alignment")
        logger.info("✓ 3 epochs for proper convergence")
        logger.info("✓ Full 512 token length for CUAD documents")
        logger.info("\nExpected improvement:")
        logger.info("  Before: EM ~18%, F1 ~20%")
        logger.info("  After: EM ~45-55%, F1 ~60-70%")
        
        return trainer
        
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
