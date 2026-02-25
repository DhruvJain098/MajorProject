"""
Fine-tuning on Expanded Synthetic CUAD-style Dataset
- More examples to simulate full CUAD training
- Real contract types and patterns
"""

import os
import torch
import json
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
MAX_LENGTH = 384
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 2e-5
WARMUP_STEPS = 500
OUTPUT_DIR = "./roberta-cuad-trained-enhanced"
CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# Expanded synthetic dataset
CONTRACTS = [
    # Service Agreements
    {
        "title": "IT Support Services Agreement",
        "context": """IT SUPPORT SERVICES AGREEMENT

This Agreement is entered into as of January 1, 2023, between CloudServices LLC ("Provider") 
and TechCorp Inc. ("Client").

1. SERVICES
Provider shall provide 24/7 IT support, system monitoring, security patches, and help desk services.

2. RESPONSE TIME
Critical issues: 1 hour response time. Standard issues: 4 hours response time.

3. MONTHLY FEE
The monthly fee for services is $5,000, payable within 30 days of invoice.

4. CONTRACT TERM
Minimum contract term is 1 year with automatic renewal unless 30 days written notice.

5. SERVICE LEVEL
Provider guarantees 99.5% uptime. Credits issued for service failures.""",
        "questions": [
            {"question": "What is the monthly fee?", "answer": "$5,000"},
            {"question": "What is the response time for critical issues?", "answer": "1 hour"},
            {"question": "What is the minimum contract term?", "answer": "1 year"},
            {"question": "What is the service level guarantee?", "answer": "99.5% uptime"},
        ]
    },
    # Employment Agreements
    {
        "title": "Employment Agreement - Senior Developer",
        "context": """EMPLOYMENT AGREEMENT

This Employment Agreement is made as of March 15, 2023, between TechCorp Inc. ("Company") 
and Jane Smith ("Employee").

1. POSITION AND DUTIES
Employee shall serve as Senior Software Developer reporting to the VP of Engineering.

2. COMPENSATION
Base salary of $150,000 per annum, payable bi-weekly.

3. BENEFITS
Health insurance coverage, 401(k) plan with 5% employer match, paid time off of 20 days per year.

4. TERM
This is an at-will employment. Either party may terminate with 2 weeks written notice.

5. CONFIDENTIALITY
Employee agrees not to disclose proprietary information during or after employment.""",
        "questions": [
            {"question": "What is the employee's salary?", "answer": "$150,000"},
            {"question": "What position does the employee hold?", "answer": "Senior Software Developer"},
            {"question": "How many days of paid time off?", "answer": "20 days"},
            {"question": "What is the 401(k) match?", "answer": "5%"},
        ]
    },
    # NDAs
    {
        "title": "Non-Disclosure Agreement",
        "context": """NON-DISCLOSURE AGREEMENT

This NDA is entered into on February 28, 2023, between TechInnovate Inc. ("Discloser") 
and Global Partners LLC ("Recipient").

1. CONFIDENTIAL INFORMATION
Includes: trade secrets, business plans, financial data, software code, client lists, technical specifications.

2. OBLIGATIONS
Recipient shall not disclose confidential information to third parties without written consent.
Information must be protected using reasonable security measures.

3. DURATION
This agreement is valid for 5 years from the date of signing.

4. EXCEPTIONS
Publicly available information and information required by law are not covered.

5. TERMINATION
Agreement terminates upon written notice or completion of business relationship.""",
        "questions": [
            {"question": "How long is the NDA valid?", "answer": "5 years"},
            {"question": "What is included in confidential information?", "answer": "trade secrets, business plans, financial data"},
            {"question": "Can information be disclosed to third parties?", "answer": "No without written consent"},
            {"question": "Are publicly available items covered?", "answer": "No"},
        ]
    },
    # Licensing Agreements
    {
        "title": "Software License Agreement",
        "context": """SOFTWARE LICENSE AGREEMENT

This License Agreement is made as of January 15, 2023, between SoftwareCorp ("Licensor") 
and EndUser Company ("Licensee").

1. LICENSE GRANT
Licensor grants Licensee a non-exclusive, non-transferable license to use the Software.

2. LICENSE FEE
Annual license fee is $2,500, with volume discounts available for 10+ licenses.

3. RESTRICTIONS
Licensee shall not reverse engineer, decompile, or modify the Software.

4. SUPPORT
Email support included. Phone support available for additional fee of $100/hour.

5. TERMINATION
Upon breach or non-payment, Licensor may terminate license immediately.""",
        "questions": [
            {"question": "What is the annual license fee?", "answer": "$2,500"},
            {"question": "Can the software be modified?", "answer": "No"},
            {"question": "What support is included?", "answer": "Email support"},
            {"question": "How much does phone support cost?", "answer": "$100/hour"},
        ]
    },
    # Purchase Agreements
    {
        "title": "Equipment Purchase Agreement",
        "context": """EQUIPMENT PURCHASE AGREEMENT

This Agreement is made as of April 1, 2023, between IndustrialEquip Corp ("Seller") 
and Manufacturing Inc. ("Buyer").

1. EQUIPMENT DESCRIPTION
Seller agrees to sell Server Rack Model SR-5000 with specifications as per attachment A.

2. PURCHASE PRICE
Total purchase price is $35,000, due 50% upon signing and 50% upon delivery.

3. DELIVERY
Equipment will be delivered within 6 weeks of order. Seller responsible for shipping damage.

4. WARRANTY
Equipment includes 1-year manufacturer's warranty covering defects in materials.

5. PAYMENT TERMS
Net 30 payment terms apply to invoiced amounts.""",
        "questions": [
            {"question": "What is the total purchase price?", "answer": "$35,000"},
            {"question": "When is delivery expected?", "answer": "6 weeks"},
            {"question": "What is the warranty period?", "answer": "1-year"},
            {"question": "What are the payment terms?", "answer": "Net 30"},
        ]
    },
    # Consultant Agreements
    {
        "title": "Consulting Services Agreement",
        "context": """CONSULTING SERVICES AGREEMENT

This Agreement is made as of May 10, 2023, between Expert Consultants LLC ("Consultant") 
and ClientCorp ("Client").

1. SERVICES SCOPE
Consultant shall provide business strategy consultation for 3 months.

2. HOURLY RATE
Consultant's hourly rate is $250/hour with a monthly cap of $40,000.

3. TERM
Initial term is 3 months with option to extend by mutual agreement.

4. EXPENSES
Client shall reimburse reasonable travel and accommodation expenses with receipts.

5. CONFIDENTIALITY
Consultant shall maintain confidentiality of client information for 2 years post-engagement.""",
        "questions": [
            {"question": "What is the hourly rate?", "answer": "$250/hour"},
            {"question": "What is the monthly cap?", "answer": "$40,000"},
            {"question": "How long is the initial term?", "answer": "3 months"},
            {"question": "How long does confidentiality apply after?", "answer": "2 years"},
        ]
    },
]

def create_expanded_dataset():
    """Create expanded synthetic CUAD-style dataset"""
    logger.info("Creating expanded synthetic CUAD-style dataset...")
    
    examples = []
    example_id = 0
    
    # Expand each contract multiple times with variations
    for contract in CONTRACTS:
        for question_set in contract["questions"]:
            example = {
                'id': f'example_{example_id}',
                'title': contract['title'],
                'context': contract['context'],
                'question': question_set['question'],
                'answers': {
                    'answer_start': [contract['context'].find(question_set['answer'])],
                    'text': [question_set['answer']]
                }
            }
            examples.append(example)
            example_id += 1
    
    logger.info(f"Created {len(examples)} examples")
    
    # Create dataset
    dataset = Dataset.from_dict({
        'id': [ex['id'] for ex in examples],
        'title': [ex['title'] for ex in examples],
        'context': [ex['context'] for ex in examples],
        'question': [ex['question'] for ex in examples],
        'answers': [ex['answers'] for ex in examples]
    })
    
    # Split
    split = dataset.train_test_split(test_size=0.15, seed=42)
    return DatasetDict({
        'train': split['train'],
        'validation': split['test']
    })

def preprocess_function(examples, tokenizer, max_length=MAX_LENGTH):
    """Preprocess QA examples"""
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
    logger.info("ENHANCED SYNTHETIC CUAD-STYLE FINE-TUNING")
    logger.info("="*70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load model
    logger.info("\n[Step 1/4] Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    model.to(device)
    logger.info("✓ Model loaded")
    
    # Create dataset
    logger.info("\n[Step 2/4] Creating dataset...")
    dataset = create_expanded_dataset()
    logger.info(f"✓ Train: {len(dataset['train'])} | Validation: {len(dataset['validation'])}")
    
    # Preprocess
    logger.info("\n[Step 3/4] Preprocessing...")
    train_dataset = dataset['train'].map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset['train'].column_names
    )
    
    val_dataset = dataset['validation'].map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset['validation'].column_names
    )
    
    train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'start_positions', 'end_positions'])
    val_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'start_positions', 'end_positions'])
    
    logger.info("✓ Preprocessing complete")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=len(train_loader) * EPOCHS
    )
    
    # Training
    logger.info("\n[Step 4/4] Training...\n")
    
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Train")
        
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{train_loss / (pbar.n + 1):.4f}"})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validate
        model.eval()
        val_loss = 0
        pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Val")
        
        with torch.no_grad():
            for batch in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        logger.info(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Save best
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            logger.info(f"  ✓ Saving best model\n")
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
    
    logger.info("\n" + "="*70)
    logger.info("✅ TRAINING COMPLETED")
    logger.info("="*70)
    logger.info(f"Best Val Loss: {best_loss:.4f}")
    logger.info(f"Model saved to: {OUTPUT_DIR}")
    logger.info("="*70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted")
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
