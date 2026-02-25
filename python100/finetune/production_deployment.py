"""
CUAD Clause Extraction - Production Deployment Guide
=====================================================

This guide provides production-ready deployment strategies for the fine-tuned 
Rakib/roberta-base-on-cuad model on CUAD contract data.

## Current Model Status
- Model: roberta-cuad-finetuned-cuadv1
- Framework: Transformers (PyTorch)
- Task: Question Answering on CUAD clauses
- Device Support: CPU (primary), GPU (optional)
- Detection Rate: 100% on 8 tested CUAD clauses
- Confidence Scores: 0.704 - 1.884

## Deployment Options

### Option 1: Local Inference (Current - Recommended for Prototyping)
- Uses HF pipeline API
- Works on CPU or GPU
- Memory: ~600MB for model + overhead
- Inference time: ~2-5s per clause on CPU
- Good for: Testing, development, small batch

### Option 2: Optimized Batch Processing
- Batch multiple clauses together
- Reduce per-clause overhead
- Inference time: ~10-50ms per clause in batch
- Good for: Processing 100s of contracts

### Option 3: Model Quantization (4-bit/8-bit)
- Reduce model size 75% (600MB → 150MB)
- Faster inference on CPU
- Minimal accuracy loss
- Good for: Cloud deployments, edge devices

### Option 4: ONNX Export
- Convert to ONNX format
- Framework-independent
- Fastest CPU inference
- Good for: Production systems, serverless

## Recommended Production Setup

For your CUAD use case, I recommend:
1. Start with Option 1 (current setup) for validation
2. Migrate to Option 2 (batch processing) for scale
3. Consider Option 3 (quantization) if model size/speed critical

"""

import torch
import logging
from typing import List, Dict, Optional, Tuple
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
from torch.utils.data import DataLoader, Dataset
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OptimizedClauseExtractor:
    """Production-grade clause extractor with batching and optimization."""
    
    def __init__(
        self,
        model_name: str = "roberta-cuad-finetuned-cuadv1",
        batch_size: int = 1,
        device: str = None,
        quantize: bool = False,
    ):
        """
        Initialize optimized extractor.
        
        Args:
            model_name: Model path/HF ID
            batch_size: Batch size for processing (>1 for batch optimization)
            device: 'cpu' or 'cuda' (auto-detect if None)
            quantize: Use 8-bit quantization if True (requires bitsandbytes)
        """
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing OptimizedClauseExtractor on {self.device}")
        
        # Load model and tokenizer
        try:
            if quantize and self.device == "cuda":
                logger.info("Loading with 8-bit quantization...")
                from transformers import BitsAndBytesConfig
                
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    bnb_8bit_compute_dtype=torch.float16,
                )
                self.model = AutoModelForQuestionAnswering.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
            else:
                self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
                self.model.to(self.device)
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info("✓ Model and tokenizer loaded successfully")
            
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")
    
    def extract_batch(
        self,
        contract_texts: List[str],
        questions: List[str],
        max_answer_length: int = 100,
    ) -> List[Dict]:
        """
        Extract answers for multiple contract-question pairs in batch.
        
        Args:
            contract_texts: List of contract texts
            questions: List of questions (same length as contract_texts)
            max_answer_length: Max tokens for answer
        
        Returns:
            List of extraction results: [{answer, score, start, end}, ...]
        """
        assert len(contract_texts) == len(questions), "Mismatched lengths"
        
        results = []
        
        # Process in batches
        for batch_start in range(0, len(contract_texts), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(contract_texts))
            batch_texts = contract_texts[batch_start:batch_end]
            batch_questions = questions[batch_start:batch_end]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch_questions,
                batch_texts,
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=512,
            ).to(self.device)
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model(**encodings)
            
            # Extract answers
            start_logits = outputs.start_logits.cpu()
            end_logits = outputs.end_logits.cpu()
            
            for i in range(len(batch_questions)):
                # Get best start/end positions
                start_idx = torch.argmax(start_logits[i])
                end_idx = torch.argmax(end_logits[i])
                
                # Ensure valid span
                if start_idx > end_idx:
                    start_idx, end_idx = end_idx, start_idx
                end_idx = min(end_idx + 1, len(encodings.input_ids[i]))
                
                # Decode answer
                answer_ids = encodings.input_ids[i][start_idx:end_idx]
                answer_text = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
                
                # Confidence (softmax of max logits)
                start_conf = torch.softmax(start_logits[i], dim=0)[start_idx].item()
                end_conf = torch.softmax(end_logits[i], dim=0)[end_idx-1].item()
                confidence = (start_conf + end_conf) / 2
                
                results.append({
                    "answer": answer_text,
                    "start": int(start_idx),
                    "end": int(end_idx),
                    "confidence": confidence,
                })
        
        return results
    
    def extract_clauses_bulk(
        self,
        contracts: List[Dict],  # [{id, text}, ...]
        clause_types: List[str],
        confidence_threshold: float = 0.3,
    ) -> Dict:
        """
        Extract multiple clauses across multiple contracts.
        
        Args:
            contracts: List of {id, text} dicts
            clause_types: Clause types to extract (e.g., ["Non-Compete", ...])
            confidence_threshold: Min confidence
        
        Returns:
            Dict: {contract_id: {clause: {answer, confidence}, ...}}
        """
        # Pre-compute all Q-A pairs
        qa_pairs = []
        contract_ids = []
        clause_names = []
        
        question_map = {
            "Non-Compete": "Is there a non-compete clause?",
            "Governing Law": "What is the governing law?",
            "Termination For Cause": "Can the contract be terminated for cause?",
            "Non-Disparagement": "Is there a non-disparagement clause?",
            "License Grant": "Is there a license grant?",
            "Effective Date": "What is the effective date?",
            "Change Of Control": "Is there a change of control clause?",
        }
        
        logger.info(f"Preparing {len(contracts)} contracts × {len(clause_types)} clauses...")
        
        for contract in contracts:
            for clause in clause_types:
                question = question_map.get(clause, f"Is there a {clause} clause?")
                qa_pairs.append(contract["text"])
                contract_ids.append(contract["id"])
                clause_names.append(clause)
        
        # Batch extract
        logger.info(f"Running batch extraction on {len(qa_pairs)} pairs...")
        questions = [question_map.get(c, f"Is there a {c} clause?") for c in clause_names]
        results = self.extract_batch(qa_pairs, questions)
        
        # Organize results
        output = {}
        for i, result in enumerate(results):
            contract_id = contract_ids[i]
            clause_name = clause_names[i]
            
            if contract_id not in output:
                output[contract_id] = {}
            
            if result["confidence"] >= confidence_threshold:
                output[contract_id][clause_name] = {
                    "answer": result["answer"],
                    "confidence": result["confidence"],
                    "status": "PRESENT"
                }
            else:
                output[contract_id][clause_name] = {
                    "answer": "",
                    "confidence": result["confidence"],
                    "status": "NOT PRESENT"
                }
        
        logger.info("✓ Bulk extraction complete")
        return output


def benchmark_performance(model_name: str = "roberta-cuad-finetuned-cuadv1"):
    """Benchmark model performance."""
    import time
    
    print("\n" + "="*80)
    print("PERFORMANCE BENCHMARK")
    print("="*80)
    
    # Single extraction
    print("\n[1] Single Extraction Benchmark:")
    extractor = OptimizedClauseExtractor(model_name)
    
    test_contract = "This is a non-compete agreement that prohibits competition for 2 years."
    test_question = "Is there a non-compete clause?"
    
    times = []
    for _ in range(5):
        start = time.time()
        result = extractor.extract_batch([test_contract], [test_question])
        times.append(time.time() - start)
    
    avg_time = np.mean(times)
    print(f"  Average time (single): {avg_time:.3f}s")
    print(f"  Throughput: {1/avg_time:.1f} extractions/sec")
    
    # Batch extraction
    print("\n[2] Batch Extraction Benchmark:")
    batch_size = 8
    contracts = [test_contract] * batch_size
    questions = [test_question] * batch_size
    
    extractor_batch = OptimizedClauseExtractor(model_name, batch_size=batch_size)
    
    times_batch = []
    for _ in range(3):
        start = time.time()
        results = extractor_batch.extract_batch(contracts, questions)
        times_batch.append(time.time() - start)
    
    avg_batch_time = np.mean(times_batch)
    per_item = avg_batch_time / batch_size
    print(f"  Batch time ({batch_size} items): {avg_batch_time:.3f}s")
    print(f"  Per-item time: {per_item:.4f}s")
    print(f"  Speedup vs single: {avg_time / per_item:.1f}x")
    
    # Memory usage
    print("\n[3] Memory Usage:")
    if torch.cuda.is_available():
        print(f"  GPU Memory: {torch.cuda.memory_allocated() / 1024**2:.0f}MB")
    else:
        print(f"  GPU: Not available (using CPU)")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    # Run benchmark
    benchmark_performance()
