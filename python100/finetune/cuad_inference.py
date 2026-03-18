"""
CUAD Dual-Head Model - Inference Wrapper and Testing

Simple interface to use the trained model for clause extraction.
"""

import torch
from transformers import AutoTokenizer
from cuad_dual_head_system import CUADModel, extract_clause
import json
from typing import List, Dict


class CUADExtractor:
    """High-level interface for CUAD clause extraction"""
    
    def __init__(self, model_path: str = "cuad-model-dual-head", device: str = None):
        """
        Initialize extractor.
        
        Args:
            model_path: Path to saved model directory
            device: torch device (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading model from {model_path}...")
        self.model = CUADModel().to(self.device)
        # Load state_dict if available
        try:
            checkpoint = torch.load(f"{model_path}/pytorch_model.bin", map_location=self.device)
            self.model.load_state_dict(checkpoint)
        except:
            print("✓ Initialized model with random weights (not yet trained)")
        
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        self.model.eval()
        print(f"✓ Model loaded on {self.device}")
    
    def extract_single(
        self,
        context: str,
        question: str,
        return_confidence: bool = True,
    ) -> Dict:
        """
        Extract single clause.
        
        Args:
            context: Contract text
            question: Clause question (e.g., "Is there a non-compete clause?")
            return_confidence: Include confidence scores
        
        Returns:
            Dict with extracted clause info
        """
        return extract_clause(
            self.model,
            self.tokenizer,
            context,
            question,
            device=self.device
        )
    
    def extract_multiple(
        self,
        context: str,
        clauses: List[str],
    ) -> Dict[str, Dict]:
        """
        Extract multiple clauses from single contract.
        
        Args:
            context: Contract text
            clauses: List of clause names
                e.g., ["Non-Compete", "Governing Law", "Termination"]
        
        Returns:
            Dict mapping clause names to extraction results
        """
        # Map clause names to questions
        clause_questions = {
            "Non-Compete": "Is there a non-compete clause?",
            "Governing Law": "What is the governing law?",
            "Termination": "Can the contract be terminated for cause?",
            "Effective Date": "What is the effective date?",
            "License Grant": "Is there a license grant?",
            "IP Ownership": "Who owns the intellectual property?",
            "Confidentiality": "Is there a confidentiality clause?",
            # Add more as needed
        }
        
        results = {}
        for clause in clauses:
            question = clause_questions.get(clause, f"Is there a {clause} clause?")
            results[clause] = self.extract_single(context, question)
        
        return results
    
    def extract_from_file(
        self,
        json_file: str,
    ) -> Dict:
        """
        Extract clauses from CUAD JSON file.
        
        Expected format:
        {
            "data": [
                {
                    "title": "contract_1",
                    "paragraphs": [
                        {
                            "context": "contract text...",
                            "qas": [
                                {
                                    "id": "q_001",
                                    "question": "Is there a non-compete clause?",
                                    "answers": []  # expected answers (for eval)
                                }
                            ]
                        }
                    ]
                }
            ]
        }
        """
        results = {}
        
        with open(json_file) as f:
            data = json.load(f)
        
        for doc in data.get('data', []):
            doc_title = doc.get('title', 'unknown')
            doc_results = {}
            
            for paragraph in doc.get('paragraphs', []):
                context = paragraph.get('context', '')
                
                for qa in paragraph.get('qas', []):
                    qas_id = qa.get('id', '')
                    question = qa.get('question', '')
                    
                    extraction = self.extract_single(context, question)
                    doc_results[qas_id] = extraction
            
            results[doc_title] = doc_results
        
        return results
    
    def print_results(self, results: Dict, show_confidence: bool = True):
        """Pretty print extraction results"""
        if isinstance(results, dict) and 'text' in results:
            # Single extraction
            status = "✓ FOUND" if results.get('is_present') else "✗ NOT FOUND"
            print(f"\n{status}")
            if results.get('text'):
                print(f"Text: {results['text']}")
            if show_confidence:
                print(f"Confidence: {results.get('confidence', 0):.3f}")
        else:
            # Multiple extractions
            for clause_name, result in results.items():
                status = "✓" if result.get('is_present') else "✗"
                print(f"\n{status} {clause_name}")
                print(f"   Status: {'FOUND' if result.get('is_present') else 'NOT FOUND'}")
                if result.get('text'):
                    preview = result['text'][:80] + "..." if len(result['text']) > 80 else result['text']
                    print(f"   Text: {preview}")
                if show_confidence:
                    print(f"   Confidence: {result.get('confidence', 0):.3f}")


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def example_1_single_extraction():
    """Example 1: Extract single clause"""
    print("\n" + "="*80)
    print("EXAMPLE 1: Single Clause Extraction")
    print("="*80)
    
    extractor = CUADExtractor()
    
    contract = """
    EMPLOYMENT AGREEMENT
    
    This agreement is effective as of January 1, 2024.
    
    The employee agrees not to engage in competing business for 2 years
    after termination within 100 miles of company offices.
    
    This agreement is governed by California law.
    """
    
    result = extractor.extract_single(
        context=contract,
        question="Is there a non-compete clause?"
    )
    
    print("\nResult:")
    extractor.print_results(result)


def example_2_multiple_clauses():
    """Example 2: Extract multiple clauses"""
    print("\n" + "="*80)
    print("EXAMPLE 2: Multiple Clause Extraction")
    print("="*80)
    
    extractor = CUADExtractor()
    
    contract = """
    SERVICE AGREEMENT
    
    Effective Date: January 15, 2024
    
    This agreement is governed by New York law.
    
    Party A agrees to provide services in confidence.
    
    Neither party shall compete for 18 months after termination.
    """
    
    clauses = [
        "Effective Date",
        "Governing Law", 
        "Confidentiality",
        "Non-Compete"
    ]
    
    results = extractor.extract_multiple(contract, clauses)
    
    print("\nResults:")
    extractor.print_results(results)


def example_3_from_file():
    """Example 3: Extract from CUAD JSON file"""
    print("\n" + "="*80)
    print("EXAMPLE 3: Extraction from CUAD File")
    print("="*80)
    
    extractor = CUADExtractor()
    
    # Create sample CUAD file for testing
    sample_data = {
        "data": [
            {
                "title": "sample_contract",
                "paragraphs": [
                    {
                        "context": "This non-compete agreement prohibits competition for 2 years. Governed by California.",
                        "qas": [
                            {
                                "id": "q_001",
                                "question": "Is there a non-compete clause?"
                            },
                            {
                                "id": "q_002",
                                "question": "What is the governing law?"
                            }
                        ]
                    }
                ]
            }
        ]
    }
    
    # Save sample file
    with open("sample_cuad.json", "w") as f:
        json.dump(sample_data, f)
    
    # Extract
    results = extractor.extract_from_file("sample_cuad.json")
    
    print("\nResults:")
    for doc_title, doc_results in results.items():
        print(f"\nDocument: {doc_title}")
        for qas_id, extraction in doc_results.items():
            print(f"  {qas_id}: {extraction.get('text', 'NOT FOUND')[:50]}")


def example_4_batch_processing():
    """Example 4: Process multiple contracts"""
    print("\n" + "="*80)
    print("EXAMPLE 4: Batch Processing")
    print("="*80)
    
    extractor = CUADExtractor()
    
    contracts = [
        {
            "id": "contract_001",
            "text": "Non-compete for 2 years. Governed by California law."
        },
        {
            "id": "contract_002",
            "text": "This is a software license agreement with no restrictions."
        },
        {
            "id": "contract_003",
            "text": "NDA effective January 1, 2024. Governed by NY law."
        }
    ]
    
    clauses = ["Non-Compete", "Governing Law"]
    
    all_results = {}
    for contract in contracts:
        print(f"\nProcessing {contract['id']}...")
        results = extractor.extract_multiple(contract['text'], clauses)
        all_results[contract['id']] = results
        
        # Count found clauses
        found = sum(1 for r in results.values() if r.get('is_present'))
        print(f"  Found: {found}/{len(clauses)} clauses")
    
    return all_results


def example_5_confidence_filtering():
    """Example 5: Filter by confidence threshold"""
    print("\n" + "="*80)
    print("EXAMPLE 5: Confidence Filtering")
    print("="*80)
    
    extractor = CUADExtractor()
    
    contract = """
    This agreement might have a non-compete clause.
    The governing jurisdiction may be California or New York.
    """
    
    result = extractor.extract_single(
        contract,
        "Is there a non-compete clause?"
    )
    
    confidence = result.get('confidence', 0)
    print(f"\nExtraction confidence: {confidence:.3f}")
    
    if confidence > 0.8:
        print("✓ HIGH confidence - accept extraction")
    elif confidence > 0.5:
        print("⚠ MEDIUM confidence - review manually")
    else:
        print("✗ LOW confidence - reject extraction")
    
    print(f"\nRaw result: {result}")


# ============================================================================
# MAIN - RUN EXAMPLES
# ============================================================================

if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# CUAD DUAL-HEAD MODEL - INFERENCE EXAMPLES")
    print("#"*80)
    
    # Run examples
    example_1_single_extraction()
    example_2_multiple_clauses()
    example_3_from_file()
    example_4_batch_processing()
    example_5_confidence_filtering()
    
    print("\n" + "#"*80)
    print("# EXAMPLES COMPLETE")
    print("#"*80)
    print("\nFor production use, import CUADExtractor:")
    print("  from cuad_inference import CUADExtractor")
    print("  extractor = CUADExtractor('path/to/model')")
    print("  result = extractor.extract_single(contract, question)")
    print()
