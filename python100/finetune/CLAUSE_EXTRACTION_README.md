"""
CLAUSE EXTRACTION MODULE - README

Quick-start guide for the production-ready clause extraction module.
"""

# ============================================================================
# OVERVIEW
# ============================================================================

"""
The Clause Extraction Module provides intelligent extraction of legal clauses
from contract documents using the Rakib/roberta-base-on-cuad model.

KEY FEATURES:
  ✓ Extracts text spans for 41 different CUAD clause types
  ✓ Provides confidence scores for each extraction
  ✓ Automatic text cleaning and normalization
  ✓ Confidence-based filtering (default threshold: 0.3)
  ✓ Efficient reusable model initialization
  ✓ CPU-friendly with optional GPU support
  ✓ Production-ready error handling
  ✓ Comprehensive logging

SUPPORTED MODELS:
  • Rakib/roberta-base-on-cuad (default, recommended)

SUPPORTED CLAUSE TYPES (41 total):
  • Affiliate License-Licensee
  • Affiliate License-Licensor
  • Agreement Date
  • Anti-Assignment
  • Audit Rights
  • Cap On Liability
  • Change Of Control
  • Competitive Restriction Exception
  • Covenant Not To Sue
  • Document Name
  • Effective Date
  • Exclusivity
  • Expiration Date
  • Governing Law
  • Insurance
  • Ip Ownership Assignment
  • Irrevocable Or Perpetual License
  • Joint Ip Ownership
  • License Grant
  • Liquidated Damages
  • Minimum Commitment
  • Most Favored Nation
  • No-Solicit Of Customers
  • No-Solicit Of Employees
  • Non-Compete
  • Non-Disparagement
  • Non-Transferable License
  • Notice Period To Terminate Renewal
  • Parties
  • Post-Termination Services
  • Price Restrictions
  • Renewal Term
  • Royalty
  • Sanctions
  • Source Code Escrow
  • Termination For Convenience
  • Third Party Beneficiary
  • Uncapped Liability
  • Unlimited/All-You-Can-Eat-License
  • Volume Restriction
  • Warranty Duration
"""

# ============================================================================
# QUICK START
# ============================================================================

"""
INSTALLATION:

1. Ensure required packages are installed:
   pip install torch transformers datasets numpy

2. Import the module:
   from clause_extraction import extract_clauses

BASIC USAGE:

from clause_extraction import extract_clauses

# Load your contract
contract_text = "Your contract text here..."

# List clauses you want to extract (detected by your detection module)
detected_clauses = [
    "Non-Compete",
    "Confidentiality",
    "License Grant"
]

# Extract clauses
results = extract_clauses(
    contract_text=contract_text,
    detected_clauses=detected_clauses
)

# Process results
for clause_name, data in results.items():
    if data['Status'] == 'PRESENT':
        print(f"{clause_name}: {data['Extracted Text']}")
        print(f"  Confidence: {data['Confidence']:.2%}")

EXPECTED OUTPUT:

{
  "Non-Compete": {
    "Clause Name": "Non-Compete",
    "Status": "PRESENT",
    "Extracted Text": "...extracted text from contract...",
    "Confidence": 0.8456
  },
  "License Grant": {
    "Clause Name": "License Grant",
    "Status": "PRESENT",
    "Extracted Text": "...extracted text...",
    "Confidence": 0.9123
  },
  "Confidentiality": {
    "Clause Name": "Confidentiality",
    "Status": "NOT PRESENT",
    "Extracted Text": "",
    "Confidence": 0.1234
  }
}
"""

# ============================================================================
# FILE STRUCTURE
# ============================================================================

"""
clause_extraction.py
  ├─ CUAD_CLAUSE_QUESTIONS (mapping of 41 clause types to questions)
  ├─ ClauseExtractionResult (data class for individual results)
  ├─ Text cleaning functions (clean_extracted_text, is_empty_answer)
  ├─ ClauseExtractor (main extraction class)
  └─ extract_clauses (convenience function for single-use)

Supporting Files:
  • test_clause_extraction.py: Comprehensive test/demo examples
  • integration_example.py: Integration with detection module
  • CLAUSE_EXTRACTION_GUIDE.md: Detailed documentation
  • This file: Quick reference
"""

# ============================================================================
# API QUICK REFERENCE
# ============================================================================

"""
MAIN FUNCTIONS:

1. extract_clauses() - Simple, one-off extraction
   ─────────────────────────────────────────────
   from clause_extraction import extract_clauses
   
   results = extract_clauses(
       contract_text="...",
       detected_clauses=["Non-Compete", "License Grant"],
       confidence_threshold=0.3  # optional, default=0.3
   )
   # Returns: Dict[str, Dict]

2. ClauseExtractor - Reusable class for multiple extractions
   ─────────────────────────────────────────────────────────
   from clause_extraction import ClauseExtractor
   
   extractor = ClauseExtractor()
   results = extractor.extract_clauses(
       contract_text="...",
       detected_clauses=["Non-Compete"],
       confidence_threshold=0.3,
       return_dict=True  # or False for ClauseExtractionResult objects
   )

3. ClauseExtractor.get_supported_clauses() - List all types
   ─────────────────────────────────────────────────────────
   clauses = extractor.get_supported_clauses()
   # Returns: List[str] with all 41 clause names

DATA STRUCTURES:

ClauseExtractionResult (when return_dict=False):
  • clause_name: str
  • status: str ("PRESENT" or "NOT PRESENT")
  • extracted_text: str
  • confidence: float (0.0-1.0)
  • to_dict(): Convert to dict format
  • __str__(): Pretty-print

Dictionary Format (when return_dict=True):
  {
    "clause_name": {
      "Clause Name": str,
      "Status": str,
      "Extracted Text": str,
      "Confidence": float
    }
  }
"""

# ============================================================================
# COMMON PATTERNS
# ============================================================================

"""
PATTERN 1: Process Multiple Contracts Efficiently
──────────────────────────────────────────────────

from clause_extraction import ClauseExtractor

# Create extractor once
extractor = ClauseExtractor()

# Process many contracts
contracts = load_all_contracts()
for contract in contracts:
    results = extractor.extract_clauses(contract, detected_clauses)
    save_results(results)


PATTERN 2: Filter High-Confidence Results
──────────────────────────────────────────

from clause_extraction import ClauseExtractor

extractor = ClauseExtractor()

# Get results as objects for filtering
results = extractor.extract_clauses(
    contract_text,
    detected_clauses,
    return_dict=False
)

# Keep only high-confidence extractions
high_confidence = [
    r for r in results 
    if r.status == "PRESENT" and r.confidence > 0.8
]

for result in high_confidence:
    print(f"✓ {result.clause_name}: {result.extracted_text}")


PATTERN 3: Integrate with Detection Module
───────────────────────────────────────────

from detection_module import detect_clauses  # Your detection module
from clause_extraction import extract_clauses

contract = load_contract()

# Step 1: Detect which clauses are present
detected = detect_clauses(contract)

# Step 2: Extract text for detected clauses
extracted = extract_clauses(contract, detected)

# Step 3: Process results
for clause, data in extracted.items():
    if data['Status'] == 'PRESENT':
        store_clause_extraction(clause, data)


PATTERN 4: Adjust Sensitivity
──────────────────────────────

from clause_extraction import extract_clauses

# Conservative: only high-confidence results
results_strict = extract_clauses(
    contract,
    clauses,
    confidence_threshold=0.7  # High threshold
)

# Aggressive: capture more potential matches
results_loose = extract_clauses(
    contract,
    clauses,
    confidence_threshold=0.1  # Low threshold
)

# Default: balanced approach
results_balanced = extract_clauses(
    contract,
    clauses,
    confidence_threshold=0.3  # Default
)
"""

# ============================================================================
# CONFIGURATION & TUNING
# ============================================================================

"""
CONFIDENCE THRESHOLD TUNING:

The confidence_threshold parameter controls how strict the extraction is:

  • 0.1-0.2: Aggressive (high recall, lower precision)
    - Extracts more potential matches
    - More false positives possible
    - Use when you want comprehensive extraction

  • 0.3-0.4: Balanced (recommended)
    - Good mix of recall and precision
    - Filters out obvious negatives
    - Default value

  • 0.5-0.7: Conservative (high precision, lower recall)
    - Only accepts highly-confident predictions
    - Misses some valid clauses
    - Use when you want clean, verified results

Recommendation: Start with default (0.3), then adjust based on your needs.

MODEL & DEVICE:

Use default settings for CPU:
  extractor = ClauseExtractor()

Force CPU:
  extractor = ClauseExtractor(device='cpu')

Use GPU:
  extractor = ClauseExtractor(device='cuda')

Auto-detect (recommended):
  extractor = ClauseExtractor(device=None)  # Auto-detects
"""

# ============================================================================
# ERROR HANDLING
# ============================================================================

"""
Try-catch pattern:

from clause_extraction import ClauseExtractor
import logging

logger = logging.getLogger(__name__)

try:
    extractor = ClauseExtractor()
    results = extractor.extract_clauses(contract, clauses)
except Exception as e:
    logger.error(f"Extraction failed: {e}")
    # Fallback: mark all as NOT PRESENT
    results = {
        clause: {
            "Clause Name": clause,
            "Status": "NOT PRESENT",
            "Extracted Text": "",
            "Confidence": 0.0
        }
        for clause in clauses
    }

Common issues:
  • Model not found: Check internet connection
  • CUDA out of memory: Use device='cpu' or smaller batch
  • Empty results: Lower confidence_threshold
  • Slow processing: Reuse extractor instance
"""

# ============================================================================
# PERFORMANCE
# ============================================================================

"""
SPEED EXPECTATIONS:

Per clause extraction:
  • CPU: 0.5-2 seconds
  • GPU: 0.1-0.3 seconds

Batch of 41 clauses:
  • CPU: 20-80 seconds
  • GPU: 2-10 seconds

Memory usage:
  • Model: ~500 MB
  • Per extraction: ~200 MB (temporary)

OPTIMIZATION TIPS:

1. Reuse ClauseExtractor:
   Good:  extractor = ClauseExtractor(); for x: extractor.extract_clauses()
   Bad:   for x: ClauseExtractor().extract_clauses()

2. Extract only detected clauses:
   Good:  extract_clauses(contract, [detected_clauses])
   Bad:   extract_clauses(contract, all_41_clauses)

3. Batch processing on GPU:
   Good:  Process multiple contracts sequentially with GPU
   Bad:   Try to process in parallel (CUDA memory issues)

4. Use higher confidence threshold:
   Good:  confidence_threshold=0.5 (filters more, faster)
   Bad:   confidence_threshold=0.1 (processes everything)
"""

# ============================================================================
# TROUBLESHOOTING
# ============================================================================

"""
ISSUE: All clauses return "NOT PRESENT"
SOLUTION: Lower confidence_threshold
  results = extract_clauses(contract, clauses, confidence_threshold=0.2)

ISSUE: Taking too long to process
SOLUTION: 
  a) Use GPU: extractor = ClauseExtractor(device='cuda')
  b) Higher threshold: confidence_threshold=0.5
  c) Split contract into sections

ISSUE: Model not found error
SOLUTION:
  from transformers import AutoTokenizer, AutoModelForQuestionAnswering
  # This will download and cache the model
  AutoTokenizer.from_pretrained("Rakib/roberta-base-on-cuad")
  AutoModelForQuestionAnswering.from_pretrained("Rakib/roberta-base-on-cuad")

ISSUE: CUDA out of memory
SOLUTION: Use CPU instead
  extractor = ClauseExtractor(device='cpu')

ISSUE: Inconsistent results between runs
NOTE: This is expected - QA models can vary slightly. Use higher
confidence_threshold to filter more aggressively.
"""

# ============================================================================
# EXAMPLES
# ============================================================================

"""
See example files for detailed usage:
  • test_clause_extraction.py: 4 detailed examples
  • integration_example.py: Integration with detection module

Run examples:
  python test_clause_extraction.py
  python integration_example.py
"""

# ============================================================================
# SUPPORT & DOCUMENTATION
# ============================================================================

"""
For detailed information, see:
  • CLAUSE_EXTRACTION_GUIDE.md: Complete guide (8 sections)
  • test_clause_extraction.py: 4 working examples
  • integration_example.py: Real-world integration example
  • This file: Quick reference

Key sections in guide:
  1. Overview
  2. Architecture & Design
  3. Usage Guide
  4. API Reference
  5. Integration with Detection Module
  6. Performance Considerations
  7. Error Handling
  8. FAQ & Troubleshooting
"""

# ============================================================================
# VERSION INFO
# ============================================================================

"""
Module: Clause Extraction v1.0
Model: Rakib/roberta-base-on-cuad
Framework: Hugging Face Transformers
License: MIT
Date: 2024

Requirements:
  • Python 3.8+
  • torch >= 2.0.0
  • transformers >= 4.30.0
  • numpy >= 1.23.0
"""
