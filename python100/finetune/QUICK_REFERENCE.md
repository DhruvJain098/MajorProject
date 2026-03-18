"""
CLAUSE EXTRACTION MODULE - QUICK REFERENCE CARD

One-page summary for developers working with the module.
"""

# ==============================================================================
# IMPORT & INITIALIZE
# ==============================================================================

"""
SIMPLE (One-off extraction):
  from clause_extraction import extract_clauses
  
  results = extract_clauses(contract_text, ["Non-Compete"])

ADVANCED (Batch processing):
  from clause_extraction import ClauseExtractor
  
  extractor = ClauseExtractor()
  results = extractor.extract_clauses(contract_text, clauses)
"""

# ==============================================================================
# BASIC FUNCTION SIGNATURE
# ==============================================================================

"""
extract_clauses(
    contract_text: str,           # Raw contract text
    detected_clauses: List[str],  # Clauses to extract for
    confidence_threshold: float = 0.3,  # Minimum confidence (0.0-1.0)
    model_name: str = "Rakib/roberta-base-on-cuad"
) → Dict[str, Dict]

Returns:
  {
    "Clause Name": {
      "Clause Name": str,
      "Status": "PRESENT" or "NOT PRESENT",
      "Extracted Text": str,
      "Confidence": float
    }
  }
"""

# ==============================================================================
# CLASSTRACTOR METHODS
# ==============================================================================

"""
ClauseExtractor.__init__(model_name=..., device=None)
  Initialize extractor (load model once)

ClauseExtractor.extract_clauses(contract_text, detected_clauses, 
                                 confidence_threshold=0.3, return_dict=True)
  Extract multiple clauses
  return_dict=True  → Dict
  return_dict=False → List[ClauseExtractionResult]

ClauseExtractor.extract_clause(clause_name, question, context, 
                               confidence_threshold=0.3)
  Extract single clause → ClauseExtractionResult

ClauseExtractor.get_supported_clauses() → List[str]
  List all 41 supported CUAD clause types
"""

# ==============================================================================
# DATA STRUCTURE: ClauseExtractionResult
# ==============================================================================

"""
@dataclass
class ClauseExtractionResult:
    clause_name: str          # e.g., "Non-Compete"
    status: str              # "PRESENT" or "NOT PRESENT"
    extracted_text: str      # Clean text (empty if NOT PRESENT)
    confidence: float        # 0.0-1.0
    
    Methods:
      .to_dict()   → Convert to dictionary
      .__str__()   → Pretty-print result
"""

# ==============================================================================
# COMMON CODE SNIPPETS
# ==============================================================================

"""
EXAMPLE 1: Extract specific clauses from contract
──────────────────────────────────────────────────

from clause_extraction import extract_clauses

contract = "Service Agreement between..."
clauses_to_find = ["Non-Compete", "Confidentiality"]

results = extract_clauses(contract, clauses_to_find)

for name, data in results.items():
    if data['Status'] == 'PRESENT':
        print(f"{name}: {data['Confidence']:.2%}")


EXAMPLE 2: Batch process multiple contracts
─────────────────────────────────────────────

from clause_extraction import ClauseExtractor

extractor = ClauseExtractor()  # Create once

for contract in contracts:
    results = extractor.extract_clauses(
        contract, 
        ["Non-Compete", "License Grant"]
    )
    process(results)


EXAMPLE 3: High-confidence extraction only
──────────────────────────────────────────

# Get objects, not dict
results = extractor.extract_clauses(
    contract, clauses, return_dict=False
)

# Filter high confidence
high_conf = [r for r in results if r.confidence > 0.8]

for result in high_conf:
    print(f"✓ {result.clause_name}: {result.extracted_text}")


EXAMPLE 4: Custom confidence threshold
──────────────────────────────────────

# Aggressive: More extractions
loose = extract_clauses(contract, clauses, confidence_threshold=0.1)

# Conservative: Fewer extractions
strict = extract_clauses(contract, clauses, confidence_threshold=0.7)


EXAMPLE 5: Error handling
─────────────────────────

try:
    extractor = ClauseExtractor()
    results = extractor.extract_clauses(contract, clauses)
except Exception as e:
    logger.error(f"Extraction failed: {e}")
    # Fallback: mark all as NOT PRESENT
"""

# ==============================================================================
# RESULT INTERPRETATION
# ==============================================================================

"""
What the results mean:

Status = "PRESENT":
  ✓ Clause found with confidence >= threshold
  ✓ extracted_text contains the relevant passage
  ✓ confidence: 0.7+ = very confident, 0.3-0.7 = likely, < 0.3 = questionable

Status = "NOT PRESENT":
  ✗ Confidence too low OR answer was empty
  ✗ extracted_text will be empty string
  ✗ confidence: Score that was rejected (may still be informative)

Confidence score interpretation:
  0.9-1.0:  Very high confidence (trust result)
  0.7-0.9:  High confidence (likely correct)
  0.5-0.7:  Medium confidence (consider with other signals)
  0.3-0.5:  Low confidence (verify manually)
  < 0.3:    Below threshold (not extracted by default)
"""

# ==============================================================================
# CONFIGURATION QUICK TIPS
# ==============================================================================

"""
CONFIDENCE THRESHOLD adjustments:

Default (0.3): Good balance
  extract_clauses(contract, clauses)

Aggressive (0.1-0.2): Extract more, accept false positives
  extract_clauses(contract, clauses, confidence_threshold=0.2)

Conservative (0.5-0.7): Fewer extractions, high precision
  extract_clauses(contract, clauses, confidence_threshold=0.6)

DEVICE selection:

Auto (recommended):
  extractor = ClauseExtractor()  # Auto-detects

Force CPU:
  extractor = ClauseExtractor(device='cpu')

Force GPU:
  extractor = ClauseExtractor(device='cuda')

RETURN format:

Dictionary (default):
  results = extractor.extract_clauses(..., return_dict=True)
  # Access via: results["Non-Compete"]["Status"]

Objects:
  results = extractor.extract_clauses(..., return_dict=False)
  # Access via: results[0].clause_name
"""

# ==============================================================================
# PERFORMANCE ESTIMATES
# ==============================================================================

"""
Single clause: 0.5-2 seconds (CPU) / 0.1-0.3 sec (GPU)
Batch 41:     20-80 seconds (CPU) / 2-10 sec (GPU)
Memory:       ~700 MB

OPTIMIZATION:

1. Reuse extractor: 10-100x speedup for batch
   extractor = ClauseExtractor()
   for contract in contracts:  # Fast!
       extractor.extract_clauses(contract, clauses)

2. Extract only detected: 5-8x speedup
   extract_clauses(contract, [detected_5_clauses])
   # vs
   extract_clauses(contract, all_41_clauses)

3. Use GPU: 10-15x speedup
   extractor = ClauseExtractor(device='cuda')

4. Higher threshold: Faster filtering
   confidence_threshold=0.7  # Processes less
"""

# ==============================================================================
# 41 SUPPORTED CLAUSE TYPES
# ==============================================================================

"""
All CUAD clause types:

Affiliate License-Licensee    | License Grant
Affiliate License-Licensor    | Liquidated Damages
Agreement Date                | Minimum Commitment
Anti-Assignment               | Most Favored Nation
Audit Rights                  | No-Solicit Of Customers
Cap On Liability              | No-Solicit Of Employees
Change Of Control             | Non-Compete
Competitive Restriction Except| Non-Disparagement
Covenant Not To Sue           | Non-Transferable License
Document Name                 | Notice Period To Terminate Renewal
Effective Date                | Parties
Exclusivity                   | Post-Termination Services
Expiration Date               | Price Restrictions
Governing Law                 | Renewal Term
Insurance                     | Royalty
Ip Ownership Assignment       | Sanctions
Irrevocable Or Perpetual Lic. | Source Code Escrow
Joint Ip Ownership            | Termination For Convenience
                              | Third Party Beneficiary
                              | Uncapped Liability
                              | Unlimited/All-You-Can-Eat-License
                              | Volume Restriction
                              | Warranty Duration

Get list programmatically:
  extractor = ClauseExtractor()
  all_clauses = extractor.get_supported_clauses()
"""

# ==============================================================================
# TROUBLESHOOTING QUICK GUIDE
# ==============================================================================

"""
Problem: Model not found
Solution: pip install transformers
         Check internet connection

Problem: CUDA out of memory
Solution: ClauseExtractor(device='cpu')

Problem: All results "NOT PRESENT"
Solution: Lower confidence_threshold to 0.2

Problem: Taking too long
Solution: Use GPU, reuse extractor, higher threshold

Problem: Inconsistent results
Solution: Use higher confidence_threshold for consistency

Problem: Model download fails
Solution: Manual download from HuggingFace, set HF_HOME env var
"""

# ==============================================================================
# FILES GUIDE
# ==============================================================================

"""
clause_extraction.py
  ↳ Main module - import this

test_clause_extraction.py
  ↳ Examples and tests
  ↳ Run: python test_clause_extraction.py

integration_example.py
  ↳ Integration with detection module
  ↳ Run: python integration_example.py

CLAUSE_EXTRACTION_README.md
  ↳ Quick reference (THIS FILE - slightly different)

CLAUSE_EXTRACTION_GUIDE.md
  ↳ Comprehensive guide (8 sections)

CLAUSE_EXTRACTION_IMPLEMENTATION_SUMMARY.md
  ↳ Complete implementation details
"""

# ==============================================================================
# KEY POINTS TO REMEMBER
# ==============================================================================

"""
✓ Always reuse ClauseExtractor for multiple contracts
✓ Lower confidence_threshold → more extractions
✓ Top_k=1 means single best answer per clause
✓ Uses Rakib/roberta-base-on-cuad only
✓ No training/fine-tuning needed
✓ Works on CPU, faster on GPU
✓ 41 CUAD clause types supported
✓ Returns PRESENT/NOT PRESENT status
✓ Includes confidence scores
✓ Cleans extracted text automatically
"""

# ==============================================================================
# ONE-LINER CHEATSHEET
# ==============================================================================

"""
Import:        from clause_extraction import extract_clauses
Extract:       results = extract_clauses(contract, ["Non-Compete"])
Check:         if results["Non-Compete"]["Status"] == "PRESENT"
Get text:      text = results["Non-Compete"]["Extracted Text"]
Get confidence: conf = results["Non-Compete"]["Confidence"]

Batch:         extractor = ClauseExtractor()
               for contract: extractor.extract_clauses(contract, clauses)

List all:      extractor.get_supported_clauses()
Adjust:        extract_clauses(contract, clauses, confidence_threshold=0.5)
High conf:     [r for r in results if r.confidence > 0.8]
"""

# ==============================================================================
# END OF QUICK REFERENCE
# ==============================================================================
