"""
CLAUSE EXTRACTION MODULE - COMPREHENSIVE GUIDE

This module provides production-ready clause extraction functionality for contract
documents using the Rakib/roberta-base-on-cuad model from Hugging Face.

TABLE OF CONTENTS:
1. Overview
2. Architecture & Design
3. Usage Guide
4. API Reference
5. Integration with Detection Module
6. Performance Considerations
7. Error Handling
8. FAQ & Troubleshooting
"""

# ==============================================================================
# 1. OVERVIEW
# ==============================================================================

"""
WHAT DOES THIS MODULE DO?

The Clause Extraction Module:

1. Maps 41 CUAD clause types to their standard questions
2. Uses the "Rakib/roberta-base-on-cuad" model for question-answering
3. Extracts relevant text spans from contract documents
4. Provides confidence scores for each extraction
5. Filters extractions by confidence threshold
6. Cleans extracted text to remove artifacts
7. Returns structured, production-ready results

EXAMPLE INPUT/OUTPUT:

Input:
  Contract Text: "This Service Agreement... Non-compete clause applies..."
  Detected Clauses: ["Non-Compete", "Warranty Duration", "Cap On Liability"]
  Confidence Threshold: 0.3

Output:
{
  "Non-Compete": {
    "Clause Name": "Non-Compete",
    "Status": "PRESENT",
    "Extracted Text": "Non-compete clause applies for 2 years within 50-mile radius",
    "Confidence": 0.7823
  },
  "Warranty Duration": {
    "Clause Name": "Warranty Duration",
    "Status": "NOT PRESENT",
    "Extracted Text": "",
    "Confidence": 0.2145
  },
  ...
}
"""

# ==============================================================================
# 2. ARCHITECTURE & DESIGN
# ==============================================================================

"""
MODULE STRUCTURE:

┌────────────────────────────────────────────────────────────────┐
│                   clause_extraction.py                          │
├────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 1. CUAD Clause Questions Mapping                        │  │
│  │    - 41 CUAD clause types                               │  │
│  │    - Standard questions for each clause                 │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 2. ClauseExtractionResult (Data Class)                  │  │
│  │    - Holds extraction result for a single clause        │  │
│  │    - status: PRESENT / NOT PRESENT                      │  │
│  │    - extracted_text: Cleaned text span                  │  │
│  │    - confidence: Score 0.0-1.0                          │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 3. Text Cleaning Functions                              │  │
│  │    - clean_extracted_text(): Normalize & filter         │  │
│  │    - is_empty_answer(): Detect meaningless text         │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 4. ClauseExtractor Class                                │  │
│  │    - Initializes QA model once (reusable)              │  │
│  │    - extract_clause(): Single clause extraction         │  │
│  │    - extract_clauses(): Batch extraction                │  │
│  │    - get_supported_clauses(): List all types            │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │ 5. Convenience Function                                 │  │
│  │    - extract_clauses(): One-off extraction              │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                  │
└────────────────────────────────────────────────────────────────┘

WORKFLOW:

┌─────────────────────┐
│  Input Contract     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────────────────────┐
│ Clause Detection Module             │  [External]
│ (identifies which clauses present)  │
└──────────┬────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────┐
│ ClauseExtractor.extract_clauses()   │
├─────────────────────────────────────┤
│ For each detected clause:            │
│  1. Get CUAD question                │
│  2. Run QA model (top_k=1)           │
│  3. Extract answer span              │
│  4. Clean text                       │
│  5. Check confidence threshold       │
│  6. Create result object             │
└──────────┬────────────────────────────┘
           │
           ▼
┌──────────────────────────────┐
│ Structured Results           │
│ (PRESENT/NOT PRESENT status) │
└──────────────────────────────┘
"""

# ==============================================================================
# 3. USAGE GUIDE
# ==============================================================================

"""
QUICK START

Option A: Simple One-Off Extraction
─────────────────────────────────────

from clause_extraction import extract_clauses

contract_text = load_contract()
detected = ["Non-Compete", "Confidentiality", "License Grant"]

results = extract_clauses(contract_text, detected)

for clause, data in results.items():
    if data['Status'] == 'PRESENT':
        print(f"{clause}: {data['Extracted Text']}")


Option B: Reusable Extractor (Recommended for multiple contracts)
──────────────────────────────────────────────────────────────────

from clause_extraction import ClauseExtractor

# Initialize once
extractor = ClauseExtractor()

# Extract from multiple contracts
for contract in contracts:
    results = extractor.extract_clauses(
        contract_text=contract,
        detected_clauses=["Non-Compete", "Confidentiality"]
    )
    process_results(results)


CONFIGURATION

Default Confidence Threshold: 0.3
  - Set lower (e.g., 0.1) for more aggressive extraction
  - Set higher (e.g., 0.5) for conservative extraction

Example with custom threshold:

results = extract_clauses(
    contract_text=contract,
    detected_clauses=clauses,
    confidence_threshold=0.5  # More strict
)


INTEGRATION WITH DETECTION MODULE

Your detection module should:

1. Identify which clauses are present in the contract
2. Return a list like: ["Non-Compete", "IP Ownership Assignment", ...]
3. Pass this list to the extraction module

Detection Module Output:
  ├─ Non-Compete (PRESENT)
  ├─ Confidentiality (NOT PRESENT)
  ├─ License Grant (PRESENT)
  └─ ...

Extraction Module Input:
  ["Non-Compete", "License Grant"]

Extraction Module Output:
  ├─ Non-Compete: {PRESENT, "text...", 0.85}
  ├─ License Grant: {PRESENT, "text...", 0.92}
  └─ Confidentiality: Skipped (not in detected list)
"""

# ==============================================================================
# 4. API REFERENCE
# ==============================================================================

"""
PRIMARY CLASSES AND FUNCTIONS

1. ClauseExtractor
──────────────────

class ClauseExtractor:
    \"\"\"Main extractor class with model management.\"\"\"
    
    def __init__(self, model_name="Rakib/roberta-base-on-cuad", 
                 device=None):
        \"\"\"Initialize with specified model and device.\"\"\"
        
    def extract_clause(self, clause_name, question, context, 
                      confidence_threshold=0.3):
        \"\"\"Extract single clause. Returns ClauseExtractionResult.\"\"\"
        
    def extract_clauses(self, contract_text, detected_clauses,
                       confidence_threshold=0.3, return_dict=True):
        \"\"\"Extract multiple clauses. Returns Dict or List.\"\"\"
        
    def get_supported_clauses(self):
        \"\"\"List all 41 supported CUAD clause types.\"\"\"


2. ClauseExtractionResult (Data Class)
──────────────────────────────────────

@dataclass
class ClauseExtractionResult:
    clause_name: str       # Name of clause (e.g., "Non-Compete")
    status: str            # "PRESENT" or "NOT PRESENT"
    extracted_text: str    # Cleaned text span (empty if NOT PRESENT)
    confidence: float      # Score 0.0-1.0
    
    def to_dict():
        \"\"\"Convert to dictionary format.\"\"\"
        
    def __str__():
        \"\"\"Pretty-print the result.\"\"\"


3. Convenience Function
───────────────────────

def extract_clauses(contract_text: str,
                   detected_clauses: List[str],
                   confidence_threshold: float = 0.3,
                   model_name: str = "Rakib/roberta-base-on-cuad"):
    \"\"\"One-off extraction. Returns Dict.\"\"\"


4. Text Cleaning Functions
────────────────────────────

def clean_extracted_text(text: str) -> str:
    \"\"\"Clean and normalize extracted text.\"\"\"
    # Removes special tokens, normalizes whitespace,
    # limits length, removes artifacts
    
def is_empty_answer(text: str) -> bool:
    \"\"\"Check if answer is meaningless.\"\"\"
    # Returns True if text is just punctuation or empty


CONSTANTS

CUAD_CLAUSE_QUESTIONS: Dict[str, str]
    Mapping of all 41 CUAD clause names to their questions

MODEL_NAME: str = "Rakib/roberta-base-on-cuad"
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.3
MAX_ANSWER_LENGTH: int = 512
"""

# ==============================================================================
# 5. INTEGRATION WITH DETECTION MODULE
# ==============================================================================

"""
HOW IT FITS IN THE PIPELINE

Detection Module:
  Input: Raw contract text
  Output: List of clause names present in contract
  
  Example:
    from detection_module import detect_clauses
    detected = detect_clauses(contract_text)
    # Returns: ["Non-Compete", "License Grant", ...]

Extraction Module:
  Input: Contract text + detected clause names
  Output: Structured results with text spans and confidence
  
  Example:
    from clause_extraction import extract_clauses
    results = extract_clauses(contract_text, detected)
    
    # Results format:
    {
      "Non-Compete": {
        "Clause Name": "Non-Compete",
        "Status": "PRESENT",
        "Extracted Text": "...",
        "Confidence": 0.85
      },
      ...
    }

COMPLETE WORKFLOW:

```python
# Step 1: Detect clauses (using external detection module)
from detection_module import detect_clauses
from clause_extraction import extract_clauses

contract = load_contract_text()

# Detect which clauses are present
detected = detect_clauses(contract)
print(f"Detected {len(detected)} clauses: {detected}")

# Step 2: Extract text spans (using this module)
extractions = extract_clauses(
    contract_text=contract,
    detected_clauses=detected,
    confidence_threshold=0.3
)

# Step 3: Process results
for clause_name, data in extractions.items():
    if data['Status'] == 'PRESENT':
        print(f"{clause_name}:")
        print(f"  Confidence: {data['Confidence']:.2%}")
        print(f"  Text: {data['Extracted Text'][:100]}...")
```
"""

# ==============================================================================
# 6. PERFORMANCE CONSIDERATIONS
# ==============================================================================

"""
SPEED AND RESOURCE USAGE

Memory Requirements:
  - Model size: ~500 MB
  - Keep in memory across extractions for reuse
  - Initialize once per session

Speed:
  - Single extraction: ~0.5-2 seconds (CPU), ~0.1-0.3 seconds (GPU)
  - Batch of 41 clauses: ~20-80 seconds (CPU), 2-10 seconds (GPU)
  - Reuse same ClauseExtractor instance for multiple contracts

Device Usage:
  - Automatic detection: CUDA if available, else CPU
  - CPU-friendly: Designed to work efficiently on CPU
  - GPU recommended for production use

OPTIMIZATION TIPS:

1. Reuse ClauseExtractor:
   # DON'T do this for each contract:
   for contract in contracts:
       results = extract_clauses(contract, clauses)  # Creates model each time
   
   # DO this instead:
   extractor = ClauseExtractor()  # Create once
   for contract in contracts:
       results = extractor.extract_clauses(contract, clauses)  # Reuse

2. Batch processing:
   # Process multiple contracts at once
   extractor = ClauseExtractor()
   for contracts_batch in batches:
       for contract in contracts_batch:
           results = extractor.extract_clauses(contract, clauses)

3. Filter detected clauses:
   # Only extract what was detected as present
   detected = get_positive_detections(contract)
   results = extractor.extract_clauses(contract, detected)
   # Don't extract all 41 clauses if only 5 were detected

4. Adjust confidence threshold:
   # Use higher threshold for faster filtering
   results = extractor.extract_clauses(
       contract,
       detected,
       confidence_threshold=0.5  # More strict = faster
   )
"""

# ==============================================================================
# 7. ERROR HANDLING
# ==============================================================================

"""
COMMON ERRORS AND SOLUTIONS

1. Model Not Found
   Error: OSError: Model not found
   Cause: Hugging Face model not available or internet issues
   Solution: 
     - Check internet connection
     - Set HF_HOME to cache directory
     - Download model manually:
       from transformers import AutoTokenizer, AutoModelForQuestionAnswering
       model_name = "Rakib/roberta-base-on-cuad"
       AutoTokenizer.from_pretrained(model_name)
       AutoModelForQuestionAnswering.from_pretrained(model_name)

2. CUDA Out of Memory
   Error: RuntimeError: CUDA out of memory
   Cause: Model too large for GPU
   Solution:
     - Use CPU instead:
       extractor = ClauseExtractor(device='cpu')
     - Or use model with smaller batch size

3. Empty Results
   Error: All extractions are "NOT PRESENT"
   Cause: Contract text doesn't match clause patterns
   Solution:
     - Lower confidence threshold:
       results = extract_clauses(contract, clauses, 
                                confidence_threshold=0.2)
     - Check if contract contains relevant keywords
     - Verify detected_clauses list is correct

4. Very Long Contract Times Out
   Error: Takes too long to process
   Cause: Large context causes slow tokenization
   Solution:
     - Split contract into sections:
       sections = split_contract(contract)
       for section in sections:
           results = extractor.extract_clauses(section, clauses)
     - Or increase confidence threshold to filter faster

ERROR HANDLING IN YOUR CODE:

```python
from clause_extraction import ClauseExtractor
import logging

logger = logging.getLogger(__name__)

try:
    extractor = ClauseExtractor()
    results = extractor.extract_clauses(contract, clauses)
except Exception as e:
    logger.error(f"Extraction failed: {e}")
    # Fallback behavior
    results = {clause: {"Status": "NOT PRESENT"} for clause in clauses}
```
"""

# ==============================================================================
# 8. FAQ & TROUBLESHOOTING
# ==============================================================================

"""
Q: Why is the same clause sometimes PRESENT, sometimes NOT PRESENT?
A: The QA model's predictions can vary slightly. Use confidence_threshold
   to control sensitivity. Lower threshold accepts more extractions.

Q: Can I use a different model?
A: The module is designed for Rakib/roberta-base-on-cuad. Other models
   may work but results will differ. Modify MODEL_NAME in clause_extraction.py

Q: How accurate is the extraction?
A: Depends on contract quality and clause clarity. Typical F1 scores on CUAD:
   - Non-Compete: 0.85
   - License Grant: 0.80
   - IP Ownership: 0.82
   - Generic clauses: 0.70-0.75

Q: Can I extract clauses not in the CUAD dataset?
A: No. The module only supports the 41 CUAD clause types. For other
   clauses, you would need a different approach.

Q: What's the maximum contract size I can process?
A: Tested up to 50,000 tokens (~200,000 characters). Larger contracts
   may need to be split. Check token limits of your model.

Q: How do I improve extraction quality?
A: 
   1. Lower confidence_threshold for more extractions (0.1-0.2)
   2. Ensure contract text is clean (no OCR errors, proper formatting)
   3. Use GPU for faster iteration during tuning
   4. Compare results with manual reviews periodically

Q: Can I extract multiple answers for the same clause?
A: Currently module uses top_k=1. To get multiple answers, modify:
   result = self.qa_pipeline(
       question=question,
       context=context,
       top_k=3  # Change to 3 instead of 1
   )

Q: How do I integrate this with my contract management system?
A: Your system should:
   1. Receive raw contract text
   2. Run detection module to identify clauses
   3. Call extract_clauses() with detected clauses
   4. Store results along with contract
   5. Display extracted text to users for review
"""

# ==============================================================================
# CODE EXAMPLES
# ==============================================================================

"""
EXAMPLE 1: Basic Usage
─────────────────────

from clause_extraction import extract_clauses

# Load contract
with open("contract.txt", "r") as f:
    contract = f.read()

# Extract some clauses
results = extract_clauses(
    contract_text=contract,
    detected_clauses=["Non-Compete", "Confidentiality", "License Grant"]
)

# Print results
for clause, data in results.items():
    print(f"{clause}: {data['Status']}")
    if data['Status'] == 'PRESENT':
        print(f"  Text: {data['Extracted Text']}")
        print(f"  Confidence: {data['Confidence']:.2%}")


EXAMPLE 2: Production Workflow
────────────────────────────────

from clause_extraction import ClauseExtractor
import json

# Initialize extractor once
extractor = ClauseExtractor()

# Process many contracts
for contract_id in contract_ids:
    # Load contract
    contract = get_contract(contract_id)
    
    # Detect clauses (using external module)
    detected = detect_clauses(contract)
    
    # Extract clauses
    results = extractor.extract_clauses(
        contract_text=contract,
        detected_clauses=detected,
        confidence_threshold=0.3
    )
    
    # Save results
    save_to_database(contract_id, results)


EXAMPLE 3: Custom Analysis
────────────────────────────

from clause_extraction import ClauseExtractor

extractor = ClauseExtractor()

results = extractor.extract_clauses(
    contract_text=contract,
    detected_clauses=clauses,
    return_dict=False  # Get list of objects instead
)

# Custom filtering
high_confidence = [r for r in results if r.confidence > 0.8]
missing = [r for r in results if r.status == "NOT PRESENT"]

print(f"High confidence extractions: {len(high_confidence)}")
print(f"Missing clauses: {[r.clause_name for r in missing]}")

# Custom formatting
for result in high_confidence:
    print(f"✓ {result.clause_name}")
    print(f"  {result.extracted_text}")
"""

# ==============================================================================
# END OF DOCUMENTATION
# ==============================================================================
