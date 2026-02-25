"""
Real-World Example: Contract Document Processing Pipeline

This example demonstrates how to use the fine-tuned CUAD model for
processing multiple contracts and extracting clauses in production.
"""

import json
from pathlib import Path
from typing import List, Dict
from clause_extraction import ClauseExtractor


# Example 1: Simple Single-Contract Extraction
# ============================================

def example_simple_extraction():
    """Extract clauses from a single contract."""
    
    print("=" * 80)
    print("EXAMPLE 1: Simple Single-Contract Extraction")
    print("=" * 80)
    
    # Initialize extractor (do this once, reuse for multiple contracts)
    extractor = ClauseExtractor(
        model_name="roberta-cuad-finetuned-cuadv1",
        device="cpu"  # Change to "cuda" if GPU available
    )
    
    # Sample contract text
    contract = """
    EMPLOYMENT AGREEMENT
    
    This Employment Agreement (the "Agreement"), dated January 1, 2024, 
    is entered into between TechCorp Inc. (the "Company") and Jane Smith 
    (the "Employee").
    
    RECITALS
    
    WHEREAS, the Company desires to employ the Employee, and
    WHEREAS, the Employee desires to be employed by the Company, on the 
    terms and conditions set forth herein.
    
    NON-COMPETE CLAUSE
    During the Term and for a period of two (2) years after the termination 
    of this Agreement for any reason, Employee agrees not to engage, directly 
    or indirectly, in any business that competes with the Company's business 
    within a 100-mile radius of the Company's principal office.
    
    GOVERNING LAW
    This Agreement shall be governed by and construed in accordance with 
    the laws of the State of California, without regard to its conflicts 
    of law principles.
    
    TERMINATION
    The Company may terminate this Agreement for Cause upon fifteen (15) 
    days written notice to Employee if Employee: (a) materially breaches 
    any provision of this Agreement; (b) engages in misconduct; or 
    (c) violates any Company policy.
    """
    
    # Clauses to extract
    clauses = [
        "Non-Compete",
        "Governing Law", 
        "Termination For Cause",
        "Effective Date",
        "Non-Disparagement"
    ]
    
    # Extract clauses
    print("\nExtracting clauses...")
    results = extractor.extract_clauses(
        contract_text=contract,
        detected_clauses=clauses,
        confidence_threshold=0.3,
        return_dict=True
    )
    
    # Display results
    print("\nExtraction Results:")
    print("-" * 80)
    
    for clause, data in results.items():
        status = data.get('Status', 'NOT PRESENT')
        text = data.get('Extracted Text', '')[:100]  # First 100 chars
        confidence = data.get('Confidence', 0)
        
        status_icon = "✓" if status == "PRESENT" else "✗"
        print(f"{status_icon} {clause:30} | Conf: {confidence:.3f}")
        if text:
            print(f"  └─ {text}...")
    
    print()


# Example 2: Batch Processing Multiple Contracts
# =============================================

def example_batch_processing():
    """Process multiple contracts in batch for efficiency."""
    
    print("=" * 80)
    print("EXAMPLE 2: Batch Processing Multiple Contracts")
    print("=" * 80)
    
    from production_deployment import OptimizedClauseExtractor
    
    # Initialize with batch size for better performance
    extractor = OptimizedClauseExtractor(
        model_name="roberta-cuad-finetuned-cuadv1",
        batch_size=4,  # Process 4 contracts at a time
        device="cpu"   # or "cuda"
    )
    
    # Sample contracts
    contracts = [
        {
            "id": "vendor_agreement_2024",
            "text": """
            VENDOR AGREEMENT
            This agreement is effective January 1, 2024. 
            Non-Compete: Vendor agrees not to compete for 1 year after termination.
            Governing Law: California.
            IP Ownership: All work product belongs to Client.
            """
        },
        {
            "id": "nda_partners",
            "text": """
            MUTUAL NDA
            Effective Date: 2024-01-15
            Governing Jurisdiction: New York law applies
            Change of Control: Agreement transfers with acquisition
            Confidentiality: 3 years post-termination
            """
        },
        {
            "id": "software_license",
            "text": """
            SOFTWARE LICENSE AGREEMENT
            License Grant: Non-exclusive for internal use only
            License Restrictions: No sublicensing or reverse engineering
            IP Ownership: All intellectual property retained by Licensor
            Payment Terms: Annual fee of $50,000 due within 30 days
            """
        }
    ]
    
    # Define clauses to extract
    clause_types = [
        "Non-Compete",
        "Effective Date",
        "Governing Law",
        "Ip Ownership",
        "License Grant",
        "Change Of Control"
    ]
    
    print(f"\nProcessing {len(contracts)} contracts...")
    print(f"Extracting {len(clause_types)} clause types...")
    
    # Bulk extraction
    results = extractor.extract_clauses_bulk(
        contracts=contracts,
        clause_types=clause_types,
        confidence_threshold=0.3
    )
    
    # Display results
    print("\nBatch Processing Results:")
    print("-" * 80)
    
    for contract_id, clauses in results.items():
        print(f"\n{contract_id}:")
        present = sum(1 for c in clauses.values() if c['status'] == 'PRESENT')
        print(f"  Clauses detected: {present}/{len(clause_types)}")
        
        for clause, data in clauses.items():
            if data['status'] == 'PRESENT':
                text = data.get('answer', '')[:50]
                confidence = data.get('confidence', 0)
                print(f"  ✓ {clause:25} | Conf: {confidence:.3f}")
    
    print()


# Example 3: Processing Contracts From JSON File
# ==============================================

def example_json_file_processing(json_file: str = "contracts.json"):
    """Load contracts from JSON and process them."""
    
    print("=" * 80)
    print("EXAMPLE 3: Processing Contracts from JSON File")
    print("=" * 80)
    
    # Example JSON structure
    sample_json = {
        "contracts": [
            {
                "id": "contract_001",
                "name": "Employment Agreement - John Doe",
                "text": "This employment agreement... [contract text]"
            },
            {
                "id": "contract_002", 
                "name": "NDA with Partner Company",
                "text": "This mutual NDA... [contract text]"
            }
        ]
    }
    
    print(f"\nWould load contracts from: {json_file}")
    print("\nExpected JSON structure:")
    print(json.dumps(sample_json, indent=2)[:200] + "...")
    
    # If file exists, process it
    if Path(json_file).exists():
        with open(json_file) as f:
            data = json.load(f)
        
        extractor = ClauseExtractor("roberta-cuad-finetuned-cuadv1")
        
        for contract in data.get("contracts", []):
            results = extractor.extract_clauses(
                contract["text"],
                ["Non-Compete", "Governing Law"]
            )
            print(f"{contract['name']}: {results}")
    else:
        print(f"\n(File '{json_file}' not found - skipping actual processing)")
    
    print()


# Example 4: Creating a Summary Report
# ===================================

def example_create_report():
    """Create a summary report of extracted clauses."""
    
    print("=" * 80)
    print("EXAMPLE 4: Creating Extraction Report")
    print("=" * 80)
    
    extractor = ClauseExtractor("roberta-cuad-finetuned-cuadv1")
    
    # Sample contract
    contract = """
    SERVICE AGREEMENT
    Effective Date: January 1, 2024
    This agreement is governed by New York law.
    Neither party may compete with the other for 2 years post-termination.
    """
    
    clauses = ["Effective Date", "Governing Law", "Non-Compete"]
    
    # Extract
    results = extractor.extract_clauses(contract, clauses, return_dict=True)
    
    # Create report
    report = {
        "title": "Contract Clause Extraction Report",
        "timestamp": "2024-01-15 10:30:00",
        "contract_id": "sample_001",
        "total_clauses_checked": len(clauses),
        "clauses_found": sum(1 for r in results.values() if r.get('Status') == 'PRESENT'),
        "extraction_details": {}
    }
    
    for clause, data in results.items():
        report["extraction_details"][clause] = {
            "status": data.get('Status'),
            "confidence": data.get('Confidence'),
            "text": data.get('Extracted Text', '')[:50]
        }
    
    # Display report
    print("\nGenerated Report:")
    print(json.dumps(report, indent=2))
    print()


# Example 5: Error Handling and Edge Cases
# ======================================

def example_error_handling():
    """Handle edge cases and errors gracefully."""
    
    print("=" * 80)
    print("EXAMPLE 5: Error Handling")
    print("=" * 80)
    
    extractor = ClauseExtractor("roberta-cuad-finetuned-cuadv1")
    
    # Test cases
    test_cases = [
        ("Empty contract", ""),
        ("Very short contract", "Agreement."),
        ("Normal contract", "This is a non-compete agreement. Governed by law."),
        ("Contract with special chars", "Agreement (™) with §special characters §")
    ]
    
    print("\nHandling edge cases:")
    for name, text in test_cases:
        try:
            results = extractor.extract_clauses(
                text,
                ["Non-Compete", "Governing Law"],
                return_dict=True
            )
            found = sum(1 for r in results.values() if r.get('Status') == 'PRESENT')
            print(f"✓ {name:30} | Found: {found} clauses")
        except Exception as e:
            print(f"✗ {name:30} | Error: {str(e)[:50]}")
    
    print()


# Run Examples
# ===========

if __name__ == "__main__":
    print("\n")
    print("#" * 80)
    print("# CUAD CLAUSE EXTRACTION - PRACTICAL EXAMPLES")
    print("#" * 80)
    print()
    
    # Run all examples
    example_simple_extraction()
    example_batch_processing()
    example_json_file_processing()
    example_create_report()
    example_error_handling()
    
    print("=" * 80)
    print("EXAMPLES COMPLETE")
    print("=" * 80)
    print("\nFor production deployment, see: DEPLOYMENT_GUIDE.md")
    print()
