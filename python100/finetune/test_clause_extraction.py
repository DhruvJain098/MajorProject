"""
Test and demonstration script for the Clause Extraction module.

This script shows how to use the ClauseExtractor to extract clauses from
contract text with proper error handling and result formatting.
"""

import logging
from clause_extraction import ClauseExtractor, extract_clauses

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==============================================================================
# SAMPLE CONTRACT TEXT (for demonstration)
# ==============================================================================

SAMPLE_CONTRACT = """
SOFTWARE LICENSE AND SERVICES AGREEMENT

This Software License and Services Agreement ("Agreement") is entered into as of 
January 15, 2024, between TechCorp Inc., a Delaware corporation ("Licensor"), and 
Enterprise Solutions LLC, a New York limited liability company ("Licensee").

WHEREAS, Licensor owns and operates software known as "CloudPlatform"; and
WHEREAS, Licensee desires to license the software and receive support services;

NOW, THEREFORE, in consideration of the mutual covenants herein:

1. LICENSE GRANT
Licensor hereby grants to Licensee a non-exclusive, non-transferable license to use 
the CloudPlatform software for Licensee's internal business purposes. The license 
is limited to the number of users specified in the applicable Order Form and does not 
include the right to sublicense or transfer to third parties without prior written consent.

2. TERM AND TERMINATION
This Agreement shall commence on the Effective Date and continue for an initial term 
of two (2) years, unless earlier terminated. After the initial term, this Agreement 
will automatically renew for successive one-year renewal terms unless either party 
provides written notice of non-renewal at least ninety (90) days prior to the end 
of the then-current term. Either party may terminate this Agreement for convenience 
upon thirty (30) days' written notice to the other party.

3. GOVERNING LAW AND JURISDICTION
This Agreement shall be governed by and construed in accordance with the laws of 
the State of California, without regard to its conflict of law principles.

4. CONFIDENTIALITY OBLIGATIONS
Each party agrees to keep the other party's confidential information strictly confidential 
and not to disclose it to third parties without the other party's prior written consent. 
Confidential information includes but is not limited to source code, algorithms, 
business plans, and customer lists.

5. INTELLECTUAL PROPERTY OWNERSHIP
All intellectual property rights in the CloudPlatform software, including but not limited 
to patents, copyrights, trade secrets, and know-how, shall remain with Licensor. 
Licensee shall not acquire any ownership rights in the software. Any modifications made 
by Licensee shall become the exclusive property of Licensor.

6. LIMITATION OF LIABILITY
IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR INDIRECT, INCIDENTAL, SPECIAL, 
CONSEQUENTIAL, OR PUNITIVE DAMAGES. THE TOTAL LIABILITY OF EITHER PARTY UNDER THIS 
AGREEMENT SHALL NOT EXCEED THE TOTAL FEES PAID BY LICENSEE IN THE TWELVE (12) MONTHS 
PRECEDING THE EVENT GIVING RISE TO LIABILITY.

7. WARRANTIES AND WARRANTY DURATION
Licensor warrants that the software will materially conform to the documentation 
provided. This warranty period shall be one (1) year from the date of delivery. 
EXCEPT AS EXPRESSLY STATED, LICENSOR DISCLAIMS ALL OTHER WARRANTIES, EXPRESS OR IMPLIED.

8. AUDIT RIGHTS
Licensor may audit Licensee's computers and records to verify compliance with this 
Agreement at least once per year upon thirty (30) days' prior written notice. Licensee 
shall provide Licensor with reasonable access to perform such audits.

9. NON-COMPETE RESTRICTION
During the term of this Agreement and for a period of two (2) years following termination, 
Licensee shall not directly or indirectly engage in any business or activity that competes 
with the CloudPlatform or related services, nor develop competing software within the 
United States.

10. ANTI-ASSIGNMENT
Neither party may assign its rights or obligations under this Agreement without the 
prior written consent of the other party. Any attempted assignment without such consent 
shall be void. This Agreement shall bind and inure to the benefit of the parties and 
their respective successors and permitted assigns.

Executed as of the date first written above, or the Effective Date.

Licensor:
TechCorp Inc.
By: ___________________________
Name: _________________________
Title: __________________________
Date: ___________________________

Licensee:
Enterprise Solutions LLC
By: ___________________________
Name: _________________________
Title: __________________________
Date: ___________________________
"""


# ==============================================================================
# EXAMPLE 1: Using the convenience function
# ==============================================================================

def example_convenience_function():
    """
    Example using the simple extract_clauses function.
    Best for one-off extractions.
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Using convenience function for one-off extraction")
    print("="*80)
    
    # Define which clauses were detected as present
    # (In a real system, these would come from a clause detection module)
    detected_clauses = [
        "License Grant",
        "Governing Law",
        "Confidentiality",
        "Ip Ownership Assignment",
        "Non-Compete",
        "Cap On Liability",
        "Warranty Duration",
        "Audit Rights",
        "Anti-Assignment",
        "Termination For Convenience"
    ]
    
    print(f"\nDetected clauses: {detected_clauses}")
    print("\nExtracting clause text...\n")
    
    # Extract clauses
    results = extract_clauses(
        contract_text=SAMPLE_CONTRACT,
        detected_clauses=detected_clauses,
        confidence_threshold=0.1  # Lower threshold for demo purposes
    )
    
    # Display results
    print("\nEXTRACTION RESULTS:")
    print("-" * 80)
    for clause_name, data in results.items():
        print(f"\n{clause_name}:")
        print(f"  Status: {data['Status']}")
        print(f"  Confidence: {data['Confidence']}")
        if data['Status'] == 'PRESENT':
            # Truncate long text for display
            text = data['Extracted Text']
            if len(text) > 100:
                text = text[:100] + "..."
            print(f"  Text: \"{text}\"")
        print()


# ==============================================================================
# EXAMPLE 2: Using the ClauseExtractor class for better control
# ==============================================================================

def example_class_based():
    """
    Example using the ClauseExtractor class.
    Best for processing multiple contracts or custom workflows.
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Using ClauseExtractor class for advanced usage")
    print("="*80)
    
    # Initialize extractor once (can be reused for multiple contracts)
    extractor = ClauseExtractor()
    
    # Show supported clauses
    print("\nSupported CUAD Clauses:")
    clauses = extractor.get_supported_clauses()
    for i, clause in enumerate(clauses, 1):
        print(f"  {i}. {clause}")
    
    print(f"\nTotal supported clauses: {len(clauses)}")
    
    # Extract a specific subset
    needed_clauses = [
        "Non-Compete",
        "Warranty Duration",
        "Audit Rights"
    ]
    
    print(f"\n\nExtracting specific clauses: {needed_clauses}")
    print("-" * 80)
    
    results = extractor.extract_clauses(
        contract_text=SAMPLE_CONTRACT,
        detected_clauses=needed_clauses,
        confidence_threshold=0.1,
        return_dict=True
    )
    
    # Display detailed results
    for clause_name, data in results.items():
        print(f"\n{clause_name}:")
        print(f"  Status: {data['Status']}")
        print(f"  Confidence: {data['Confidence']:.4f}")
        if data['Status'] == 'PRESENT':
            text = data['Extracted Text']
            if len(text) > 150:
                text = text[:150] + "..."
            print(f"  Text: \"{text}\"")


# ==============================================================================
# EXAMPLE 3: Custom processing with ClauseExtractionResult objects
# ==============================================================================

def example_custom_processing():
    """
    Example showing custom processing using ClauseExtractionResult objects.
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Custom processing with result objects")
    print("="*80)
    
    extractor = ClauseExtractor()
    
    clauses_to_check = [
        "IP Ownership Assignment",
        "Confidentiality",
        "Non-Compete",
        "Cap On Liability"
    ]
    
    # Get results as list of objects for more control
    results = extractor.extract_clauses(
        contract_text=SAMPLE_CONTRACT,
        detected_clauses=clauses_to_check,
        confidence_threshold=0.1,
        return_dict=False  # Returns list of ClauseExtractionResult objects
    )
    
    # Custom processing
    print("\nCustom Analysis:")
    print("-" * 80)
    
    present_clauses = [r for r in results if r.status == "PRESENT"]
    missing_clauses = [r for r in results if r.status == "NOT PRESENT"]
    
    print(f"\nFound {len(present_clauses)} of {len(clauses_to_check)} clauses")
    
    if present_clauses:
        print("\nCritical Clauses Detected:")
        for result in present_clauses:
            print(f"  ✓ {result.clause_name} (confidence: {result.confidence:.2f})")
            print(f"    Text snippet: {result.extracted_text[:80]}...")
    
    if missing_clauses:
        print("\nMissing Clauses:")
        for result in missing_clauses:
            print(f"  ✗ {result.clause_name}")


# ==============================================================================
# EXAMPLE 4: Error handling and edge cases
# ==============================================================================

def example_error_handling():
    """
    Example demonstrating error handling and edge cases.
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Error handling and edge cases")
    print("="*80)
    
    extractor = ClauseExtractor()
    
    # Test 1: Empty contract
    print("\nTest 1: Empty contract text")
    results = extractor.extract_clauses(
        contract_text="",
        detected_clauses=["Non-Compete"]
    )
    print(f"  Result: {results}")
    
    # Test 2: Unknown clause name
    print("\nTest 2: Unknown clause name")
    results = extractor.extract_clauses(
        contract_text=SAMPLE_CONTRACT,
        detected_clauses=["Non-Existent Clause", "License Grant"]
    )
    print(f"  Found {len(results)} valid clauses")
    
    # Test 3: Short contract with limited content
    print("\nTest 3: Short contract")
    short_contract = "This is a very short contract text."
    results = extractor.extract_clauses(
        contract_text=short_contract,
        detected_clauses=["Non-Compete", "License Grant"]
    )
    for clause, data in results.items():
        print(f"  {clause}: {data['Status']}")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("CLAUSE EXTRACTION MODULE - TEST & DEMONSTRATION")
    print("="*80)
    
    try:
        # Run all examples
        example_convenience_function()
        example_class_based()
        example_custom_processing()
        example_error_handling()
        
        print("\n" + "="*80)
        print("All examples completed successfully!")
        print("="*80)
        
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
