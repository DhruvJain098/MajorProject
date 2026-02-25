"""
Integration Example: Clause Detection + Extraction Pipeline

This script demonstrates how the Clause Extraction module integrates with
a (hypothetical) Clause Detection module to create a complete contract
analysis pipeline.

PIPELINE:
  Raw Contract Text 
  → Detection Module (identify which clauses are present)
  → Extraction Module (extract text spans for identified clauses)
  → Structured Results (for downstream processing)
"""

import logging
from typing import List, Dict
import json

# Import the extraction module
from clause_extraction import ClauseExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==============================================================================
# MOCK DETECTION MODULE
# ==============================================================================

class MockClauseDetector:
    """
    Mock clause detection module.
    
    In a real system, this would use:
    - Rule-based detection (keyword matching)
    - ML model (classification)
    - Multi-model ensemble
    
    For now, we'll simulate detection based on keyword presence.
    """
    
    SIGNATURE_KEYWORDS = {
        "Non-Compete": ["non-compete", "non compete", "non-compete clause", 
                       "competitive restriction", "compete"],
        "Confidentiality": ["confidential", "confidentiality", "proprietary",
                           "trade secret", "non-disclosure", "nda"],
        "License Grant": ["license", "licensed software", "grant", "grant of license"],
        "Ip Ownership Assignment": ["intellectual property", "ip ownership", "ownership",
                                   "proprietary rights", "exclusive ownership"],
        "Warranty Duration": ["warranty", "warrant that", "duration of warranty",
                            "warranty period"],
        "Cap On Liability": ["cap on liability", "limitation of liability", "capped",
                            "liability cap", "maximum liability"],
        "Audit Rights": ["audit", "audit rights", "audit access", "auditable"],
        "Anti-Assignment": ["anti-assignment", "assignment", "assign", "assignable",
                           "consent required"],
        "Governing Law": ["governing law", "governed by", "jurisdiction", "applicable law"],
        "Termination For Convenience": ["terminate for convenience", "may terminate",
                                       "terminate without cause", "termination rights"],
    }
    
    @staticmethod
    def detect(contract_text: str, detection_threshold: float = 0.5) -> List[str]:
        """
        Detect clauses present in contract using keyword matching.
        
        Args:
            contract_text: Raw contract text
            detection_threshold: Minimum keyword match score
            
        Returns:
            List of detected clause names
        """
        detected = []
        text_lower = contract_text.lower()
        
        # Check each clause type
        for clause_name, keywords in MockClauseDetector.SIGNATURE_KEYWORDS.items():
            # Count keyword matches
            matches = sum(1 for kw in keywords if kw in text_lower)
            
            if matches > 0:
                detected.append(clause_name)
                logger.debug(f"  ✓ {clause_name} detected ({matches} keyword(s))")
            else:
                logger.debug(f"  ✗ {clause_name} not detected")
        
        return sorted(detected)


# ==============================================================================
# COMPLETE ANALYSIS PIPELINE
# ==============================================================================

class ContractAnalysisPipeline:
    """
    Complete pipeline for contract clause detection and extraction.
    """
    
    def __init__(self):
        """Initialize the pipeline components."""
        self.detector = MockClauseDetector()
        self.extractor = ClauseExtractor()
        logger.info("✓ Pipeline initialized")
    
    def analyze_contract(
        self,
        contract_text: str,
        confidence_threshold: float = 0.3,
        detection_threshold: float = 0.5
    ) -> Dict:
        """
        Complete analysis: detect & extract clauses.
        
        Args:
            contract_text: Raw contract document
            confidence_threshold: Minimum extraction confidence
            detection_threshold: Minimum detection confidence
            
        Returns:
            Complete analysis results with detection and extraction data
        """
        logger.info("=" * 80)
        logger.info("STARTING CONTRACT ANALYSIS")
        logger.info("=" * 80)
        
        # Step 1: Detect clauses
        logger.info("\nStep 1: CLAUSE DETECTION")
        logger.info("-" * 80)
        detected_clauses = self.detector.detect(
            contract_text,
            detection_threshold=detection_threshold
        )
        logger.info(f"✓ Detected {len(detected_clauses)} clause types:")
        for clause in detected_clauses:
            logger.info(f"  • {clause}")
        
        # Step 2: Extract clause text
        logger.info("\nStep 2: CLAUSE EXTRACTION")
        logger.info("-" * 80)
        extraction_results = self.extractor.extract_clauses(
            contract_text=contract_text,
            detected_clauses=detected_clauses,
            confidence_threshold=confidence_threshold,
            return_dict=True
        )
        
        # Summarize extraction results
        present = sum(1 for r in extraction_results.values() if r['Status'] == 'PRESENT')
        logger.info(f"✓ Extracted {present}/{len(extraction_results)} clause text spans")
        
        # Step 3: Format results
        logger.info("\nStep 3: RESULTS FORMATTING")
        logger.info("-" * 80)
        
        analysis_results = {
            "detection": {
                "total_detected": len(detected_clauses),
                "detected_clauses": detected_clauses
            },
            "extraction": extraction_results,
            "summary": {
                "total_processed": len(extraction_results),
                "present": present,
                "not_present": len(extraction_results) - present,
                "confidence_threshold_used": confidence_threshold
            }
        }
        
        logger.info("\nAnalysis Summary:")
        logger.info(f"  • Total clauses processed: {analysis_results['summary']['total_processed']}")
        logger.info(f"  • Clauses with extracted text: {analysis_results['summary']['present']}")
        logger.info(f"  • Clauses without extracted text: {analysis_results['summary']['not_present']}")
        
        logger.info("\n" + "=" * 80)
        logger.info("ANALYSIS COMPLETE")
        logger.info("=" * 80)
        
        return analysis_results
    
    def format_results_for_display(self, results: Dict) -> str:
        """
        Format results in readable format for users.
        """
        output = "\n" + "=" * 80 + "\n"
        output += "CONTRACT ANALYSIS RESULTS\n"
        output += "=" * 80 + "\n\n"
        
        # Summary
        summary = results['summary']
        output += f"SUMMARY:\n"
        output += f"  Total Clauses Analyzed: {summary['total_processed']}\n"
        output += f"  Clauses Found: {summary['present']}\n"
        output += f"  Clauses Not Found: {summary['not_present']}\n"
        output += f"  Confidence Threshold: {summary['confidence_threshold_used']}\n"
        output += "\n"
        
        # Detailed results
        output += "DETAILED RESULTS:\n"
        output += "-" * 80 + "\n"
        
        extraction = results['extraction']
        for clause_name, data in sorted(extraction.items()):
            output += f"\n{clause_name}:\n"
            output += f"  Status: {data['Status']}\n"
            output += f"  Confidence: {data['Confidence']:.2%}\n"
            
            if data['Status'] == 'PRESENT':
                text = data['Extracted Text']
                if len(text) > 150:
                    text = text[:150] + "..."
                output += f"  Text: {text}\n"
        
        output += "\n" + "=" * 80 + "\n"
        return output


# ==============================================================================
# USAGE EXAMPLES
# ==============================================================================

def example_1_basic_usage():
    """Example 1: Basic contract analysis"""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Basic Contract Analysis")
    print("=" * 80)
    
    # Sample contract
    contract = """
    SERVICE AGREEMENT
    
    This Service Agreement is made between ServiceCorp and ClientInc.
    
    1. CONFIDENTIALITY: Both parties agree to maintain strict confidentiality 
    of all proprietary information and trade secrets.
    
    2. NON-COMPETE: During the term and for 2 years after termination, 
    neither party shall compete in the same geographic area.
    
    3. LICENSE GRANT: ServiceCorp grants ClientInc a limited license to use 
    the service for its internal business purposes.
    
    4. LIABILITY: ServiceCorp's liability is capped at the total fees paid.
    """
    
    # Create pipeline and analyze
    pipeline = ContractAnalysisPipeline()
    results = pipeline.analyze_contract(contract, confidence_threshold=0.2)
    
    # Display results
    print(pipeline.format_results_for_display(results))


def example_2_detailed_analysis():
    """Example 2: Detailed analysis with filtering"""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Detailed Analysis with High Confidence Filter")
    print("=" * 80)
    
    contract = """
    EMPLOYMENT AGREEMENT
    
    Between ABC Corporation and John Doe
    
    TERM: This agreement is effective as of January 1, 2024.
    
    Job Title: Senior Development Engineer
    
    Compensation: $150,000 per annum
    
    Confidentiality: Employee acknowledges that during employment, 
    they will have access to confidential information, trade secrets, 
    and proprietary business information. Employee agrees not to 
    disclose this information without express written consent.
    
    Non-Compete Agreement: For a period of two (2) years following 
    termination of employment, Employee cannot work for any competing firm
    within a 100-mile radius of ABC Corporation.
    
    Intellectual Property: All intellectual property created during 
    employment is exclusive property of ABC Corporation.
    
    Termination: Either party may terminate this employment relationship 
    upon 30 days written notice.
    """
    
    pipeline = ContractAnalysisPipeline()
    results = pipeline.analyze_contract(contract, confidence_threshold=0.4)
    
    # Custom filtering: show only high-confidence results
    print("\nHIGH CONFIDENCE EXTRACTIONS (≥0.7):")
    print("-" * 80)
    
    extraction = results['extraction']
    high_conf = {
        clause: data for clause, data in extraction.items()
        if data['Status'] == 'PRESENT' and data['Confidence'] >= 0.7
    }
    
    if high_conf:
        for clause, data in high_conf.items():
            print(f"\n✓ {clause}")
            print(f"  Confidence: {data['Confidence']:.2%}")
            print(f"  Text: {data['Extracted Text'][:100]}...")
    else:
        print("No high-confidence extractions found.")


def example_3_json_export():
    """Example 3: Export results as JSON"""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: JSON Export")
    print("=" * 80)
    
    contract = """
    PARTNERSHIP AGREEMENT
    
    This agreement establishes a partnership between TechStartup and 
    CapitalFund, governed by California law.
    
    IP Rights: All intellectual property developed remains the exclusive 
    property of TechStartup unless jointly developed.
    
    Audit: CapitalFund may audit TechStartup's records quarterly.
    
    Non-Competition: TechStartup shall not engage in competing activities 
    for 3 years post-termination within the United States.
    """
    
    pipeline = ContractAnalysisPipeline()
    results = pipeline.analyze_contract(contract, confidence_threshold=0.2)
    
    # Export as JSON
    json_output = json.dumps(results, indent=2)
    print("\nJSON Export:")
    print(json_output)


def example_4_batch_processing():
    """Example 4: Batch processing multiple contracts"""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Batch Processing")
    print("=" * 80)
    
    contracts = [
        {
            "id": "contract_001",
            "name": "Service Agreement",
            "text": "This agreement... confidentiality clause... non-compete clause..."
        },
        {
            "id": "contract_002",
            "name": "License Agreement",
            "text": "Grant of license... warranty... limitation of liability..."
        },
    ]
    
    pipeline = ContractAnalysisPipeline()
    
    print(f"\nProcessing {len(contracts)} contracts...\n")
    
    for contract_info in contracts:
        print(f"\nProcessing: {contract_info['name']} ({contract_info['id']})")
        results = pipeline.analyze_contract(
            contract_info['text'],
            confidence_threshold=0.3
        )
        
        # Quick summary
        summary = results['summary']
        print(f"  → Found {summary['present']} clause(s)")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("INTEGRATION EXAMPLE: DETECTION + EXTRACTION PIPELINE")
    print("=" * 80)
    
    try:
        # Run all examples
        example_1_basic_usage()
        example_2_detailed_analysis()
        example_3_json_export()
        example_4_batch_processing()
        
        print("\n" + "=" * 80)
        print("All examples completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
