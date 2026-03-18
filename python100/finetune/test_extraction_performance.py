"""
Test clause extraction performance on sample contracts.
Evaluates the fine-tuned model's accuracy on key CUAD clauses.
"""

import torch
from clause_extraction import ClauseExtractor
import json


def test_extraction_performance():
    """Run extraction on sample contracts and report results."""
    
    print("=" * 80)
    print("CLAUSE EXTRACTION PERFORMANCE TEST")
    print("=" * 80)
    
    # Initialize extractor with fine-tuned model
    try:
        print("\n[1/3] Loading fine-tuned model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        extractor = ClauseExtractor(
            model_name="roberta-cuad-finetuned-cuadv1",
            device=device
        )
        print("✓ Model loaded successfully")
        print(f"  Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    # Sample contracts with expected clauses
    test_cases = [
        {
            "name": "Employment Agreement",
            "text": """
            EMPLOYMENT AGREEMENT
            Effective Date: January 1, 2024
            
            This Employment Agreement ("Agreement") is entered into between ABC Corporation 
            ("Company") and John Doe ("Employee").
            
            1. Non-Compete: Employee agrees not to engage in any competing business for 
            a period of two (2) years after termination of this agreement within a 
            100-mile radius of the Company's facilities.
            
            2. Governing Law: This Agreement shall be governed by and construed in 
            accordance with the laws of the State of California.
            
            3. Termination: The Company may terminate this Agreement for cause if Employee 
            breaches any material obligation. Either party may terminate without cause 
            upon 30 days' written notice.
            
            4. Non-Disparagement: Employee agrees not to make any disparaging remarks 
            about the Company or its management.
            """,
            "expected_clauses": [
                "Non-Compete",
                "Governing Law", 
                "Termination For Cause",
                "Non-Disparagement",
                "Effective Date"
            ]
        },
        {
            "name": "Software License Agreement",
            "text": """
            SOFTWARE LICENSE AGREEMENT
            
            This Software License Agreement ("License") is between TechCorp Inc. ("Licensor") 
            and Customer LLC ("Licensee").
            
            1. License Grant: Licensor grants Licensee a non-exclusive, non-transferable 
            license to use the Software for internal business purposes only.
            
            2. License Restrictions: Licensee shall not: (a) sublicense the Software; 
            (b) reverse engineer the Software; (c) remove copyright notices.
            
            3. Intellectual Property: All intellectual property rights in the Software 
            remain the sole and exclusive property of Licensor.
            
            4. No-Shop: During the term of this License, Licensor agrees not to solicit 
            or encourage customers of Licensee to switch to competing products.
            
            5. Payment Terms: Licensee shall pay an annual license fee of $50,000 due 
            within 30 days of each anniversary date.
            """,
            "expected_clauses": [
                "License Grant",
                "License Restriction",
                "Ip Ownership",
                "No-Shop",
                "Payment Terms"
            ]
        },
        {
            "name": "NDA with Termination",
            "text": """
            MUTUAL NON-DISCLOSURE AGREEMENT
            
            This Agreement is effective January 15, 2024 and remains in effect for 2 years.
            
            Party A and Party B agree to maintain the confidentiality of all disclosed 
            information. Neither party shall disclose sensitive information to third parties 
            without written consent.
            
            Governing Jurisdiction: This Agreement is governed by New York law.
            
            Termination Provision: Either party may terminate this NDA with 60 days' 
            written notice. Confidentiality obligations survive termination.
            
            Change of Control: If either party is acquired, this NDA remains in effect 
            and is binding on the acquirer.
            """,
            "expected_clauses": [
                "Effective Date",
                "End Date",
                "Governing Law",
                "Termination Provision",
                "Change Of Control"
            ]
        }
    ]
    
    print("\n[2/3] Running extraction on test contracts...\n")
    
    all_results = {}
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"Test Case {i}: {test_case['name']}")
        print("-" * 60)
        
        # Extract clauses
        results = extractor.extract_clauses(
            contract_text=test_case['text'],
            detected_clauses=test_case['expected_clauses'],
            confidence_threshold=0.3,
            return_dict=True
        )
        
        all_results[test_case['name']] = results
        
        # Report results
        if isinstance(results, dict):
            present_count = sum(1 for r in results.values() if r.get('Status') == 'PRESENT')
            
            for clause_name, data in results.items():
                status = data.get('Status', 'NOT PRESENT')
                status_symbol = "✓" if status == 'PRESENT' else "✗"
                confidence = data.get('Confidence', 0.0)
                extracted = data.get('Extracted Text', '')
                text_preview = (extracted[:50] + "...") if extracted else "(empty)"
                
                print(f"{status_symbol} {clause_name:30} | Conf: {confidence:.3f} | {text_preview}")
            
            print(f"\nSummary: {present_count}/{len(test_case['expected_clauses'])} clauses detected")
        else:
            print(f"Results type: {type(results)}")
        print()
    
    # Overall statistics
    print("[3/3] Generating statistics...\n")
    print("=" * 80)
    print("OVERALL PERFORMANCE SUMMARY")
    print("=" * 80)
    
    total_tested = 0
    total_detected = 0
    confidence_scores = []
    
    for test_name, results in all_results.items():
        if isinstance(results, dict):
            for clause_name, data in results.items():
                total_tested += 1
                status = data.get('Status', 'NOT PRESENT')
                if status == 'PRESENT':
                    total_detected += 1
                confidence = data.get('Confidence', 0.0)
                confidence_scores.append(confidence)
    
    detection_rate = (total_detected / total_tested * 100) if total_tested > 0 else 0
    avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
    
    print(f"\nTotal Clauses Tested: {total_tested}")
    print(f"Total Detected (status=PRESENT): {total_detected}")
    print(f"Detection Rate: {detection_rate:.1f}%")
    print(f"Average Confidence: {avg_confidence:.3f}")
    print(f"Max Confidence: {max(confidence_scores) if confidence_scores else 0:.3f}")
    print(f"Min Confidence: {min(confidence_scores) if confidence_scores else 0:.3f}")
    
    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    test_extraction_performance()
