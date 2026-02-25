"""
Interactive Testing Tool for CUAD Clause Extraction
Paste contract text in terminal and test your model directly
"""

import torch
from clause_extraction import ClauseExtractor, CUAD_CLAUSE_QUESTIONS
import json
from pathlib import Path


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_clause_list():
    """Print available clauses"""
    print("\nAvailable CUAD Clauses:")
    print("-" * 80)
    clauses = list(CUAD_CLAUSE_QUESTIONS.keys())
    for i, clause in enumerate(clauses, 1):
        print(f"{i:2d}. {clause}")
    print("\nTotal clauses available: ", len(clauses))


def get_user_clauses():
    """Get clause selection from user"""
    print("\n" + "=" * 80)
    print("SELECT CLAUSES TO EXTRACT")
    print("=" * 80)
    
    print("\nOptions:")
    print("1. Enter clause numbers (e.g., 1,2,3)")
    print("2. Extract ALL clauses")
    print("3. Extract common clauses (Quick preset)")
    
    choice = input("\nYour choice (1/2/3): ").strip()
    
    clauses = list(CUAD_CLAUSE_QUESTIONS.keys())
    
    if choice == "2":
        return clauses
    elif choice == "3":
        return [
            "Non-Compete",
            "Governing Law",
            "Termination For Cause",
            "Effective Date",
            "License Grant",
            "Change Of Control",
            "Non-Disparagement",
            "Confidentiality"
        ]
    else:
        # Parse numbers
        try:
            numbers = [int(x.strip()) for x in input("Enter clause numbers (comma-separated): ").split(",")]
            selected = [clauses[n-1] for n in numbers if 1 <= n <= len(clauses)]
            return selected if selected else clauses[:5]
        except:
            return clauses[:5]


def get_contract_text():
    """Get contract text from user"""
    print("\n" + "=" * 80)
    print("ENTER CONTRACT TEXT")
    print("=" * 80)
    print("\nPaste your contract text. Press ENTER twice when done:")
    print("-" * 80)
    
    lines = []
    empty_count = 0
    
    try:
        while empty_count < 2:
            line = input()
            if line.strip() == "":
                empty_count += 1
            else:
                empty_count = 0
                lines.append(line)
    except EOFError:
        pass
    
    return "\n".join(lines)


def display_results(results, contract_text):
    """Display extraction results"""
    print("\n" + "=" * 80)
    print("EXTRACTION RESULTS")
    print("=" * 80)
    
    print(f"\nContract text length: {len(contract_text)} characters")
    print(f"Clauses processed: {len(results)}")
    
    present_count = sum(1 for r in results.values() if r.get('Status') == 'PRESENT')
    print(f"Clauses found: {present_count}/{len(results)}")
    
    print("\n" + "-" * 80)
    print("DETAILED RESULTS:")
    print("-" * 80)
    
    for clause_name, data in results.items():
        status = data.get('Status', 'NOT PRESENT')
        confidence = data.get('Confidence', 0)
        text = data.get('Extracted Text', '')
        
        # Color-coded status
        status_icon = "✓" if status == "PRESENT" else "✗"
        
        print(f"\n{status_icon} {clause_name}")
        print(f"   Status: {status}")
        print(f"   Confidence: {confidence:.4f}")
        
        if text:
            # Preview text (first 150 chars)
            preview = text[:150] + ("..." if len(text) > 150 else "")
            print(f"   Text: {preview}")


def save_results_option(results, contract_text):
    """Option to save results to file"""
    save = input("\n\nSave results to file? (y/n): ").strip().lower()
    
    if save == 'y':
        filename = input("Enter filename (without extension): ").strip()
        if not filename:
            filename = "test_results"
        
        # Save as JSON
        output_data = {
            "contract_length": len(contract_text),
            "contract_preview": contract_text[:500] + "..." if len(contract_text) > 500 else contract_text,
            "extraction_results": results
        }
        
        with open(f"{filename}.json", "w") as f:
            json.dump(output_data, f, indent=2)
        
        print(f"✓ Results saved to: {filename}.json")


def test_sample_contracts():
    """Test with sample contracts"""
    print("\n" + "=" * 80)
    print("SAMPLE CONTRACTS")
    print("=" * 80)
    
    samples = {
        "1. Employment Agreement": """
        EMPLOYMENT AGREEMENT
        
        This Employment Agreement, effective January 1, 2024, is between TechCorp Inc.
        and John Smith.
        
        Non-Compete: Employee agrees not to compete for two (2) years after termination
        within 100 miles of our offices.
        
        Governing Law: This agreement is governed by California law.
        
        Termination for Cause: Company may terminate if employee breaches obligations or
        engages in misconduct with 15 days notice.
        
        Non-Disparagement: Employee agrees not to make negative comments about the company.
        """,
        
        "2. Software License": """
        SOFTWARE LICENSE AGREEMENT
        
        License Grant: Licensor grants a non-exclusive, non-transferable license for
        internal use only.
        
        License Restrictions: Licensee shall not sublicense, reverse engineer, or
        remove copyright notices.
        
        IP Ownership: All intellectual property remains property of Licensor.
        
        Payment Terms: Annual license fee of $50,000 due within 30 days.
        """,
        
        "3. NDA": """
        MUTUAL NONDISCLOSURE AGREEMENT
        
        Effective Date: January 15, 2024
        
        Governing Law: New York law governs this agreement
        
        Change of Control: If either party is acquired, this NDA remains binding
        on the acquirer.
        
        Confidentiality: Obligations survive 3 years after termination.
        """
    }
    
    for name, text in samples.items():
        print(f"\n{name}")
        print(f"Length: {len(text)} characters")
    
    choice = input("\nSelect sample (1/2/3) or skip (s): ").strip()
    
    if choice in ["1", "2", "3"]:
        idx = int(choice) - 1
        return list(samples.values())[idx]
    
    return None


def main():
    """Main interactive testing loop"""
    
    print_header("CUAD CLAUSE EXTRACTION - INTERACTIVE TESTER")
    
    # Initialize model
    print("\n[Loading Model...]")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        extractor = ClauseExtractor(
            model_name="roberta-cuad-finetuned-cuadv1",
            device=device
        )
        print(f"✓ Model loaded on {device.upper()}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return
    
    # Main loop
    while True:
        print_header("MAIN MENU")
        print("\nOptions:")
        print("1. Paste contract text and extract clauses")
        print("2. View available clauses")
        print("3. Test with sample contract")
        print("4. Batch test (multiple texts)")
        print("5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == "1":
            # Get contract text
            contract_text = get_contract_text()
            
            if not contract_text.strip():
                print("✗ No text provided. Try again.")
                continue
            
            # Get clauses to extract
            clauses = get_user_clauses()
            
            # Extract
            print("\n[Extracting clauses...]")
            try:
                results = extractor.extract_clauses(
                    contract_text=contract_text,
                    detected_clauses=clauses,
                    confidence_threshold=0.3,
                    return_dict=True
                )
                
                # Display results
                display_results(results, contract_text)
                
                # Save option
                save_results_option(results, contract_text)
                
            except Exception as e:
                print(f"✗ Extraction failed: {e}")
        
        elif choice == "2":
            print_clause_list()
        
        elif choice == "3":
            sample_text = test_sample_contracts()
            if sample_text:
                print("\n[Using sample contract]")
                clauses = [
                    "Non-Compete",
                    "Governing Law",
                    "Termination For Cause",
                    "License Grant",
                    "Change Of Control"
                ]
                
                print("[Extracting clauses...]")
                try:
                    results = extractor.extract_clauses(
                        contract_text=sample_text,
                        detected_clauses=clauses,
                        confidence_threshold=0.3,
                        return_dict=True
                    )
                    display_results(results, sample_text)
                    save_results_option(results, sample_text)
                except Exception as e:
                    print(f"✗ Error: {e}")
        
        elif choice == "4":
            print("\n[Batch Testing]")
            num_docs = int(input("How many documents to test? "))
            
            all_results = {}
            for i in range(num_docs):
                print(f"\n--- Document {i+1}/{num_docs} ---")
                text = get_contract_text()
                if text.strip():
                    clauses = get_user_clauses()
                    try:
                        results = extractor.extract_clauses(
                            contract_text=text,
                            detected_clauses=clauses,
                            confidence_threshold=0.3,
                            return_dict=True
                        )
                        all_results[f"Document_{i+1}"] = results
                    except Exception as e:
                        print(f"✗ Error: {e}")
            
            # Save batch results
            if all_results:
                with open("batch_results.json", "w") as f:
                    json.dump(all_results, f, indent=2)
                print(f"\n✓ Batch results saved to: batch_results.json")
        
        elif choice == "5":
            print("\n✓ Goodbye!")
            break
        
        else:
            print("✗ Invalid choice. Try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✓ Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
