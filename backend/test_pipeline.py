from anonymizer import LegalDocumentAnonymizer, AnonymizationContext
from batch import anonymize_documents
import re

def test_legal_transformer_ner():
    print("--- Starting Legal Transformer NER Test ---")
    
    context = AnonymizationContext()
    # Debug=True to see the model loading and filtering
    anonymizer = LegalDocumentAnonymizer(context, debug=True)
    
    doc = """
    SERVICE AGREEMENT
    Between Texas Eastern Transmission, LP ("Pipeline") and Chesapeake Utilities Corporation ("Customer").
    This "Project" relates to the "Service Agreements" dated December 1st, 2023.
    
    Section 1: Rate Schedule FT-1
    The MDQ for the Project is 50,000 MMBtu.
    Allocation of Capital Costs and Reservation Rate.
    Pipeline’s FERC Gas Tariff.
    
    Section 2: Signatures
    Alice Johnson (alice.j@gtc.com)
    Signed by Texas Eastern Transmission, LP.
    """
    
    print("\n[1] Anonymizing Legal Text...")
    anonymized = anonymizer.anonymize(doc)
    print("\n--- Result ---")
    print(anonymized)
    print("--- End Result ---\n")
    
    # 🔍 VERIFICATION
    
    # 1. REAL ENTITIES (Should be anonymized)
    print("CHECK: Texas Eastern Transmission, LP (ORG):", "[ORG_" in anonymized)
    print("CHECK: Chesapeake Utilities Corporation (ORG):", "[ORG_" in anonymized)
    print("CHECK: Alice Johnson (PERSON):", "[PERSON_" in anonymized)
    print("CHECK: alice.j@gtc.com (EMAIL):", "[EMAIL]" in anonymized)
    print("CHECK: December 1st, 2023 (DATE):", "[DATE_" in anonymized)
    
    # 2. LEGAL ARTIFACTS / BLOCKLIST (Should NOT be anonymized)
    print("CHECK: 'SERVICE AGREEMENT' preserved:", "SERVICE AGREEMENT" in anonymized)
    print("CHECK: 'Project' preserved:", "Project" in anonymized)
    print("CHECK: 'Service Agreements' preserved:", "Service Agreements" in anonymized)
    print("CHECK: 'Rate Schedule FT-1' preserved:", "Rate Schedule FT-1" in anonymized)
    print("CHECK: 'MDQ' preserved:", "MDQ" in anonymized)
    print("CHECK: 'Pipeline' preserved:", "Pipeline" in anonymized)
    print("CHECK: 'Customer' preserved:", "Customer" in anonymized)
    print("CHECK: 'FERC Gas Tariff' preserved:", "FERC Gas Tariff" in anonymized)

    # 3. CONSISTENCY
    org_placeholders = re.findall(r"\[ORG_\d+\]", anonymized)
    if org_placeholders:
        # Texas Eastern appears twice
        first_org = org_placeholders[0]
        count = anonymized.count(first_org)
        print(f"CHECK: Consistency for {first_org}: {count >= 2}")

    # 4. DISAMBIGUATION
    print("CHECK: MMBtu NOT anonymized as AMOUNT/ORG:", "MMBtu" in anonymized)

if __name__ == "__main__":
    try:
        test_legal_transformer_ner()
    except Exception as e:
        print(f"ERROR: {str(e)}")
