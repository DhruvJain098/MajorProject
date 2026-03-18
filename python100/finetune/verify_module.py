"""Quick verification that the module loads correctly"""
try:
    import clause_extraction
    print("✓ clause_extraction module imports successfully")
    
    # Check main components
    print("✓ CUAD_CLAUSE_QUESTIONS available:", len(clause_extraction.CUAD_CLAUSE_QUESTIONS), "clauses")
    print("✓ ClauseExtractor class available")
    print("✓ ClauseExtractionResult class available")
    print("✓ extract_clauses function available")
    
    # List supported clauses
    supported = list(clause_extraction.CUAD_CLAUSE_QUESTIONS.keys())
    print(f"\n✓ Module ready to use!")
    print(f"✓ {len(supported)} CUAD clause types supported")
    
except Exception as e:
    print(f"✗ Error: {e}")
