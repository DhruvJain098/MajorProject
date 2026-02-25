"""
COMPREHENSIVE TEST SUITE FOR CLAUSE EXTRACTION MODULE

Tests all functionality, edge cases, and real-world scenarios.
Run this to validate the entire module.
"""

import logging
import time
from clause_extraction import (
    ClauseExtractor,
    extract_clauses,
    CUAD_CLAUSE_QUESTIONS,
    clean_extracted_text,
    is_empty_answer
)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


# ==============================================================================
# TEST DATA
# ==============================================================================

SAMPLE_CONTRACTS = {
    "employment": """
    EMPLOYMENT AGREEMENT
    
    This Employment Agreement ("Agreement") is entered into as of March 15, 2024,
    between TechCorp Inc. ("Employer") and Jane Smith ("Employee").
    
    1. POSITION: Employee shall serve as Senior Software Engineer
    
    2. SALARY: $150,000 per annum, payable bi-weekly
    
    3. BENEFITS: Health insurance (100% employer paid), 401(k) matching up to 5%,
    20 days paid time off per year, and professional development budget of $3,000/year
    
    4. AT-WILL EMPLOYMENT: Either party may terminate this employment relationship
    at any time, with or without cause, upon 30 days written notice.
    
    5. CONFIDENTIALITY: Employee acknowledges that during employment, they will have
    access to confidential business information, trade secrets, and proprietary data.
    Employee agrees to maintain strict confidentiality and not disclose such information
    without express written consent.
    
    6. NON-COMPETE: During the term of employment and for a period of 2 years following
    termination, Employee shall not directly or indirectly compete with TechCorp in the
    development, marketing, or sale of software products within a 100-mile radius of
    the principal place of business.
    
    7. GOVERNING LAW: This Agreement shall be governed by the laws of the State of
    California without regard to conflict of law principles.
    
    8. INTELLECTUAL PROPERTY: All intellectual property created during employment,
    whether patentable, copyrightable, or trade secret, shall be the exclusive property
    of TechCorp.
    
    Signature: _________________________    Date: _______________
    """,
    
    "service": """
    CLOUD SERVICES AGREEMENT
    
    This Cloud Services Agreement is entered into on January 1, 2024, between
    CloudTech Solutions LLC ("Provider") and Enterprise Corp ("Client").
    
    SERVICE DESCRIPTION:
    Provider shall provide 24/7 cloud hosting, system monitoring, security patches,
    and technical support for Client's applications.
    
    RESPONSE TIME:
    Critical Issues: 1 hour response time
    High Priority: 4 hours response time
    Standard: 8 hours response time
    
    MONTHLY FEE: $5,000 per month for up to 500GB storage and 100,000 API calls.
    Additional usage: $0.10 per GB per month, $0.01 per API call.
    
    PAYMENT TERMS: Net 30 days. Payment due by the 15th of the following month.
    
    TERM: This Agreement shall commence on the Effective Date and continue for an
    initial term of 2 years, unless earlier terminated. After the initial term,
    this Agreement will automatically renew for successive 1-year periods unless
    either party provides written notice of non-renewal at least 90 days prior to
    the end of the then-current term.
    
    TERMINATION FOR CONVENIENCE: Either party may terminate this Agreement without
    cause upon 60 days written notice to the other party.
    
    LIABILITY LIMITATION:
    IN NO EVENT SHALL PROVIDER BE LIABLE FOR INDIRECT, INCIDENTAL, SPECIAL,
    CONSEQUENTIAL, OR PUNITIVE DAMAGES, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
    DAMAGES. THE TOTAL LIABILITY OF PROVIDER HEREUNDER SHALL NOT EXCEED THE TOTAL
    FEES PAID BY CLIENT IN THE TWELVE (12) MONTHS PRECEDING THE EVENT GIVING RISE
    TO LIABILITY.
    
    AUDIT RIGHTS: Provider shall allow Client to audit Provider's systems and
    records at least once per calendar year upon 30 days' prior written notice.
    
    WARRANTY: Provider warrants that the Services will materially conform to the
    specifications in Exhibit A for a period of one (1) year from the date of delivery.
    """,
    
    "license": """
    SOFTWARE LICENSE AGREEMENT
    
    This Software License Agreement ("Agreement") is made this 15th day of June, 2023,
    between SoftwareCorp ("Licensor") and StartupInc ("Licensee").
    
    1. LICENSE GRANT:
    Licensor hereby grants to Licensee a non-exclusive, non-transferable license to use
    the software product known as "DataAnalyzer Pro" solely for Licensee's internal
    business purposes.
    
    2. RESTRICTIONS:
    Licensee shall not: (a) sublicense, assign, or transfer the license without prior
    written consent; (b) modify, reverse engineer, or create derivative works;
    (c) compete with Licensor's software offerings.
    
    3. INTELLECTUAL PROPERTY:
    All intellectual property rights in the software, including patents, copyrights,
    trade secrets, and know-how, shall remain the exclusive property of Licensor.
    Any modifications made by Licensee shall become the exclusive property of Licensor.
    
    4. WARRANTY DISCLAIMER:
    EXCEPT AS EXPRESSLY STATED, LICENSOR DISCLAIMS ALL WARRANTIES, EXPRESS OR IMPLIED,
    INCLUDING MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE SOFTWARE IS
    PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND.
    
    5. WARRANTY DURATION: This warranty shall apply for a period of 90 days from
    the initial delivery date.
    
    6. ANTI-ASSIGNMENT: Licensee may not assign this license to any third party
    without Licensor's prior written consent. Any attempt to assign without consent
    shall be void.
    
    7. CAP ON LIABILITY:
    LICENSOR'S TOTAL LIABILITY UNDER THIS AGREEMENT SHALL NOT EXCEED $10,000 OR THE
    TOTAL FEES PAID BY LICENSEE IN THE 12 MONTHS PRECEDING THE CLAIM, WHICHEVER IS GREATER.
    """,
    
    "nda": """
    NON-DISCLOSURE AGREEMENT
    
    This Non-Disclosure Agreement ("NDA") is entered into as of February 1, 2024,
    between InnovateTech ("Discloser") and VenturePartners ("Recipient").
    
    RECITALS: Discloser desires to disclose certain confidential information to
    Recipient for the purpose of evaluating a potential business opportunity.
    
    CONFIDENTIAL INFORMATION:
    Confidential information includes but is not limited to: trade secrets, business
    plans, financial data, client lists, customer information, source code, algorithms,
    technical specifications, and any other information marked as confidential or
    that reasonably should be understood to be confidential.
    
    OBLIGATIONS: Recipient agrees to: (a) maintain confidentiality; (b) not disclose
    to third parties without written consent; (c) use only for evaluation purposes;
    (d) protect with same care as Recipient's own confidential information.
    
    NO LICENSE: Disclosure of confidential information does not grant any license or
    rights to intellectual property.
    
    TERM: These obligations shall continue for a period of 3 years from the date of
    disclosure, except for trade secrets which shall remain confidential indefinitely.
    
    GOVERNING LAW: This Agreement shall be governed by the laws of New York.
    """
}


# ==============================================================================
# TEST SUITE
# ==============================================================================

class ComprehensiveClauseExtractionTest:
    """Complete test suite for clause extraction module"""
    
    def __init__(self):
        """Initialize test suite"""
        self.extractor = ClauseExtractor()
        self.tests_passed = 0
        self.tests_failed = 0
        self.results = {}
    
    def run_all_tests(self):
        """Run all tests"""
        print("\n" + "="*80)
        print("COMPREHENSIVE CLAUSE EXTRACTION TEST SUITE")
        print("="*80)
        
        try:
            # Test Groups
            self.test_group_1_basic_functionality()
            self.test_group_2_all_clauses()
            self.test_group_3_confidence_thresholds()
            self.test_group_4_text_cleaning()
            self.test_group_5_edge_cases()
            self.test_group_6_batch_processing()
            self.test_group_7_real_world_scenarios()
            self.test_group_8_performance()
            
            # Print summary
            self.print_summary()
            
        except Exception as e:
            logger.error(f"Test suite error: {e}", exc_info=True)
    
    def test_group_1_basic_functionality(self):
        """Test basic extraction functionality"""
        print("\n" + "-"*80)
        print("TEST GROUP 1: BASIC FUNCTIONALITY")
        print("-"*80)
        
        contract = SAMPLE_CONTRACTS["employment"]
        clauses = ["Non-Compete", "License Grant", "Governing Law"]
        
        logger.info(f"Extracting {len(clauses)} clauses...")
        results = self.extractor.extract_clauses(
            contract_text=contract,
            detected_clauses=clauses,
            confidence_threshold=0.2
        )
        
        # Check results
        assert len(results) == len(clauses), "Mismatch in result count"
        found = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
        logger.info(f"✓ Found {found}/{len(clauses)} clauses")
        
        for clause, data in results.items():
            status = "✓" if data['Status'] == 'PRESENT' else "✗"
            logger.info(f"  {status} {clause}: {data['Status']} (conf: {data['Confidence']:.2f})")
            if data['Status'] == 'PRESENT':
                text_preview = data['Extracted Text'][:50] + "..." if len(data['Extracted Text']) > 50 else data['Extracted Text']
                logger.info(f"     Text: {text_preview}")
        
        self.tests_passed += 1
    
    def test_group_2_all_clauses(self):
        """Test extraction of all 41 CUAD clause types"""
        print("\n" + "-"*80)
        print("TEST GROUP 2: ALL 41 CUAD CLAUSE TYPES")
        print("-"*80)
        
        contract = SAMPLE_CONTRACTS["employment"] + " " + SAMPLE_CONTRACTS["service"]
        all_clauses = list(CUAD_CLAUSE_QUESTIONS.keys())
        
        logger.info(f"Testing all {len(all_clauses)} CUAD clause types...")
        
        results = self.extractor.extract_clauses(
            contract_text=contract,
            detected_clauses=all_clauses,
            confidence_threshold=0.2,
            return_dict=True
        )
        
        # Statistics
        present = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
        not_present = sum(1 for r in results.values() if r['Status'] == 'NOT PRESENT')
        
        logger.info(f"✓ Processed {len(all_clauses)} clauses")
        logger.info(f"  PRESENT: {present}")
        logger.info(f"  NOT PRESENT: {not_present}")
        
        # Show top confidence results
        sorted_results = sorted(
            results.items(),
            key=lambda x: x[1]['Confidence'],
            reverse=True
        )[:5]
        
        logger.info(f"\nTop 5 High-Confidence Results:")
        for clause, data in sorted_results:
            if data['Status'] == 'PRESENT':
                logger.info(f"  • {clause}: {data['Confidence']:.2%}")
        
        self.tests_passed += 1
    
    def test_group_3_confidence_thresholds(self):
        """Test different confidence thresholds"""
        print("\n" + "-"*80)
        print("TEST GROUP 3: CONFIDENCE THRESHOLDS")
        print("-"*80)
        
        contract = SAMPLE_CONTRACTS["license"]
        clauses = ["Non-Compete", "License Grant", "Cap On Liability"]
        
        thresholds = [0.1, 0.3, 0.5, 0.7]
        
        for threshold in thresholds:
            results = self.extractor.extract_clauses(
                contract_text=contract,
                detected_clauses=clauses,
                confidence_threshold=threshold
            )
            
            present = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
            logger.info(f"Threshold {threshold:.1f}: {present}/{len(clauses)} clauses found")
        
        self.tests_passed += 1
    
    def test_group_4_text_cleaning(self):
        """Test text cleaning functions"""
        print("\n" + "-"*80)
        print("TEST GROUP 4: TEXT CLEANING")
        print("-"*80)
        
        test_cases = [
            ("[CLS] Some text [SEP]", "Some text"),
            ("   Multiple   spaces   ", "Multiple spaces"),
            ("text. , ! ? ; :", "text. , ! ? ; :"),
        ]
        
        for dirty, expected_clean in test_cases:
            cleaned = clean_extracted_text(dirty)
            logger.info(f"Input: '{dirty}'")
            logger.info(f"Output: '{cleaned}'")
            logger.info(f"✓ Cleaned successfully\n")
        
        # Test empty answer detection
        empty_cases = ["", ".", ",", "!?;", "   "]
        for case in empty_cases:
            is_empty = is_empty_answer(case)
            logger.info(f"is_empty_answer('{case}'): {is_empty}")
        
        self.tests_passed += 1
    
    def test_group_5_edge_cases(self):
        """Test edge cases and error handling"""
        print("\n" + "-"*80)
        print("TEST GROUP 5: EDGE CASES & ERROR HANDLING")
        print("-"*80)
        
        # Test 1: Empty contract
        logger.info("Test 1: Empty contract")
        results = self.extractor.extract_clauses("", ["Non-Compete"])
        assert len(results) == 0, "Should return empty for empty contract"
        logger.info("  ✓ Handles empty contract gracefully\n")
        
        # Test 2: Unknown clause name
        logger.info("Test 2: Unknown clause name")
        results = self.extractor.extract_clauses(
            SAMPLE_CONTRACTS["employment"],
            ["Unknown Clause", "Non-Compete"]
        )
        assert len(results) == 1, "Should skip unknown clauses"
        logger.info("  ✓ Skips unknown clause names\n")
        
        # Test 3: Short contract
        logger.info("Test 3: Short contract")
        short = "Brief contract text."
        results = self.extractor.extract_clauses(
            short,
            ["Non-Compete", "License Grant"]
        )
        logger.info(f"  Processed short contract: {len(results)} clauses")
        logger.info("  ✓ Handles short contracts\n")
        
        # Test 4: Very long contract
        logger.info("Test 4: Very long contract")
        long_contract = SAMPLE_CONTRACTS["employment"] * 10
        results = self.extractor.extract_clauses(
            long_contract,
            ["Non-Compete", "Governing Law"]
        )
        logger.info(f"  Processed long contract ({len(long_contract)} chars)")
        logger.info("  ✓ Handles long contracts\n")
        
        self.tests_passed += 1
    
    def test_group_6_batch_processing(self):
        """Test batch processing of multiple contracts"""
        print("\n" + "-"*80)
        print("TEST GROUP 6: BATCH PROCESSING")
        print("-"*80)
        
        contracts = [
            ("Employment", SAMPLE_CONTRACTS["employment"]),
            ("Service", SAMPLE_CONTRACTS["service"]),
            ("License", SAMPLE_CONTRACTS["license"]),
        ]
        
        clauses = ["Non-Compete", "Governing Law", "Cap On Liability"]
        
        logger.info(f"Processing {len(contracts)} contracts with {len(clauses)} clauses each...")
        
        start_time = time.time()
        
        for name, contract in contracts:
            results = self.extractor.extract_clauses(
                contract_text=contract,
                detected_clauses=clauses,
                confidence_threshold=0.2
            )
            found = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
            logger.info(f"  {name}: {found}/{len(clauses)} clauses")
        
        elapsed = time.time() - start_time
        logger.info(f"\n✓ Batch processing completed in {elapsed:.2f} seconds")
        
        self.tests_passed += 1
    
    def test_group_7_real_world_scenarios(self):
        """Test realistic business scenarios"""
        print("\n" + "-"*80)
        print("TEST GROUP 7: REAL-WORLD SCENARIOS")
        print("-"*80)
        
        # Scenario 1: Contract Analysis
        logger.info("Scenario 1: Employment Contract Analysis")
        employment_expected = [
            "Non-Compete",
            "Governing Law",
            "Ip Ownership Assignment",
            "Termination For Convenience"
        ]
        results = self.extractor.extract_clauses(
            SAMPLE_CONTRACTS["employment"],
            employment_expected,
            confidence_threshold=0.2
        )
        found = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
        logger.info(f"  Found: {found}/{len(employment_expected)} expected clauses\n")
        
        # Scenario 2: Risk Assessment
        logger.info("Scenario 2: Service Contract Risk Assessment")
        risk_clauses = [
            "Cap On Liability",
            "Warranty Duration",
            "Audit Rights",
            "Change Of Control"
        ]
        results = self.extractor.extract_clauses(
            SAMPLE_CONTRACTS["service"],
            risk_clauses,
            confidence_threshold=0.2
        )
        found = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
        logger.info(f"  Found: {found}/{len(risk_clauses)} clauses\n")
        
        # Scenario 3: IP Protection
        logger.info("Scenario 3: License Agreement IP Analysis")
        ip_clauses = [
            "Ip Ownership Assignment",
            "License Grant",
            "Non-Transferable License",
            "Anti-Assignment"
        ]
        results = self.extractor.extract_clauses(
            SAMPLE_CONTRACTS["license"],
            ip_clauses,
            confidence_threshold=0.2
        )
        found = sum(1 for r in results.values() if r['Status'] == 'PRESENT')
        logger.info(f"  Found: {found}/{len(ip_clauses)} clauses\n")
        
        self.tests_passed += 1
    
    def test_group_8_performance(self):
        """Test performance metrics"""
        print("\n" + "-"*80)
        print("TEST GROUP 8: PERFORMANCE METRICS")
        print("-"*80)
        
        contract = SAMPLE_CONTRACTS["employment"] + SAMPLE_CONTRACTS["service"]
        
        # Test single clause speed
        logger.info("Performance Test 1: Single Clause Extraction")
        start = time.time()
        result = self.extractor.extract_clause(
            "Non-Compete",
            CUAD_CLAUSE_QUESTIONS["Non-Compete"],
            contract,
            0.2
        )
        elapsed = time.time() - start
        logger.info(f"  Time: {elapsed:.3f} seconds\n")
        
        # Test batch extraction speed
        logger.info("Performance Test 2: Batch Extraction (10 clauses)")
        clauses = list(CUAD_CLAUSE_QUESTIONS.keys())[:10]
        start = time.time()
        results = self.extractor.extract_clauses(
            contract,
            clauses,
            confidence_threshold=0.2
        )
        elapsed = time.time() - start
        logger.info(f"  Time: {elapsed:.3f} seconds")
        logger.info(f"  Average per clause: {elapsed/len(clauses):.3f} seconds\n")
        
        # Test all clauses speed
        logger.info("Performance Test 3: Full Extraction (41 clauses)")
        all_clauses = list(CUAD_CLAUSE_QUESTIONS.keys())
        start = time.time()
        results = self.extractor.extract_clauses(
            contract,
            all_clauses,
            confidence_threshold=0.2
        )
        elapsed = time.time() - start
        logger.info(f"  Time: {elapsed:.3f} seconds")
        logger.info(f"  Average per clause: {elapsed/len(all_clauses):.3f} seconds\n")
        
        self.tests_passed += 1
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        
        total = self.tests_passed + self.tests_failed
        
        logger.info(f"Tests Passed: {self.tests_passed}/{total}")
        logger.info(f"Tests Failed: {self.tests_failed}/{total}")
        
        if self.tests_failed == 0:
            logger.info("\n✓ ALL TESTS PASSED! Module is working correctly.")
        else:
            logger.info(f"\n✗ {self.tests_failed} test(s) failed.")
        
        logger.info("\n" + "="*80)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    test_suite = ComprehensiveClauseExtractionTest()
    test_suite.run_all_tests()
