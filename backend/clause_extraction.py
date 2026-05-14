"""
CUAD Clause Extraction Module

This module provides clause extraction functionality using the Rakib/roberta-base-on-cuad
model from Hugging Face. It maps clause names to their corresponding CUAD questions and
extracts answer spans from contract text with confidence scoring.

Key Features:
- Maps all 41 CUAD clause types to their standard questions
- Uses HuggingFace QA pipeline for inference
- Handles confidence thresholding
- Cleans extracted text to remove artifacts
- CPU-friendly with error handling
"""

import logging
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, OSError):
    TORCH_AVAILABLE = False

from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering

# Logger — configured centrally by log_config.py
logger = logging.getLogger("CLAUSE.extraction")

# Model configuration
MODEL_NAME = "Rakib/roberta-base-on-cuad"
DEFAULT_CONFIDENCE_THRESHOLD = 0.3
MAX_ANSWER_LENGTH = 512  # Maximum characters for extracted answer


# ==============================================================================
# CUAD CLAUSE TO QUESTION MAPPING
# ==============================================================================

CUAD_CLAUSE_QUESTIONS = {
    "Affiliate License-Licensee": 'Highlight the parts (if any) of this contract related to "Affiliate License-Licensee" that should be reviewed by a lawyer. Details: Does the contract contain a license grant to a licensee (incl. sublicensor) and the affiliates of such licensee/sublicensor?',
    
    "Affiliate License-Licensor": 'Highlight the parts (if any) of this contract related to "Affiliate License-Licensor" that should be reviewed by a lawyer. Details: Does the contract contain a license grant by affiliates of the licensor or that includes intellectual property of affiliates of the licensor?',
    
    "Agreement Date": 'Highlight the parts (if any) of this contract related to "Agreement Date" that should be reviewed by a lawyer. Details: The date of the contract',
    
    "Anti-Assignment": 'Highlight the parts (if any) of this contract related to "Anti-Assignment" that should be reviewed by a lawyer. Details: Is consent or notice required of a party if the contract is assigned to a third party?',
    
    "Audit Rights": 'Highlight the parts (if any) of this contract related to "Audit Rights" that should be reviewed by a lawyer. Details: Does a party have the right to audit the books, records, or physical locations of the counterparty to ensure compliance with the contract?',
    
    "Cap On Liability": 'Highlight the parts (if any) of this contract related to "Cap On Liability" that should be reviewed by a lawyer. Details: Does the contract include a cap on liability upon the breach of a party\'s obligation? This includes time limitation for the counterparty to bring claims or maximum amount for recovery.',
    
    "Change Of Control": 'Highlight the parts (if any) of this contract related to "Change Of Control" that should be reviewed by a lawyer. Details: Does one party have the right to terminate or is consent or notice required of the counterparty if such party undergoes a change of control, such as a merger, stock sale, transfer of all or substantially all of its assets or business, or assignment by operation of law?',
    
    "Competitive Restriction Exception": 'Highlight the parts (if any) of this contract related to "Competitive Restriction Exception" that should be reviewed by a lawyer. Details: This category includes the exceptions or carveouts to Non-Compete, Exclusivity and No-Solicit of Customers above.',
    
    "Covenant Not To Sue": 'Highlight the parts (if any) of this contract related to "Covenant Not To Sue" that should be reviewed by a lawyer. Details: Is a party restricted from contesting the validity of the counterparty\'s ownership of intellectual property or otherwise bringing a claim against the counterparty for matters unrelated to the contract?',
    
    "Document Name": 'Highlight the parts (if any) of this contract related to "Document Name" that should be reviewed by a lawyer. Details: The name of the contract',
    
    "Effective Date": 'Highlight the parts (if any) of this contract related to "Effective Date" that should be reviewed by a lawyer. Details: The date when the contract is effective',
    
    "Exclusivity": 'Highlight the parts (if any) of this contract related to "Exclusivity" that should be reviewed by a lawyer. Details: Is there an exclusive dealing commitment with the counterparty? This includes a commitment to procure all "requirements" from one party of certain technology, goods, or services or a prohibition on licensing or selling technology, goods or services to third parties, or a prohibition on collaborating or working with other parties), whether during the contract or after the contract ends (or both).',
    
    "Expiration Date": 'Highlight the parts (if any) of this contract related to "Expiration Date" that should be reviewed by a lawyer. Details: On what date will the contract\'s initial term expire?',
    
    "Governing Law": 'Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed by a lawyer. Details: Which state/country\'s law governs the interpretation of the contract?',
    
    "Insurance": 'Highlight the parts (if any) of this contract related to "Insurance" that should be reviewed by a lawyer. Details: Is there a requirement for insurance that must be maintained by one party for the benefit of the counterparty?',
    
    "Ip Ownership Assignment": 'Highlight the parts (if any) of this contract related to "Ip Ownership Assignment" that should be reviewed by a lawyer. Details: Does intellectual property created by one party become the property of the counterparty, either per the terms of the contract or upon the occurrence of certain events?',
    
    "Irrevocable Or Perpetual License": 'Highlight the parts (if any) of this contract related to "Irrevocable Or Perpetual License" that should be reviewed by a lawyer. Details: Does the contract contain a license grant that is irrevocable or perpetual?',
    
    "Joint Ip Ownership": 'Highlight the parts (if any) of this contract related to "Joint Ip Ownership" that should be reviewed by a lawyer. Details: Is there any clause providing for joint or shared ownership of intellectual property between the parties to the contract?',
    
    "License Grant": 'Highlight the parts (if any) of this contract related to "License Grant" that should be reviewed by a lawyer. Details: Does the contract contain a license granted by one party to its counterparty?',
    
    "Liquidated Damages": 'Highlight the parts (if any) of this contract related to "Liquidated Damages" that should be reviewed by a lawyer. Details: Does the contract contain a clause that would award either party liquidated damages for breach or a fee upon the termination of a contract (termination fee)?',
    
    "Minimum Commitment": 'Highlight the parts (if any) of this contract related to "Minimum Commitment" that should be reviewed by a lawyer. Details: Is there a minimum order size or minimum amount or units per-time period that one party must buy from the counterparty under the contract?',
    
    "Most Favored Nation": 'Highlight the parts (if any) of this contract related to "Most Favored Nation" that should be reviewed by a lawyer. Details: Is there a clause that if a third party gets better terms on the licensing or sale of technology/goods/services described in the contract, the buyer of such technology/goods/services under the contract shall be entitled to those better terms?',
    
    "No-Solicit Of Customers": 'Highlight the parts (if any) of this contract related to "No-Solicit Of Customers" that should be reviewed by a lawyer. Details: Is a party restricted from contracting or soliciting customers or partners of the counterparty, whether during the contract or after the contract ends (or both)?',
    
    "No-Solicit Of Employees": 'Highlight the parts (if any) of this contract related to "No-Solicit Of Employees" that should be reviewed by a lawyer. Details: Is there a restriction on a party\'s soliciting or hiring employees and/or contractors from the counterparty, whether during the contract or after the contract ends (or both)?',
    
    "Non-Compete": 'Highlight the parts (if any) of this contract related to "Non-Compete" that should be reviewed by a lawyer. Details: Is there a restriction on the ability of a party to compete with the counterparty or operate in a certain geography or business or technology sector?',
    
    "Non-Disparagement": 'Highlight the parts (if any) of this contract related to "Non-Disparagement" that should be reviewed by a lawyer. Details: Is there a requirement on a party not to disparage the counterparty?',
    
    "Non-Transferable License": 'Highlight the parts (if any) of this contract related to "Non-Transferable License" that should be reviewed by a lawyer. Details: Does the contract limit the ability of a party to transfer the license being granted to a third party?',
    
    "Notice Period To Terminate Renewal": 'Highlight the parts (if any) of this contract related to "Notice Period To Terminate Renewal" that should be reviewed by a lawyer. Details: What is the notice period required to terminate renewal?',
    
    "Parties": 'Highlight the parts (if any) of this contract related to "Parties" that should be reviewed by a lawyer. Details: The two or more parties who signed the contract',
    
    "Post-Termination Services": 'Highlight the parts (if any) of this contract related to "Post-Termination Services" that should be reviewed by a lawyer. Details: Is a party subject to obligations after the termination or expiration of a contract, including any post-termination transition, payment, transfer of IP, wind-down, last-buy, or similar commitments?',
    
    "Price Restrictions": 'Highlight the parts (if any) of this contract related to "Price Restrictions" that should be reviewed by a lawyer. Details: Is there a restriction on the ability of a party to raise or reduce prices of technology, goods, or services provided?',
    
    "Renewal Term": 'Highlight the parts (if any) of this contract related to "Renewal Term" that should be reviewed by a lawyer. Details: What is the duration of the renewal term?',
    
    "Royalty": 'Highlight the parts (if any) of this contract related to "Royalty" that should be reviewed by a lawyer. Details: Is one party obligated to pay the counterparty a royalty or other payment contingent on the revenues or profits from technology, goods, or services?',
    
    "Sanctions": 'Highlight the parts (if any) of this contract related to "Sanctions" that should be reviewed by a lawyer. Details: Is a party obligated to comply with export control, sanctions or other regulatory restrictions to the Internet, technology, goods or services?',
    
    "Source Code Escrow": 'Highlight the parts (if any) of this contract related to "Source Code Escrow" that should be reviewed by a lawyer. Details: Is one party required to deposit its source code into escrow with a third party, which can be released to the counterparty upon the occurrence of certain events (bankruptcy, insolvency, etc.)?',
    
    "Termination For Convenience": 'Highlight the parts (if any) of this contract related to "Termination For Convenience" that should be reviewed by a lawyer. Details: Can a party terminate this contract without cause (solely by giving a notice and allowing a waiting period to expire)?',
    
    "Third Party Beneficiary": 'Highlight the parts (if any) of this contract related to "Third Party Beneficiary" that should be reviewed by a lawyer. Details: Is there a non-contracting party who is a beneficiary to some or all of the clauses in the contract and therefore can enforce its rights against a contracting party?',
    
    "Uncapped Liability": 'Highlight the parts (if any) of this contract related to "Uncapped Liability" that should be reviewed by a lawyer. Details: Is a party\'s liability uncapped upon the breach of its obligation in the contract? This also includes uncap liability for a particular type of breach such as IP infringement or breach of confidentiality obligation.',
    
    "Unlimited/All-You-Can-Eat-License": 'Highlight the parts (if any) of this contract related to "Unlimited/All-You-Can-Eat-License" that should be reviewed by a lawyer. Details: Is there a clause granting one party an "enterprise," "all you can eat" or unlimited usage license?',
    
    "Volume Restriction": 'Highlight the parts (if any) of this contract related to "Volume Restriction" that should be reviewed by a lawyer. Details: Is there a fee increase or consent requirement, etc. if one party\'s use of the product/services exceeds certain threshold?',
    
    "Warranty Duration": 'Highlight the parts (if any) of this contract related to "Warranty Duration" that should be reviewed by a lawyer. Details: What is the duration of any warranty against defects or errors in technology, products, or services provided under the contract?',
}


# ==============================================================================
# DATA CLASSES
# ==============================================================================

@dataclass
class ClauseExtractionResult:
    """Result of clause extraction for a single clause"""
    clause_name: str
    status: str  # "PRESENT" or "NOT PRESENT"
    extracted_text: str  # Empty string if NOT PRESENT
    confidence: float  # Confidence score 0.0-1.0
    
    def to_dict(self) -> Dict:
        """Convert result to dictionary format"""
        return {
            "Clause Name": self.clause_name,
            "Status": self.status,
            "Extracted Text": self.extracted_text,
            "Confidence": round(self.confidence, 4)
        }
    
    def __str__(self) -> str:
        """Pretty print the result"""
        return f"""
{self.clause_name}:
  {self.status}
  Extracted Text: "{self.extracted_text}"
  Confidence: {self.confidence:.4f}
"""


# ==============================================================================
# TEXT CLEANING UTILITIES
# ==============================================================================

def clean_extracted_text(text: str) -> str:
    """
    Clean extracted text by removing artifacts and normalizing whitespace.
    
    Args:
        text: Raw extracted text from QA model
        
    Returns:
        Cleaned text with normalized whitespace and removed artifacts
    """
    if not text:
        return ""
    
    # Remove special tokens that might leak from tokenizer
    text = re.sub(r'\[CLS\]|\[SEP\]|\[PAD\]|\[UNK\]', '', text)
    
    # Normalize whitespace (multiple spaces to single space)
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    # Limit length to prevent overly long extractions
    if len(text) > MAX_ANSWER_LENGTH:
        text = text[:MAX_ANSWER_LENGTH].rsplit(' ', 1)[0] + "..."
    
    return text


def is_empty_answer(text: str) -> bool:
    """
    Determine if extracted text represents an empty or meaningless answer.
    
    Args:
        text: Text to evaluate
        
    Returns:
        True if text is empty or just punctuation/whitespace
    """
    cleaned = text.strip()
    return not cleaned or cleaned in [".", ",", "!", "?", ";", ":", "-", ""]


# ==============================================================================
# CLAUSE EXTRACTION ENGINE
# ==============================================================================

class ClauseExtractor:
    """
    Main class for clause extraction using the CUAD model.
    
    This class initializes the QA model once and reuses it for extracting
    multiple clauses to improve performance.
    """
    
    def __init__(self, model_name: str = MODEL_NAME, device: Optional[str] = None):
        """
        Initialize the clause extractor with the CUAD model.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to use ('cpu', 'cuda', or None for auto-detection)
        """
        logger.info(f"Initializing ClauseExtractor with model: {model_name}")
        
        # Auto-detect device if not specified
        if device is None:
            device = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        
        self.device = device
        logger.info(f"Using device: {device}")
        
        try:
            # Initialize the QA pipeline with top_k=1 for single best answer
            self.qa_pipeline = pipeline(
                "question-answering",
                model=model_name,
                tokenizer=model_name,
                device=1 if device == "cuda" else -1,  # -1 for CPU, 1 for first GPU
                return_tensors=False
            )
            logger.info("[OK] QA pipeline initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize QA pipeline: {e}")
            raise
    
    def extract_clause(
        self,
        clause_name: str,
        question: str,
        context: str,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    ) -> ClauseExtractionResult:
        """
        Extract a single clause from contract text.
        
        Args:
            clause_name: Name of the clause (e.g., "Non-Compete")
            question: CUAD question for this clause
            context: Contract text to search in
            confidence_threshold: Minimum confidence score (0.0-1.0)
            
        Returns:
            ClauseExtractionResult with extraction status and details
        """
        if not context or not context.strip():
            logger.warning(f"Empty context provided for clause: {clause_name}")
            return ClauseExtractionResult(
                clause_name=clause_name,
                status="NOT PRESENT",
                extracted_text="",
                confidence=0.0
            )
        
        try:
            # Run QA model with top_k=1 to get single best answer
            result = self.qa_pipeline(
                question=question,
                context=context,
                top_k=1  # Only get the best answer
            )
            
            if not result:
                return ClauseExtractionResult(
                    clause_name=clause_name,
                    status="NOT PRESENT",
                    extracted_text="",
                    confidence=0.0
                )
            
            # Extract the top result
            answer_data = result[0] if isinstance(result, list) else result
            answer_text = answer_data.get("answer", "").strip()
            confidence = float(answer_data.get("score", 0.0))
            
            # Clean the extracted text
            cleaned_answer = clean_extracted_text(answer_text)
            
            # Determine if answer is valid based on confidence and content
            if confidence < confidence_threshold or is_empty_answer(cleaned_answer):
                return ClauseExtractionResult(
                    clause_name=clause_name,
                    status="NOT PRESENT",
                    extracted_text="",
                    confidence=confidence
                )
            
            return ClauseExtractionResult(
                clause_name=clause_name,
                status="PRESENT",
                extracted_text=cleaned_answer,
                confidence=confidence
            )
        
        except Exception as e:
            logger.error(f"Error extracting clause '{clause_name}': {e}")
            return ClauseExtractionResult(
                clause_name=clause_name,
                status="NOT PRESENT",
                extracted_text="",
                confidence=0.0
            )
    
    def extract_clauses(
        self,
        contract_text: str,
        detected_clauses: List[str],
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        return_dict: bool = True
    ) -> Dict or List[ClauseExtractionResult]:
        """
        Extract multiple clauses from contract text.
        
        This is the main entry point for clause extraction. Given a list of
        clause names that have been detected as present, this method will
        extract the actual text spans for each clause.
        
        Args:
            contract_text: Raw contract text to extract from
            detected_clauses: List of clause names that were detected as present
                             (e.g., ["Non-Compete", "Confidentiality"])
            confidence_threshold: Minimum confidence score for accepting extractions
            return_dict: If True, return dict with clause names as keys;
                        if False, return list of ClauseExtractionResult objects
                        
        Returns:
            Dict mapping clause names to extraction results, or
            List of ClauseExtractionResult objects
            
        Example:
            >>> extractor = ClauseExtractor()
            >>> contract = load_contract_text()
            >>> detected = ["Non-Compete", "Confidentiality"]
            >>> results = extractor.extract_clauses(contract, detected)
            >>> for clause, data in results.items():
            ...     print(f"{clause}: {data['Status']}")
        """
        import time
        total = len(detected_clauses)
        logger.info(f"Extracting {total} clauses from contract ({len(contract_text):,} chars)")
        
        # Validate inputs
        if not contract_text or not contract_text.strip():
            logger.warning("Empty contract text provided")
            return {} if return_dict else []
        
        if not detected_clauses:
            logger.warning("No clauses to extract")
            return {} if return_dict else []
        
        results = []
        t_total = time.perf_counter()
        
        # Process each detected clause
        for idx, clause_name in enumerate(detected_clauses, 1):
            if clause_name not in CUAD_CLAUSE_QUESTIONS:
                logger.warning(f"[{idx}/{total}] Unknown clause type: {clause_name}")
                continue
            
            question = CUAD_CLAUSE_QUESTIONS[clause_name]
            
            t0 = time.perf_counter()
            
            # Extract the clause
            result = self.extract_clause(
                clause_name=clause_name,
                question=question,
                context=contract_text,
                confidence_threshold=confidence_threshold
            )
            
            elapsed = time.perf_counter() - t0
            status_icon = "+" if result.status == "PRESENT" else "-"
            logger.info(
                f"  [{idx}/{total}] {status_icon} {clause_name}: "
                f"{result.status} (conf={result.confidence:.4f}, {elapsed:.2f}s)"
            )
            
            results.append(result)
        
        total_time = time.perf_counter() - t_total
        present = sum(1 for r in results if r.status == 'PRESENT')
        logger.info(
            f"[OK] Extraction complete: {present}/{len(results)} clauses PRESENT "
            f"(total: {total_time:.1f}s, avg: {total_time/max(len(results),1):.2f}s/clause)"
        )
        
        # Convert to desired output format
        if return_dict:
            return {result.clause_name: result.to_dict() for result in results}
        else:
            return results
    
    def get_supported_clauses(self) -> List[str]:
        """Get list of all supported CUAD clause types"""
        return sorted(list(CUAD_CLAUSE_QUESTIONS.keys()))


# ==============================================================================
# CONVENIENCE FUNCTION
# ==============================================================================

def extract_clauses(
    contract_text: str,
    detected_clauses: List[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    model_name: str = MODEL_NAME
) -> Dict:
    """
    Convenience function to extract clauses from contract text.
    
    This is a simple wrapper around ClauseExtractor for one-off extractions.
    For processing multiple contracts, initialize ClauseExtractor once
    and reuse it for better performance.
    
    Args:
        contract_text: Raw contract text
        detected_clauses: List of clause names to extract
        confidence_threshold: Minimum confidence score
        model_name: HuggingFace model identifier
        
    Returns:
        Dictionary with clause names as keys and extraction results as values
        
    Example:
        >>> contract = load_contract_text()
        >>> detected = ["Non-Compete", "Confidentiality", "IP Ownership Assignment"]
        >>> results = extract_clauses(contract, detected)
        >>> for clause, data in results.items():
        ...     if data['Status'] == 'PRESENT':
        ...         print(f"{clause}: {data['Extracted Text']}")
    """
    extractor = ClauseExtractor(model_name=model_name)
    return extractor.extract_clauses(
        contract_text=contract_text,
        detected_clauses=detected_clauses,
        confidence_threshold=confidence_threshold,
        return_dict=True
    )
