import re

# Entity mapping from spaCy → internal labels
ENTITY_TYPE_MAP = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "DATE": "DATE",
    "MONEY": "AMOUNT",
    "QUANTITY": "QUANTITY",
}

# 1. LEGAL TERM BLOCKLIST (Terms that must NEVER be anonymized)
LEGAL_TERM_BLOCKLIST = {
    "project",
    "service agreement",
    "service agreements",
    "rate schedule",
    "tariff",
    "gas tariff",
    "ft-1",
    "mdq",
    "capital costs",
    "reservation rate",
    "negotiated rate",
    "zones",
    "interconnection facilities",
    "letter of credit",
    "guaranty",
    "primary term",
    "receipt point",
    "delivery point",
    "mmbtu",
}

# 2. ORG SUFFIXES (Heuristic for real companies)
ORG_SUFFIXES = (
    "inc", "corp", "corporation", "llc", "l.l.c",
    "lp", "l.p", "ltd", "limited", "plc",
    "company", "co."
)

# 3. ROLE TERMS (Common legal personas)
ROLE_TERMS = {"pipeline", "customer", "party", "parties"}

# 4. DEFINED TERMS PATTERN (Quotes used in contracts)
DEFINED_TERM_PATTERN = re.compile(r'[“"][^”"]+[”"]')

# Regex for common PII
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_REGEX = re.compile(r"\+?\d[\d\s\-()]{7,}")

# Regulator detection (Keywords for internal mapping)
REGULATOR_KEYWORDS = {
    "commission", "authority", "agency",
    "department", "board", "council"
}

# Quantity units (for MONEY disambiguation)
QUANTITY_UNITS = re.compile(
    r"\b(dth|dekatherm|mmbtu|per\s+day|per\s+month)\b",
    re.IGNORECASE
)

def looks_like_real_org(text: str) -> bool:
    t = text.lower()
    # Check for direct matches in blocklist/roles first
    if t in ROLE_TERMS or any(term in t for term in LEGAL_TERM_BLOCKLIST):
        return False
    # Check for company suffixes
    return any(suffix in t for suffix in ORG_SUFFIXES)
