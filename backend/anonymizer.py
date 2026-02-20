import re
import sys
from typing import Dict, List, Optional
from dataclasses import dataclass
from transformers import pipeline

from entity_rules import (
    ENTITY_TYPE_MAP,
    LEGAL_TERM_BLOCKLIST,
    ROLE_TERMS,
    DEFINED_TERM_PATTERN,
    EMAIL_REGEX,
    PHONE_REGEX,
    QUANTITY_UNITS,
    REGULATOR_KEYWORDS,
    looks_like_real_org
)

@dataclass
class EntitySpan:
    start: int
    end: int
    label: str
    text: str
    score: float

class AnonymizationContext:
    """
    Shared state across documents for indexed consistency.
    """
    def __init__(self):
        self.entity_map: Dict[str, str] = {}
        self.type_counters: Dict[str, int] = {}

    def get_placeholder(self, label: str, key: str) -> str:
        if key not in self.entity_map:
            idx = self.type_counters.get(label, 0) + 1
            self.type_counters[label] = idx
            self.entity_map[key] = f"[{label}_{idx}]"
        return self.entity_map[key]

class LegalDocumentAnonymizer:
    # Shared model instance to avoid reloading heavy Transformer models
    _model_pipeline = None

    def __init__(self, context: AnonymizationContext, debug: bool = False, model_name: str = "easwar03/legal-bert-base-NER", threshold: float = 0.85):
        self.context = context
        self.debug = debug
        self.threshold = threshold
        
        # Singleton pattern for the Transformer pipeline
        if LegalDocumentAnonymizer._model_pipeline is None:
            if self.debug:
                print(f"DEBUG: Initializing shared Transformer pipeline {model_name}...", file=sys.stderr)
            try:
                # aggregation_strategy="simple" merges B- and I- tags into words
                LegalDocumentAnonymizer._model_pipeline = pipeline(
                    "ner", 
                    model=model_name, 
                    tokenizer=model_name,
                    aggregation_strategy="simple"
                )
            except Exception as e:
                # Fallback or informative error
                raise RuntimeError(f"Failed to load Legal Transformer model {model_name}: {str(e)}") from e
        
        self.ner_pipeline = LegalDocumentAnonymizer._model_pipeline

    def anonymize(self, text: str) -> str:
        if not text:
            return text

        # Step 0: Identify Protected Spans (Defined Terms in quotes)
        # We find these first to ensure they aren't 'eaten' by the NER replacements
        protected_ranges = [(m.start(), m.end()) for m in DEFINED_TERM_PATTERN.finditer(text)]

        # Step 1: Run Transformer NER
        # Pipeline returns a list of entities with score, word, start, end
        results = self.ner_pipeline(text)
        
        spans: List[EntitySpan] = []

        for res in results:
            # Confidence thresholding (Reject weak hits)
            if res['score'] < self.threshold:
                if self.debug:
                    print(f"DEBUG: Skipping low-confidence hit '{res['word']}' ({res['score']:.2f})", file=sys.stderr)
                continue

            # Map Model Labels (PER, ORG, LOC) to Internal Labels
            raw_label = res['entity_group']
            label = self._map_label(raw_label)
            if not label:
                continue

            ent_text = res['word']
            start = res['start']
            end = res['end']

            # 🛑 Protection Check: Skip if entity overlaps with a quoted defined term
            if any(self._overlaps((start, end), pr) for pr in protected_ranges):
                if self.debug:
                    print(f"DEBUG: Skipping protected defined term '{ent_text}'", file=sys.stderr)
                continue

            text_lower = ent_text.lower()

            # 🛑 Legal-Semantic Filtering (False Positive suppression)
            if label == "ORG":
                # Filter out legal artifacts, tariff names, and roles
                if any(term in text_lower for term in LEGAL_TERM_BLOCKLIST) or text_lower in ROLE_TERMS:
                    if self.debug:
                        print(f"DEBUG: Filtering out legal artifact/role '{ent_text}'", file=sys.stderr)
                    continue
                # Real Company Heuristic (Requires suffix like Inc, LLC, LP)
                if not looks_like_real_org(ent_text):
                    if self.debug:
                        print(f"DEBUG: Filtering out non-company ORG '{ent_text}'", file=sys.stderr)
                    continue

            # Regulator Detection (Downgrade ORG/MISC if keywords match)
            if any(kw in text_lower for kw in REGULATOR_KEYWORDS):
                label = "REGULATOR"

            # MONEY vs QUANTITY disambiguation
            if label == "AMOUNT" and QUANTITY_UNITS.search(ent_text):
                label = "QUANTITY"

            spans.append(EntitySpan(
                start=start,
                end=end,
                label=label,
                text=ent_text,
                score=res['score']
            ))

        # Re-apply replacements with consistency mapping
        return self._replace(text, spans)

    def _map_label(self, raw_label: str) -> str:
        # standard mapping for BERT-based NER
        mapping = {
            "PER": "PERSON",
            "ORG": "ORG",
            "LOC": "LOCATION",
            "MISC": "MISC"
        }
        return mapping.get(raw_label, raw_label)

    def _replace(self, text: str, spans: List[EntitySpan]) -> str:
        # Include Regex-based hits for Email/Phone which BERT models often miss
        final_spans = spans.copy()
        for m in EMAIL_REGEX.finditer(text):
            final_spans.append(EntitySpan(m.start(), m.end(), "EMAIL", m.group(), 1.0))
        for m in PHONE_REGEX.finditer(text):
            final_spans.append(EntitySpan(m.start(), m.end(), "PHONE", m.group(), 1.0))

        replacements = []
        for span in sorted(final_spans, key=lambda s: s.start):
            clean = span.text.strip()
            # Consistent mapping key
            mapping_key = re.sub(r"'s\b", "", clean)
            mapping_key = "".join(c for c in mapping_key if c.isalnum()).lower()
            if not mapping_key: continue

            # Dates are unique instances, ORGs/PERSONS are consistent
            if span.label == "DATE":
                key = f"DATE::{span.start}"
            else:
                key = f"{span.label}::{mapping_key}"

            placeholder = self.context.get_placeholder(span.label, key)
            
            if self.debug:
                print(f"DEBUG: Replacing '{span.text}' ({span.label}) -> {placeholder}", file=sys.stderr)
            
            replacements.append((span.start, span.end, placeholder))

        # Filter overlaps (longer matches win)
        replacements = self._filter_overlaps(replacements)

        # Apply replacements in reverse order
        for start, end, ph in sorted(replacements, key=lambda x: x[0], reverse=True):
            text = text[:start] + ph + text[end:]

        return text

    @staticmethod
    def _overlaps(a, b):
        return a[0] < b[1] and b[0] < a[1]

    @staticmethod
    def _filter_overlaps(repls: List[tuple]) -> List[tuple]:
        if not repls: return []
        sorted_repls = sorted(repls, key=lambda x: (x[0], -(x[1]-x[0])))
        filtered = []
        last_end = -1
        for start, end, ph in sorted_repls:
            if start >= last_end:
                filtered.append((start, end, ph))
                last_end = end
        return filtered
