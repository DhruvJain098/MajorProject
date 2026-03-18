"""
LexAI — Clause Extraction Service
Async wrapper around the CUAD ClauseExtractor that:
  1. Lazily loads the model on first use (singleton)
  2. Extracts all 41 CUAD clause types from a document
  3. Stores results in MySQL `document_clauses` table
  4. Creates Supabase embeddings for PRESENT clauses (RAG enrichment)
"""

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# ── Singleton model holder ──
_extractor_instance = None
_extractor_lock = threading.Lock()


def _get_extractor():
    """Lazy-load the ClauseExtractor singleton (thread-safe)."""
    global _extractor_instance
    if _extractor_instance is None:
        with _extractor_lock:
            if _extractor_instance is None:
                logger.info("[CLAUSE] Loading ClauseExtractor model (first use)...")
                from clause_extraction import ClauseExtractor
                _extractor_instance = ClauseExtractor()
                logger.info("[CLAUSE] ✓ ClauseExtractor model loaded")
    return _extractor_instance


def run_clause_extraction(
    raw_text: str,
    doc_id: int,
    chat_id: int,
    user_id: int,
    confidence_threshold: float = 0.3,
):
    """
    Extract all CUAD clauses, store in MySQL, and enrich Supabase RAG.

    This function is designed to run in a background thread so the upload
    response returns immediately.
    """
    from clause_extraction import CUAD_CLAUSE_QUESTIONS
    from database import get_connection
    from rag import store_chunks_supabase

    try:
        logger.info(f"[CLAUSE] Starting extraction for doc #{doc_id}")

        extractor = _get_extractor()

        # Extract all 41 clause types
        all_clause_names = list(CUAD_CLAUSE_QUESTIONS.keys())
        results = extractor.extract_clauses(
            contract_text=raw_text,
            detected_clauses=all_clause_names,
            confidence_threshold=confidence_threshold,
            return_dict=True,
        )

        logger.info(f"[CLAUSE] Extracted {len(results)} clause types for doc #{doc_id}")

        # ── Store in MySQL ──
        conn = get_connection()
        cursor = conn.cursor()
        try:
            clause_chunks = []  # collect PRESENT clause texts for RAG

            for clause_name, data in results.items():
                cursor.execute(
                    """INSERT INTO document_clauses
                       (document_id, chat_id, user_id, clause_name, status, extracted_text, confidence)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (
                        doc_id,
                        chat_id,
                        user_id,
                        clause_name,
                        data["Status"],
                        data["Extracted Text"] if data["Status"] == "PRESENT" else None,
                        data["Confidence"],
                    ),
                )

                # Collect PRESENT clauses for RAG enrichment
                if data["Status"] == "PRESENT" and data["Extracted Text"]:
                    clause_chunks.append(
                        f"[Clause: {clause_name}] {data['Extracted Text']}"
                    )

            conn.commit()
            present_count = sum(
                1 for d in results.values() if d["Status"] == "PRESENT"
            )
            logger.info(
                f"[CLAUSE] Stored {len(results)} clauses ({present_count} PRESENT) "
                f"in MySQL for doc #{doc_id}"
            )

            # ── Enrich Supabase RAG with clause embeddings ──
            if clause_chunks:
                store_chunks_supabase(
                    clause_chunks,
                    f"clauses_doc{doc_id}",
                    chat_id,
                    user_id,
                )
                logger.info(
                    f"[CLAUSE] Stored {len(clause_chunks)} clause embeddings in Supabase"
                )

            # ── Add system message about clause extraction ──
            cursor.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
                (
                    chat_id,
                    "ai",
                    f"📋 Clause extraction complete — found {present_count} "
                    f"clause(s) across {len(results)} types analyzed. "
                    f"Switch to the Clauses tab to view details.",
                ),
            )
            conn.commit()

        except Exception as db_err:
            conn.rollback()
            logger.error(f"[CLAUSE] DB error for doc #{doc_id}: {db_err}")
            raise
        finally:
            cursor.close()
            conn.close()

        logger.info(f"[CLAUSE] ✓ Extraction complete for doc #{doc_id}")

    except Exception as e:
        logger.error(f"[CLAUSE] Extraction failed for doc #{doc_id}: {e}")
        # Store error message in chat
        try:
            from database import get_connection as gc
            conn2 = gc()
            cur2 = conn2.cursor()
            cur2.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
                (
                    chat_id,
                    "ai",
                    f"⚠️ Clause extraction failed: {str(e)}",
                ),
            )
            conn2.commit()
            cur2.close()
            conn2.close()
        except Exception:
            pass
