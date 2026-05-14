"""
LexAI — Clause Extraction Service
Async wrapper around the CUAD ClauseExtractor that:
  1. Lazily loads the model on first use (singleton)
  2. Extracts all 41 CUAD clause types from a document
  3. Stores results in MySQL `document_clauses` table
  4. Creates Supabase embeddings for PRESENT clauses (RAG enrichment)
"""

import logging
import time
import threading
from typing import Optional

logger = logging.getLogger("CLAUSE")

# ── Singleton model holder ──
_extractor_instance = None
_extractor_lock = threading.Lock()


def _get_extractor():
    """Lazy-load the ClauseExtractor singleton (thread-safe)."""
    global _extractor_instance
    if _extractor_instance is None:
        with _extractor_lock:
            if _extractor_instance is None:
                logger.info("Loading ClauseExtractor model (first use)...")
                t0 = time.perf_counter()
                from clause_extraction import ClauseExtractor
                _extractor_instance = ClauseExtractor()
                elapsed = time.perf_counter() - t0
                logger.info(f"[OK] ClauseExtractor model loaded in {elapsed:.1f}s")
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

    t_start = time.perf_counter()

    try:
        logger.info(
            f"Starting extraction for doc #{doc_id} "
            f"(chat={chat_id}, user={user_id}, text={len(raw_text):,} chars)"
        )

        extractor = _get_extractor()

        # Extract all 41 clause types
        all_clause_names = list(CUAD_CLAUSE_QUESTIONS.keys())
        total_clauses = len(all_clause_names)
        logger.info(f"Extracting {total_clauses} clause types from doc #{doc_id}")

        t_extract = time.perf_counter()
        results = extractor.extract_clauses(
            contract_text=raw_text,
            detected_clauses=all_clause_names,
            confidence_threshold=confidence_threshold,
            return_dict=True,
        )
        extract_time = time.perf_counter() - t_extract

        present_count = sum(1 for d in results.values() if d["Status"] == "PRESENT")
        logger.info(
            f"Extraction complete for doc #{doc_id}: "
            f"{present_count}/{len(results)} clauses PRESENT ({extract_time:.1f}s)"
        )

        # Log each PRESENT clause
        for clause_name, data in results.items():
            if data["Status"] == "PRESENT":
                logger.info(
                    f"  [+] {clause_name}: confidence={data['Confidence']:.4f}, "
                    f"text={data['Extracted Text'][:100]}..."
                )

        # ── Store in MySQL ──
        t_db = time.perf_counter()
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
            db_time = time.perf_counter() - t_db
            logger.info(
                f"Stored {len(results)} clauses in MySQL for doc #{doc_id} ({db_time:.2f}s)"
            )

            # ── Enrich Supabase RAG with clause embeddings ──
            if clause_chunks:
                t_rag = time.perf_counter()
                store_chunks_supabase(
                    clause_chunks,
                    f"clauses_doc{doc_id}",
                    chat_id,
                    user_id,
                )
                rag_time = time.perf_counter() - t_rag
                logger.info(
                    f"Stored {len(clause_chunks)} clause embeddings in Supabase ({rag_time:.2f}s)"
                )
            else:
                logger.info("No PRESENT clauses to store in Supabase RAG")

            # ── Add system message about clause extraction ──
            cursor.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
                (
                    chat_id,
                    "ai",
                    f"[INFO] Clause extraction complete -- found {present_count} "
                    f"clause(s) across {len(results)} types analyzed. "
                    f"Switch to the Clauses tab to view details.",
                ),
            )
            conn.commit()

        except Exception as db_err:
            conn.rollback()
            logger.error(f"DB error for doc #{doc_id}: {db_err}", exc_info=True)
            raise
        finally:
            cursor.close()
            conn.close()

        total_time = time.perf_counter() - t_start
        logger.info(
            f"[OK] Clause extraction pipeline complete for doc #{doc_id} -- "
            f"{present_count} PRESENT, total time: {total_time:.1f}s "
            f"(extract={extract_time:.1f}s, db={db_time:.2f}s)"
        )

    except Exception as e:
        total_time = time.perf_counter() - t_start
        logger.error(
            f"Extraction FAILED for doc #{doc_id} after {total_time:.1f}s: {e}",
            exc_info=True,
        )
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
            logger.error("Failed to store error message in chat", exc_info=True)
