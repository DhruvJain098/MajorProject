"""
LexAI — RAG Pipeline
Text extraction, sentence-aware chunking, Supabase pgvector retrieval,
cross-encoder re-ranking, and Ollama LLM generation.
"""

import os
import time
import logging
import requests
import numpy as np
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

logger = logging.getLogger("RAG")

# ── Configuration ──
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
TABLE_NAME = "rag_chunks"

# Initialize Supabase client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ── Load SentenceTransformer embedder (bi-encoder) ──
try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDINGS_AVAILABLE = True
    logger.info("SentenceTransformer loaded (all-MiniLM-L6-v2)")
except Exception as e:
    logger.error(f"SentenceTransformer unavailable: {e}")
    EMBEDDINGS_AVAILABLE = False
    embedder = None

# ── Load cross-encoder re-ranker ──
try:
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    RERANKER_AVAILABLE = True
    logger.info("CrossEncoder re-ranker loaded (ms-marco-MiniLM-L-6-v2)")
except Exception as e:
    logger.warning(f"CrossEncoder re-ranker unavailable (will skip re-ranking): {e}")
    RERANKER_AVAILABLE = False
    reranker = None

# ── Load NLTK sentence tokenizer ──
try:
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        logger.info("Downloading NLTK punkt_tab tokenizer...")
        nltk.download("punkt_tab", quiet=True)
    NLTK_AVAILABLE = True
    logger.info("NLTK sentence tokenizer ready")
except Exception as e:
    logger.warning(f"NLTK unavailable (will use character-based chunking): {e}")
    NLTK_AVAILABLE = False


# ═══════════════════════════════════════════════════════
#  TEXT EXTRACTION
# ═══════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    """Extract text from PDF, DOCX, or TXT file."""
    t0 = time.perf_counter()
    ext = os.path.splitext(file_path)[1].lower()
    logger.info(f"Extracting text from {os.path.basename(file_path)} (type: {ext})")

    if ext == ".pdf":
        text = _extract_pdf(file_path)
    elif ext == ".docx":
        text = _extract_docx(file_path)
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    elapsed = time.perf_counter() - t0
    logger.info(f"Extracted {len(text):,} chars in {elapsed:.2f}s")
    return text


def _extract_pdf(file_path: str) -> str:
    import pdfplumber
    pages = []
    with pdfplumber.open(file_path) as pdf:
        logger.debug(f"PDF has {len(pdf.pages)} pages")
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append(text)
                logger.debug(f"  Page {i+1}: {len(text)} chars")
    return "\n\n".join(pages)


def _extract_docx(file_path: str) -> str:
    from docx import Document
    doc = Document(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    logger.debug(f"DOCX has {len(paragraphs)} non-empty paragraphs")
    return "\n\n".join(paragraphs)


# ═══════════════════════════════════════════════════════
#  CHUNKING — Sentence-Aware
# ═══════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split text into overlapping chunks using sentence boundaries.
    Falls back to character-based splitting if NLTK is unavailable.
    """
    if not text or not text.strip():
        logger.warning("Empty text provided for chunking")
        return []

    t0 = time.perf_counter()

    if NLTK_AVAILABLE:
        chunks = _chunk_by_sentences(text, chunk_size, overlap)
        method = "sentence-aware"
    else:
        chunks = _chunk_by_characters(text, chunk_size, overlap)
        method = "character-based"

    elapsed = time.perf_counter() - t0
    avg_len = sum(len(c) for c in chunks) / max(len(chunks), 1)
    logger.info(
        f"Chunked {len(text):,} chars -> {len(chunks)} chunks "
        f"(avg {avg_len:.0f} chars, method={method}, {elapsed:.3f}s)"
    )
    return chunks


def _chunk_by_sentences(text: str, chunk_size: int, overlap: int) -> list:
    """Group sentences into ~chunk_size windows with overlap."""
    sentences = nltk.sent_tokenize(text)
    logger.debug(f"Split into {len(sentences)} sentences")

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # If adding this sentence would exceed chunk_size and we have content,
        # finalize the current chunk
        if current_length + len(sentence) > chunk_size and current_chunk:
            chunk_text_str = " ".join(current_chunk).strip()
            if chunk_text_str:
                chunks.append(chunk_text_str)

            # Keep trailing sentences as overlap for the next chunk
            overlap_chunk = []
            overlap_length = 0
            for s in reversed(current_chunk):
                if overlap_length + len(s) > overlap:
                    break
                overlap_chunk.insert(0, s)
                overlap_length += len(s)

            current_chunk = overlap_chunk
            current_length = overlap_length

        current_chunk.append(sentence)
        current_length += len(sentence)

    # Don't forget the last chunk
    if current_chunk:
        chunk_text_str = " ".join(current_chunk).strip()
        if chunk_text_str:
            chunks.append(chunk_text_str)

    return chunks


def _chunk_by_characters(text: str, chunk_size: int, overlap: int) -> list:
    """Fallback: simple sliding window chunking."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ═══════════════════════════════════════════════════════
#  SUPABASE STORAGE  (embeddings + chunks)
# ═══════════════════════════════════════════════════════

def _chat_doc_prefix(chat_id: int) -> str:
    """Generate a document_name prefix to associate chunks with a chat."""
    return f"chat_{chat_id}_"


def store_chunks_supabase(chunks: list, doc_name: str, chat_id: int, user_id: int):
    """Store text chunks with embeddings in Supabase rag_chunks table."""
    if not chunks:
        logger.warning("No chunks to store")
        return

    t0 = time.perf_counter()

    # Tag document_name with chat_id for filtering
    tagged_name = f"{_chat_doc_prefix(chat_id)}{doc_name}"

    # Generate embeddings
    if EMBEDDINGS_AVAILABLE:
        t_embed = time.perf_counter()
        embeddings = embedder.encode(chunks)
        logger.info(f"Generated {len(embeddings)} embeddings in {time.perf_counter()-t_embed:.2f}s")
    else:
        embeddings = [None] * len(chunks)
        logger.warning("Embeddings unavailable -- storing chunks without vectors")

    rows = []
    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        row = {
            "document_name": tagged_name,
            "chunk_index": idx,
            "chunk_text": chunk,
            "user_id": user_id,
        }
        if emb is not None:
            row["embedding"] = emb.tolist() if isinstance(emb, np.ndarray) else list(emb)
        rows.append(row)

    # Insert in batches of 50
    batch_count = 0
    for i in range(0, len(rows), 50):
        batch = rows[i:i+50]
        supabase.table(TABLE_NAME).insert(batch).execute()
        batch_count += 1
        logger.debug(f"Inserted batch {batch_count} ({len(batch)} rows)")

    elapsed = time.perf_counter() - t0
    logger.info(
        f"Stored {len(rows)} chunks in Supabase as '{tagged_name}' "
        f"({batch_count} batches, {elapsed:.2f}s total)"
    )


# ═══════════════════════════════════════════════════════
#  RETRIEVAL  — pgvector similarity + cross-encoder re-ranking
# ═══════════════════════════════════════════════════════

def retrieve_relevant_chunks(question: str, chat_id: int, user_id: int = None, top_k: int = 5) -> list:
    """
    Retrieve the most relevant chunks for a question.

    Pipeline:
      1. Embed query with SentenceTransformer (bi-encoder)
      2. pgvector similarity search via Supabase RPC -> top 20 candidates
      3. Cross-encoder re-ranking -> top_k results
      4. Fallback: REST fetch + TF-IDF if pgvector RPC unavailable
    """
    t0 = time.perf_counter()
    prefix = _chat_doc_prefix(chat_id)
    logger.info(f"Retrieving chunks for chat_{chat_id} -- query: \"{question[:80]}...\"")

    # Stage 1: Try pgvector similarity search
    candidates = _retrieve_pgvector(question, prefix, user_id=user_id, candidate_count=20)

    # ── Fallback: REST + TF-IDF if pgvector fails ──
    if candidates is None:
        logger.warning("pgvector retrieval failed -- falling back to REST + TF-IDF")
        return _retrieve_fallback_tfidf(question, prefix, top_k)

    if not candidates:
        logger.info(f"No chunks found for chat_{chat_id}")
        return []

    # ── Stage 2: Cross-encoder re-ranking ──
    if RERANKER_AVAILABLE and len(candidates) > top_k:
        results = _rerank_chunks(question, candidates, top_k)
    else:
        results = candidates[:top_k]
        if not RERANKER_AVAILABLE:
            logger.warning("Re-ranker unavailable -- returning top pgvector candidates directly")

    elapsed = time.perf_counter() - t0
    total_chars = sum(len(c) for c in results)
    logger.info(
        f"Retrieval complete -- {len(results)} chunks ({total_chars:,} chars) "
        f"in {elapsed:.2f}s"
    )
    return results


def _retrieve_pgvector(question: str, prefix: str, user_id: int = None, candidate_count: int = 20):
    """
    Stage 1: Embed query and call Supabase RPC for vector similarity search.
    Returns list of chunk texts, or None if RPC fails.
    """
    if not EMBEDDINGS_AVAILABLE:
        logger.warning("Embeddings unavailable -- cannot do pgvector search")
        return None

    try:
        t0 = time.perf_counter()
        query_embedding = embedder.encode([question])[0].tolist()
        logger.debug(f"Query embedded in {time.perf_counter()-t0:.3f}s")

        t1 = time.perf_counter()
        rpc_params = {
            "query_embedding": query_embedding,
            "match_count": candidate_count,
        }
        if user_id is not None:
            rpc_params["user_id"] = user_id

        result = supabase.rpc("match_rag_chunks", rpc_params).execute()

        if not result.data:
            logger.info("pgvector RPC returned 0 results")
            return []

        # Filter by chat prefix
        chunks = []
        for row in result.data:
            doc_name = row.get("document_name", "")
            if doc_name.startswith(prefix):
                chunks.append(row["chunk_text"])

        elapsed = time.perf_counter() - t1
        logger.info(
            f"pgvector returned {len(result.data)} total -> "
            f"{len(chunks)} matching chat prefix '{prefix}' ({elapsed:.3f}s)"
        )
        return chunks

    except Exception as e:
        logger.error(f"pgvector RPC failed: {e}")
        return None


def _rerank_chunks(question: str, candidates: list, top_k: int) -> list:
    """
    Stage 2: Cross-encoder re-ranking for precision.
    Takes N candidates, scores each against the query, returns top_k.
    """
    t0 = time.perf_counter()

    pairs = [[question, chunk] for chunk in candidates]
    scores = reranker.predict(pairs)

    # Sort by score descending
    scored = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)

    # Take top_k with positive scores
    results = []
    top_scores = []
    for score, chunk in scored[:top_k]:
        if score > -10:  # cross-encoder scores can be negative; very low = irrelevant
            results.append(chunk)
            top_scores.append(round(float(score), 3))

    elapsed = time.perf_counter() - t0
    logger.info(
        f"Re-ranked {len(candidates)} -> {len(results)} chunks "
        f"(scores: {top_scores}, {elapsed:.3f}s)"
    )
    return results if results else candidates[:top_k]


def _retrieve_fallback_tfidf(question: str, prefix: str, top_k: int) -> list:
    """
    Fallback retrieval: fetch all chunks via REST, rank by TF-IDF cosine similarity.
    Used when pgvector RPC is unavailable.
    """
    t0 = time.perf_counter()
    logger.info("Using TF-IDF fallback retrieval")

    try:
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
        }
        url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"
        params = {
            "select": "chunk_text",
            "document_name": f"like.{prefix}*",
        }
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            logger.info(f"No chunks found for prefix '{prefix}'")
            return []

        chunks = [row["chunk_text"] for row in data]
        logger.info(f"REST fetched {len(chunks)} chunks")

        if len(chunks) <= top_k:
            return chunks

        # Rank by TF-IDF cosine similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim

        documents = [question] + chunks
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(documents)
        sims = cos_sim(tfidf[0:1], tfidf[1:]).flatten()
        top_idx = sims.argsort()[-top_k:][::-1]
        results = [chunks[i] for i in top_idx if sims[i] > 0] or chunks[:top_k]

        elapsed = time.perf_counter() - t0
        top_scores = [round(float(sims[i]), 3) for i in top_idx[:top_k]]
        logger.info(f"TF-IDF ranked {len(chunks)} -> {len(results)} (scores: {top_scores}, {elapsed:.2f}s)")
        return results

    except Exception as e:
        logger.error(f"Fallback retrieval failed: {e}")
        return []


# ═══════════════════════════════════════════════════════
#  LLM GENERATION  (Ollama)
# ═══════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are LexAI, a legal document analysis assistant. You answer questions based on the provided document context.

Rules:
- Answer ONLY based on the provided document context.
- If the answer is not in the context, say so clearly.
- Be precise and cite specific parts of the document when possible.
- Use professional legal language.
- Keep answers concise but thorough."""


def _anonymize_for_llm(chunks: list) -> list:
    """
    Anonymize retrieved chunks before sending to the LLM.
    
    Uses a single AnonymizationContext so entity placeholders are consistent
    across all chunks (e.g. 'Acme Corp' -> [ORG_1] everywhere).
    Falls back to raw chunks if anonymizer fails to load.
    """
    try:
        from anonymizer import LegalDocumentAnonymizer, AnonymizationContext

        t0 = time.perf_counter()
        ctx = AnonymizationContext()
        anon = LegalDocumentAnonymizer(ctx)

        anonymized = []
        for chunk in chunks:
            anonymized.append(anon.anonymize(chunk))

        elapsed = time.perf_counter() - t0
        entity_count = len(ctx.entity_map)
        logger.info(
            f"Anonymized {len(chunks)} chunks for LLM -- "
            f"{entity_count} entities replaced ({elapsed:.2f}s)"
        )
        return anonymized

    except Exception as e:
        logger.warning(f"Anonymizer unavailable, sending raw chunks to LLM: {e}")
        return chunks


def generate_answer(question: str, context_chunks: list, chat_history: list = None) -> str:
    """Call Ollama to generate an answer grounded in retrieved context."""

    if not context_chunks:
        logger.info("No context chunks -- returning fallback message")
        return ("No documents have been uploaded to this chat yet. "
                "Please upload a legal document first, then ask your question.")

    total_chars = sum(len(c) for c in context_chunks)
    logger.info(
        f"Generating answer -- {len(context_chunks)} chunks ({total_chars:,} chars) "
        f"-> Ollama {OLLAMA_MODEL}"
    )

    # ── Anonymize context before sending to LLM ──
    anonymized_chunks = _anonymize_for_llm(context_chunks)

    context = "\n\n---\n\n".join(anonymized_chunks)

    user_content = (
        f"Document Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a detailed answer based on the document context above."
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        history_count = min(len(chat_history), 8)
        for msg in chat_history[-8:]:
            role = "user" if msg["role"] == "user" else "assistant"
            messages.append({"role": role, "content": msg["content"]})
        logger.debug(f"Included {history_count} history messages")

    messages.append({"role": "user", "content": user_content})

    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            timeout=300,
        )
        resp.raise_for_status()
        answer = resp.json().get("message", {}).get("content",
               "I couldn't generate a response. Please try again.")

        elapsed = time.perf_counter() - t0
        logger.info(f"LLM response received ({len(answer):,} chars, {elapsed:.1f}s)")
        return answer

    except requests.ConnectionError:
        logger.error(f"Cannot connect to Ollama at {OLLAMA_URL}")
        return ("⚠️ Cannot connect to Ollama. "
                "Please ensure Ollama is running (`ollama serve`) and try again.")
    except requests.Timeout:
        logger.error("Ollama request timed out (300s)")
        return ("⚠️ Request timed out. The model might be loading or busy. "
                "Please try again in a moment.")
    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        return f"⚠️ Error generating response: {str(e)}"
