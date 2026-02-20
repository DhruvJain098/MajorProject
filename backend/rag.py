"""
LexAI — RAG Pipeline
Text extraction, chunking, Supabase vector storage, and Ollama LLM generation.
"""

import os
import requests
import numpy as np
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# ── Configuration ──
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
TABLE_NAME = "rag_chunks"

# Initialize Supabase client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Load SentenceTransformer embedder
try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDINGS_AVAILABLE = True
    print("[RAG] SentenceTransformer loaded (all-MiniLM-L6-v2)")
except Exception as e:
    print(f"[RAG] SentenceTransformer unavailable: {e}")
    EMBEDDINGS_AVAILABLE = False
    embedder = None


# ═══════════════════════════════════════════════════════
#  TEXT EXTRACTION
# ═══════════════════════════════════════════════════════

def extract_text(file_path: str) -> str:
    """Extract text from PDF, DOCX, or TXT file."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    elif ext == ".docx":
        return _extract_docx(file_path)
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def _extract_pdf(file_path: str) -> str:
    import pdfplumber
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n\n".join(pages)


def _extract_docx(file_path: str) -> str:
    from docx import Document
    doc = Document(file_path)
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


# ═══════════════════════════════════════════════════════
#  CHUNKING
# ═══════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """Split text into overlapping chunks."""
    if not text or not text.strip():
        return []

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
        return

    # Tag document_name with chat_id for filtering
    tagged_name = f"{_chat_doc_prefix(chat_id)}{doc_name}"

    # Generate embeddings
    if EMBEDDINGS_AVAILABLE:
        embeddings = embedder.encode(chunks)
        print(f"[RAG] Generated {len(embeddings)} embeddings")
    else:
        embeddings = [None] * len(chunks)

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
    for i in range(0, len(rows), 50):
        batch = rows[i:i+50]
        supabase.table(TABLE_NAME).insert(batch).execute()

    print(f"[RAG] Stored {len(rows)} chunks in Supabase as '{tagged_name}'")


# ═══════════════════════════════════════════════════════
#  RETRIEVAL  (embedding similarity)
# ═══════════════════════════════════════════════════════

def retrieve_relevant_chunks(question: str, chat_id: int, top_k: int = 5) -> list:
    """Retrieve the most relevant chunks for a question."""
    prefix = _chat_doc_prefix(chat_id)

    try:
        # Use direct REST API call to avoid SDK issues with Cloudflare
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
        }
        # PostgREST query: select chunk_text where document_name starts with prefix
        url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"
        params = {
            "select": "chunk_text",
            "document_name": f"like.{prefix}*",
        }
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            print(f"[RAG] No chunks found for chat {chat_id}")
            return []

        chunks = [row["chunk_text"] for row in data]
        print(f"[RAG] Retrieved {len(chunks)} chunks for chat {chat_id}")

        if len(chunks) <= top_k:
            return chunks

        # Rank by TF-IDF cosine similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        documents = [question] + chunks
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(documents)
        sims = cos_sim(tfidf[0:1], tfidf[1:]).flatten()
        top_idx = sims.argsort()[-top_k:][::-1]
        return [chunks[i] for i in top_idx if sims[i] > 0] or chunks[:top_k]

    except Exception as e:
        print(f"[RAG] Error retrieving chunks: {e}")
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


def generate_answer(question: str, context_chunks: list, chat_history: list = None) -> str:
    """Call Ollama to generate an answer grounded in retrieved context."""

    if not context_chunks:
        return ("No documents have been uploaded to this chat yet. "
                "Please upload a legal document first, then ask your question.")

    context = "\n\n---\n\n".join(context_chunks)

    user_content = (
        f"Document Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a detailed answer based on the document context above."
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        for msg in chat_history[-8:]:
            role = "user" if msg["role"] == "user" else "assistant"
            messages.append({"role": role, "content": msg["content"]})

    messages.append({"role": "user", "content": user_content})

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content",
               "I couldn't generate a response. Please try again.")
    except requests.ConnectionError:
        return ("⚠️ Cannot connect to Ollama. "
                "Please ensure Ollama is running (`ollama serve`) and try again.")
    except requests.Timeout:
        return ("⚠️ Request timed out. The model might be loading or busy. "
                "Please try again in a moment.")
    except Exception as e:
        return f"⚠️ Error generating response: {str(e)}"
