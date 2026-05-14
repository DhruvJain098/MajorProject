import os
import time
import uuid
import logging
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form, status
from typing import List
from models import DocumentResponse
from auth import get_current_user
from database import get_connection
from rag import extract_text, chunk_text, store_chunks_supabase

logger = logging.getLogger("DOC")

router = APIRouter(prefix="/documents", tags=["Documents"])

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    chat_id: int = Form(...),
    file: UploadFile = File(...),
    user_id: int = Depends(get_current_user)
):
    """Upload a document, extract text, chunk it, embed, and store in Supabase."""
    t_start = time.perf_counter()

    # Validate file type
    allowed_extensions = [".pdf", ".docx", ".txt"]
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Invalid format. Supported: {', '.join(allowed_extensions)}")

    logger.info(f"Upload started: {filename} (chat_id={chat_id}, user_id={user_id})")

    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        # Verify chat belongs to user
        cursor.execute(
            "SELECT id FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id)
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Chat not found")

        # Save file to disk with unique name
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        file_path = os.path.join(UPLOAD_DIR, unique_name)
        content = file.file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        file_size_kb = len(content) / 1024
        logger.info(f"File saved: {unique_name} ({file_size_kb:.1f} KB)")

        # Store metadata in MySQL
        cursor.execute(
            "INSERT INTO documents (chat_id, user_id, filename, file_path, status) VALUES (%s, %s, %s, %s, %s)",
            (chat_id, user_id, filename, file_path, "processing")
        )
        conn.commit()
        doc_id = cursor.lastrowid
        logger.info(f"DB record created: doc #{doc_id}")

        # ── RAG: Extract text → chunk → embed → store in Supabase ──
        try:
            t_extract = time.perf_counter()
            raw_text = extract_text(file_path)
            extract_time = time.perf_counter() - t_extract

            t_chunk = time.perf_counter()
            chunks = chunk_text(raw_text, chunk_size=500, overlap=50)
            chunk_time = time.perf_counter() - t_chunk

            # Store chunks + embeddings in Supabase
            t_store = time.perf_counter()
            store_chunks_supabase(chunks, filename, chat_id, user_id)
            store_time = time.perf_counter() - t_store

            # Update status to processed
            cursor.execute(
                "UPDATE documents SET status = %s WHERE id = %s",
                ("processed", doc_id)
            )
            conn.commit()

            logger.info(
                f"RAG pipeline complete for doc #{doc_id}: "
                f"extract={extract_time:.2f}s, chunk={chunk_time:.3f}s, "
                f"store={store_time:.2f}s"
            )

            # ── CLAUSE EXTRACTION (async background thread) ──
            import threading
            from clause_service import run_clause_extraction
            thread = threading.Thread(
                target=run_clause_extraction,
                args=(raw_text, doc_id, chat_id, user_id),
                daemon=True,
            )
            thread.start()
            logger.info(f"Background clause extraction thread started for doc #{doc_id}")

            # Add a system message about the successful processing
            cursor.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
                (chat_id, "ai",
                 f"✅ Document '{filename}' processed successfully — "
                 f"extracted {len(chunks)} text chunks and stored in vector database. "
                 f"You can now ask questions about it.")
            )
            conn.commit()

        except Exception as proc_err:
            logger.error(f"RAG processing FAILED for doc #{doc_id}: {proc_err}", exc_info=True)
            # Processing failed but upload is saved
            cursor.execute(
                "UPDATE documents SET status = %s WHERE id = %s",
                ("error", doc_id)
            )
            conn.commit()
            cursor.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
                (chat_id, "ai",
                 f"⚠️ Document '{filename}' was uploaded but processing failed: {str(proc_err)}")
            )
            conn.commit()

        cursor.execute("SELECT * FROM documents WHERE id = %s", (doc_id,))
        doc = cursor.fetchone()

        total_time = time.perf_counter() - t_start
        logger.info(f"Upload response sent for doc #{doc_id} (total: {total_time:.2f}s)")

        return doc
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(doc_id: int, user_id: int = Depends(get_current_user)):
    """Get document metadata by ID."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT * FROM documents WHERE id = %s AND user_id = %s",
            (doc_id, user_id)
        )
        doc = cursor.fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return doc
    finally:
        cursor.close()
        conn.close()


@router.get("/chat/{chat_id}", response_model=List[DocumentResponse])
def get_chat_documents(chat_id: int, user_id: int = Depends(get_current_user)):
    """Get all documents for a specific chat."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT * FROM documents WHERE chat_id = %s AND user_id = %s ORDER BY upload_time DESC",
            (chat_id, user_id)
        )
        docs = cursor.fetchall()
        return docs
    finally:
        cursor.close()
        conn.close()
