import os
import uuid
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form, status
from typing import List
from models import DocumentResponse
from auth import get_current_user
from database import get_connection
from rag import extract_text, chunk_text, store_chunks_supabase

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
    # Validate file type
    allowed_extensions = [".pdf", ".docx", ".txt"]
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Invalid format. Supported: {', '.join(allowed_extensions)}")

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

        # Store metadata in MySQL
        cursor.execute(
            "INSERT INTO documents (chat_id, user_id, filename, file_path, status) VALUES (%s, %s, %s, %s, %s)",
            (chat_id, user_id, filename, file_path, "processing")
        )
        conn.commit()
        doc_id = cursor.lastrowid

        # ── RAG: Extract text → chunk → embed → store in Supabase ──
        try:
            print(f"[RAG] Processing document #{doc_id}: {filename}")
            raw_text = extract_text(file_path)
            print(f"[RAG] Extracted {len(raw_text)} chars")
            chunks = chunk_text(raw_text, chunk_size=500, overlap=50)
            print(f"[RAG] Created {len(chunks)} chunks")

            # Store chunks + embeddings in Supabase
            store_chunks_supabase(chunks, filename, chat_id, user_id)

            # Update status to processed
            cursor.execute(
                "UPDATE documents SET status = %s WHERE id = %s",
                ("processed", doc_id)
            )
            conn.commit()
            print(f"[RAG] Document #{doc_id} fully processed — chunks in Supabase")

            # ── CLAUSE EXTRACTION (async background thread) ──
            import threading
            from clause_service import run_clause_extraction
            thread = threading.Thread(
                target=run_clause_extraction,
                args=(raw_text, doc_id, chat_id, user_id),
                daemon=True,
            )
            thread.start()
            print(f"[CLAUSE] Background extraction started for doc #{doc_id}")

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
            print(f"[RAG] ERROR processing doc #{doc_id}: {proc_err}")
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
        return doc
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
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
