from fastapi import APIRouter, HTTPException, Depends, status
from typing import List
from models import ClauseResponse
from auth import get_current_user
from database import get_connection

router = APIRouter(prefix="/clauses", tags=["Clauses"])


@router.get("/document/{doc_id}", response_model=List[ClauseResponse])
def get_document_clauses(doc_id: int, user_id: int = Depends(get_current_user)):
    """Get all extracted clauses for a specific document."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        # Verify document belongs to user
        cursor.execute(
            "SELECT id FROM documents WHERE id = %s AND user_id = %s",
            (doc_id, user_id),
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Document not found")

        cursor.execute(
            "SELECT * FROM document_clauses WHERE document_id = %s ORDER BY clause_name",
            (doc_id,),
        )
        clauses = cursor.fetchall()
        return clauses
    finally:
        cursor.close()
        conn.close()


@router.get("/chat/{chat_id}", response_model=List[ClauseResponse])
def get_chat_clauses(chat_id: int, user_id: int = Depends(get_current_user)):
    """Get all extracted clauses across all documents in a chat."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        # Verify chat belongs to user
        cursor.execute(
            "SELECT id FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id),
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Chat not found")

        cursor.execute(
            "SELECT * FROM document_clauses WHERE chat_id = %s ORDER BY document_id, clause_name",
            (chat_id,),
        )
        clauses = cursor.fetchall()
        return clauses
    finally:
        cursor.close()
        conn.close()
