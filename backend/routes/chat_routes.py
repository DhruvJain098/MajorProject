import logging
import time
from fastapi import APIRouter, HTTPException, Depends, status
from typing import List
from models import ChatCreate, ChatUpdate, ChatResponse, MessageCreate, MessageResponse, SendMessageResponse
from auth import get_current_user
from database import get_connection
from rag import retrieve_relevant_chunks, generate_answer

logger = logging.getLogger("CHAT")

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("", response_model=ChatResponse, status_code=status.HTTP_201_CREATED)
def create_chat(chat: ChatCreate, user_id: int = Depends(get_current_user)):
    """Create a new chat session."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "INSERT INTO chats (user_id, title) VALUES (%s, %s)",
            (user_id, chat.title)
        )
        conn.commit()
        chat_id = cursor.lastrowid

        cursor.execute("SELECT * FROM chats WHERE id = %s", (chat_id,))
        new_chat = cursor.fetchone()
        return new_chat
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


@router.get("", response_model=List[ChatResponse])
def list_chats(user_id: int = Depends(get_current_user)):
    """List all chats for the current user (newest first)."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT * FROM chats WHERE user_id = %s ORDER BY updated_at DESC",
            (user_id,)
        )
        chats = cursor.fetchall()
        return chats
    finally:
        cursor.close()
        conn.close()


@router.get("/{chat_id}", response_model=ChatResponse)
def get_chat(chat_id: int, user_id: int = Depends(get_current_user)):
    """Get a single chat by ID."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT * FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id)
        )
        chat = cursor.fetchone()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat
    finally:
        cursor.close()
        conn.close()


@router.delete("/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(chat_id: int, user_id: int = Depends(get_current_user)):
    """Delete a chat and all its messages (cascade)."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT id FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id)
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Chat not found")

        cursor.execute("DELETE FROM chats WHERE id = %s", (chat_id,))
        conn.commit()
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


@router.patch("/{chat_id}", response_model=ChatResponse)
def rename_chat(chat_id: int, body: ChatUpdate, user_id: int = Depends(get_current_user)):
    """Rename a chat."""
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT id FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id)
        )
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail="Chat not found")

        cursor.execute(
            "UPDATE chats SET title = %s WHERE id = %s",
            (body.title.strip(), chat_id)
        )
        conn.commit()

        cursor.execute("SELECT * FROM chats WHERE id = %s", (chat_id,))
        return cursor.fetchone()
    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


# ────────────────────────── Messages ──────────────────────────

@router.post("/{chat_id}/messages", response_model=SendMessageResponse, status_code=status.HTTP_201_CREATED)
def send_message(chat_id: int, message: MessageCreate, user_id: int = Depends(get_current_user)):
    """
    Send a user message → RAG retrieval → Ollama LLM → return user + AI messages.
    """
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        # Verify chat belongs to user
        cursor.execute(
            "SELECT id, title FROM chats WHERE id = %s AND user_id = %s",
            (chat_id, user_id)
        )
        chat = cursor.fetchone()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")

        # Store user message
        cursor.execute(
            "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
            (chat_id, "user", message.content)
        )
        conn.commit()
        user_msg_id = cursor.lastrowid

        # Auto-update chat title from first message
        if chat["title"] == "New Chat":
            title = message.content[:50] + ("..." if len(message.content) > 50 else "")
            cursor.execute("UPDATE chats SET title = %s WHERE id = %s", (title, chat_id))
            conn.commit()

        # Fetch the stored user message
        cursor.execute("SELECT * FROM messages WHERE id = %s", (user_msg_id,))
        user_msg = cursor.fetchone()

        # ── RAG: Retrieve relevant chunks from Supabase → Generate AI answer ──
        t_rag = time.perf_counter()
        relevant_chunks = retrieve_relevant_chunks(message.content, chat_id, user_id, top_k=3)

        # Get recent chat history for context
        cursor.execute(
            "SELECT role, content FROM messages WHERE chat_id = %s ORDER BY timestamp DESC LIMIT 8",
            (chat_id,)
        )
        history = list(reversed(cursor.fetchall()))

        logger.info(
            f"Sending {len(relevant_chunks)} chunks to Ollama "
            f"(chat_id={chat_id}, history={len(history)} msgs)"
        )

        ai_answer = generate_answer(message.content, relevant_chunks, history)
        rag_time = time.perf_counter() - t_rag
        logger.info(f"RAG pipeline complete in {rag_time:.1f}s")

        # Store AI message
        cursor.execute(
            "INSERT INTO messages (chat_id, role, content) VALUES (%s, %s, %s)",
            (chat_id, "ai", ai_answer)
        )
        conn.commit()
        ai_msg_id = cursor.lastrowid

        cursor.execute("SELECT * FROM messages WHERE id = %s", (ai_msg_id,))
        ai_msg = cursor.fetchone()

        return {"user_message": user_msg, "ai_message": ai_msg}

    except HTTPException:
        raise
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        cursor.close()
        conn.close()


@router.get("/{chat_id}/messages", response_model=List[MessageResponse])
def get_messages(chat_id: int, user_id: int = Depends(get_current_user)):
    """Get all messages for a chat (in chronological order)."""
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

        cursor.execute(
            "SELECT * FROM messages WHERE chat_id = %s ORDER BY timestamp ASC",
            (chat_id,)
        )
        messages = cursor.fetchall()
        return messages
    finally:
        cursor.close()
        conn.close()
