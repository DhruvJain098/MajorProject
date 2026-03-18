from pydantic import BaseModel
from typing import Optional
from datetime import datetime


# ────────────────────────── Auth ──────────────────────────

class UserCreate(BaseModel):
    email: str
    username: str
    password: str


class UserLogin(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    id: int
    email: str
    username: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int
    username: str


# ────────────────────────── Chats ──────────────────────────

class ChatCreate(BaseModel):
    title: Optional[str] = "New Chat"


class ChatUpdate(BaseModel):
    title: str


class ChatResponse(BaseModel):
    id: int
    user_id: int
    title: str
    created_at: datetime
    updated_at: datetime


# ────────────────────────── Messages ──────────────────────────

class MessageCreate(BaseModel):
    content: str


class MessageResponse(BaseModel):
    id: int
    chat_id: int
    role: str
    content: str
    timestamp: datetime


# ────────────────────────── Documents ──────────────────────────

class DocumentResponse(BaseModel):
    id: int
    chat_id: int
    user_id: int
    filename: str
    file_path: str
    upload_time: datetime
    status: str


# ────────────────────────── Clauses ──────────────────────────

class ClauseResponse(BaseModel):
    id: int
    document_id: int
    clause_name: str
    status: str
    extracted_text: Optional[str] = None
    confidence: float
    created_at: datetime


# ────────────────────────── RAG Response ──────────────────────────

class SendMessageResponse(BaseModel):
    user_message: MessageResponse
    ai_message: MessageResponse
