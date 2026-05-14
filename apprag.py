

import os
SUPABASE_URL="https://yewrwzueottsamxwwsot.supabase.co"
SUPABASE_SERVICE_KEY="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Inlld3J3enVlb3R0c2FteHd3c290Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3Njc4MDU3NzQsImV4cCI6MjA4MzM4MTc3NH0.LlP3y2YZfWej6dP05x60rYIGX3vVvewPu3bBpw5AYHA"
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client, Client
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from pypdf import PdfReader
from PIL import Image
import pytesseract
import numpy as np

# --- CONFIGURATION ---
EMBED_DIM = 384  # all-MiniLM-L6-v2 dimensions
TABLE_NAME = "rag_chunks"
OLLAMA_MODEL = "llama3"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

apprag = FastAPI()
apprag.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# --- API MODELS ---
class UploadRequest(BaseModel):
    user_id: int
    public: bool = False

class SearchRequest(BaseModel):
    query: str
    user_id: int
    top_k: int = 3

class AnswerRequest(BaseModel):
    query: str
    user_id: int


# --- Helper functions ---

def extract_text(file: UploadFile):
    ext = file.filename.lower().split(".")[-1]
    if ext == "pdf":
        reader = PdfReader(file.file)
        return "\n".join([page.extract_text() or "" for page in reader.pages])
    elif ext in ["png", "jpg", "jpeg", "tiff", "bmp", "gif"]:
        image = Image.open(file.file)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return pytesseract.image_to_string(image, lang="eng")
    else:
        return ""

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    # Simple sliding window chunker
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap
    return chunks

def store_chunks_in_supabase(chunks, embeddings, doc_name):
    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        emb_list = emb.tolist() if isinstance(emb, np.ndarray) else list(emb)
        supabase.table(TABLE_NAME).insert({
            "document_name": doc_name,
            "chunk_index": idx,
            "chunk_text": chunk,
            "embedding": emb_list,
        }).execute()

# --- LangChain custom retriever using Supabase ---


from langchain.schema import BaseRetriever

class SupabaseVectorRetriever(BaseRetriever):
    tags: list = []
    metadata: dict = {}

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, embedder, supabase: Client, user_id: int, top_k=3):
        object.__setattr__(self, "embedder", embedder)
        object.__setattr__(self, "supabase", supabase)
        object.__setattr__(self, "top_k", top_k)
        object.__setattr__(self, "user_id", user_id)
        # Optionally, you can set tags per retriever if desired:
        object.__setattr__(self, "tags", [])
        object.__setattr__(self, "metadata", {})

    def get_relevant_documents(self, query: str):
        query_emb = self.embedder.encode([query])[0]
        data = self.supabase.rpc('match_rag_chunks', {
            'query_embedding': query_emb.tolist(),
            'match_count': self.top_k,
            'user_id': self.user_id
        }).execute()
        docs = []
        for d in (data.data if data else []):
            docs.append(Document(
                page_content=d['chunk_text'],
                metadata={
                    "document_name": d['document_name'],
                    "chunk_index": d['chunk_index'],
                    "distance": d['dist'],
                    "user_id": d['user_id'],
                    "public": d['public']
                }
            ))
        return docs

    async def aget_relevant_documents(self, query: str):
        return self.get_relevant_documents(query)



# --- API Endpoints ---

@apprag.post("/upload")
async def upload_file(
    user_id: int = Form(...),
    public: bool = Form(False),
    file: UploadFile = File(...)
):
    text = extract_text(file)
    if not text or not text.strip():
        return {"success": False, "error": "No text found"}
    chunks = chunk_text(text)
    if not chunks:
        return {"success": False, "error": "No chunks generated"}
    embeddings = embedder.encode(chunks)
    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        emb_list = emb.tolist() if isinstance(emb, np.ndarray) else list(emb)
        supabase.table(TABLE_NAME).insert({
            "document_name": file.filename,
            "chunk_index": idx,
            "chunk_text": chunk,
            "embedding": emb_list,
            "user_id": user_id,
            "public": public,
        }).execute()
    return {"success": True, "chunks": len(chunks)}



@apprag.post("/search")
def search_chunks(req: SearchRequest):
    retriever = SupabaseVectorRetriever(embedder, supabase, req.user_id, req.top_k)
    docs = retriever.get_relevant_documents(req.query)
    return {"results": [
        {"chunk_text": d.page_content, "metadata": d.metadata} for d in docs
    ]}

@apprag.post("/answer")
def answer_question(req: AnswerRequest):
    retriever = SupabaseVectorRetriever(embedder, supabase, req.user_id, top_k=4)
    llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0.1)
    prompt_template = """You are a senior legal assistant. Use the following pieces of context to answer the user's question accurately and professionally.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Keep the answer structured, using bullet points or numbered lists where appropriate. Ensure professional capitalization and formatting.

Context:
{context}

Question: {question}

Helpful Answer:"""
    QA_PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    result = chain({"query": req.query})
    answer = result["result"]
    source_chunks = [
        {"chunk_text": doc.page_content, "metadata": doc.metadata}
        for doc in result.get("source_documents", [])
    ]
    return {
        "answer": answer,
        "chunks": source_chunks
    }

@apprag.get("/")
def root():
    return {"status": "running"}
