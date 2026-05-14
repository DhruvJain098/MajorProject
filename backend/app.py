import log_config  # Must be first - configures logging for all modules
import uuid
import os
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Load .env from project root (one level up from backend/)
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Resolve paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))           # backend/
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')         # frontend/

from database import init_pool
from routes.auth_routes import router as auth_router
from routes.chat_routes import router as chat_router
from routes.document_routes import router as doc_router
from routes.clause_routes import router as clause_router

# ML Modules (Soft Dependency)
try:
    from extractor import DocumentExtractor
    from anonymizer import LegalDocumentAnonymizer, AnonymizationContext
    from summarizer import DocumentSummarizer
    ML_AVAILABLE = True
except Exception as e:
    print(f"ML Modules failed to load: {e}")
    ML_AVAILABLE = False
    # Mock classes to prevent NameError
    class DocumentExtractor:
        def extract_text(self, *args, **kwargs): return ""
    class DocumentSummarizer:
        def summarize(self, *args, **kwargs): return ""
    class LegalDocumentAnonymizer:
        def __init__(self, context=None): pass
        def anonymize(self, *args, **kwargs): return ""
    class AnonymizationContext:
        pass

app = FastAPI(
    title="LexAI — Legal Intel Workspace",
    description="Legal-grade document analysis with RAG chat assistant and risk identification."
)

# ────────────────────────── CORS ──────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ────────────────────────── Routers ──────────────────────────
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(doc_router)
app.include_router(clause_router)

# ────────────────────────── Static Files ──────────────────────────
# Serve frontend assets (css/, js/, assets/) from the frontend directory
app.mount("/css", StaticFiles(directory=os.path.join(FRONTEND_DIR, 'css')), name="css")
app.mount("/js", StaticFiles(directory=os.path.join(FRONTEND_DIR, 'js')), name="js")
app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, 'assets')), name="assets")

# ────────────────────────── Startup ──────────────────────────
@app.on_event("startup")
def startup():
    """Initialize database pool and ML models on startup."""
    init_pool()
    print("[OK] Database pool initialized")

# ────────────────────────── Existing Endpoints ──────────────────────────
# Initialize global services (loaded lazily)
extractor = DocumentExtractor()
summarizer = DocumentSummarizer()


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...), 
    download_anonymized: bool = True
):
    """Upload a document, anonymize it, and summarize."""
    document_id = str(uuid.uuid4())
    filename = file.filename

    if not any(filename.lower().endswith(ext) for ext in [".pdf", ".docx", ".txt"]):
        raise HTTPException(status_code=400, detail="Invalid format. Supported: PDF, DOCX, TXT.")

    try:
        content = await file.read()
        raw_text = extractor.extract_text(content, filename)
        
        if not raw_text:
            raise HTTPException(status_code=422, detail="No text extracted.")

        context = AnonymizationContext()
        anonymizer = LegalDocumentAnonymizer(context)
        anonymized_text = anonymizer.anonymize(raw_text)

        summary = summarizer.summarize(anonymized_text)

        if download_anonymized:
            return Response(
                content=anonymized_text,
                media_type="text/plain",
                headers={"Content-Disposition": f"attachment; filename=anonymized_{filename}.txt"}
            )

        return JSONResponse(content={
            "document_id": document_id,
            "filename": filename,
            "anonymized_summary": summary,
            "status": "success"
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/anonymize", response_class=Response)
async def anonymize_only(file: UploadFile = File(...)):
    """Returns ONLY the anonymized document text."""
    filename = file.filename
    content = await file.read()
    raw_text = extractor.extract_text(content, filename)
    
    context = AnonymizationContext()
    anonymizer = LegalDocumentAnonymizer(context)
    anonymized_text = anonymizer.anonymize(raw_text)
    
    return Response(content=anonymized_text, media_type="text/plain")


@app.post("/batch/anonymize")
async def batch_anonymize(files: List[UploadFile] = File(...)):
    """Anonymize multiple documents with shared entity consistency."""
    docs_text = []
    filenames = []
    
    for file in files:
        content = await file.read()
        text = extractor.extract_text(content, file.filename)
        docs_text.append(text)
        filenames.append(file.filename)

    context = AnonymizationContext()
    anonymizer = LegalDocumentAnonymizer(context)
    
    results = []
    for i, text in enumerate(docs_text):
        anonymized = anonymizer.anonymize(text)
        results.append({
            "filename": filenames[i],
            "anonymized_text": anonymized
        })

    return {"results": results}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/")
def serve_frontend():
    """Serve the login home page."""
    return FileResponse(os.path.join(FRONTEND_DIR, 'index.html'))


@app.get("/chat")
def serve_chat():
    """Serve the chat interface page."""
    return FileResponse(os.path.join(FRONTEND_DIR, 'chat.html'))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
