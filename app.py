import uuid
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from fastapi.responses import JSONResponse

from extractor import DocumentExtractor
from anonymizer import LegalDocumentAnonymizer, AnonymizationContext
from summarizer import DocumentSummarizer
from batch import anonymize_documents

app = FastAPI(
    title="Privacy-Preserving Document Summarization",
    description="Legal-grade anonymization and summarization system."
)

# Initialize global services
extractor = DocumentExtractor()
summarizer = DocumentSummarizer()

# Preload Transformer NER model at startup to avoid delay on first request
print("Loading Legal Transformer NER model...")
_initial_context = AnonymizationContext()
anonymizer_service = LegalDocumentAnonymizer(_initial_context, debug=True)
print("Model loaded.")

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...), 
    download_anonymized: bool = True
):
    """
    Upload a document, anonymize it using legal-grade logic, and summarize.
    """
    document_id = str(uuid.uuid4())
    filename = file.filename

    if not any(filename.lower().endswith(ext) for ext in [".pdf", ".docx", ".txt"]):
        raise HTTPException(status_code=400, detail="Invalid format. Supported: PDF, DOCX, TXT.")

    try:
        content = await file.read()
        raw_text = extractor.extract_text(content, filename)
        
        if not raw_text:
            raise HTTPException(status_code=422, detail="No text extracted.")

        # Anonymize using the new LegalDocumentAnonymizer
        context = AnonymizationContext()
        anonymizer = LegalDocumentAnonymizer(context)
        anonymized_text = anonymizer.anonymize(raw_text)

        # Summarize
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
    """
    Returns ONLY the corrected anonymized document text.
    """
    filename = file.filename
    content = await file.read()
    raw_text = extractor.extract_text(content, filename)
    
    context = AnonymizationContext()
    anonymizer = LegalDocumentAnonymizer(context)
    anonymized_text = anonymizer.anonymize(raw_text)
    
    return Response(
        content=anonymized_text,
        media_type="text/plain"
    )

@app.post("/batch/anonymize")
async def batch_anonymize(files: List[UploadFile] = File(...)):
    """
    Anonymize multiple documents with shared entity consistency across the batch.
    """
    docs_text = []
    filenames = []
    
    for file in files:
        content = await file.read()
        text = extractor.extract_text(content, file.filename)
        docs_text.append(text)
        filenames.append(file.filename)

    # Use the batch logic with a shared context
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
