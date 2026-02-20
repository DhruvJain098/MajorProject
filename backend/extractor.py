import pdfplumber
from docx import Document
from typing import BinaryIO
import io

class DocumentExtractor:
    """
    Service class to handle text extraction from various document formats.
    """
    
    @staticmethod
    def extract_text(file_content: bytes, filename: str) -> str:
        """
        Extracts text based on file extension.
        """
        extension = filename.split(".")[-1].lower()
        
        if extension == "pdf":
            return DocumentExtractor._extract_from_pdf(file_content)
        elif extension == "docx":
            return DocumentExtractor._extract_from_docx(file_content)
        elif extension == "txt":
            return DocumentExtractor._extract_from_txt(file_content)
        else:
            raise ValueError(f"Unsupported file format: {extension}")

    @staticmethod
    def _extract_from_pdf(content: bytes) -> str:
        """
        Extracts text from PDF using pdfplumber.
        """
        text = ""
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()

    @staticmethod
    def _extract_from_docx(content: bytes) -> str:
        """
        Extracts text from DOCX using python-docx.
        """
        doc = Document(io.BytesIO(content))
        return "\n".join([para.text for para in doc.paragraphs]).strip()

    @staticmethod
    def _extract_from_txt(content: bytes) -> str:
        """
        Extracts text from plain text files.
        """
        return content.decode("utf-8").strip()
