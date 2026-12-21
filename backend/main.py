from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from uuid import uuid4
from pypdf.errors import PdfReadError
from openai import AuthenticationError, RateLimitError, APIError

import logging
import shutil

from backend.config import (
    UPLOAD_DIR,
    VECTOR_STORE_DIR,
    OPENAI_API_KEY
)

from backend.pdf_processor import (
    extract_pdf_text,
    split_text_into_chunks
)

from backend.vector_store import create_vector_store

from backend.rag_service import ask_question


# Configure logging
logger = logging.getLogger("uvicorn.error")


# Create FastAPI application
app = FastAPI(
    title="RAG PDF Assistant",
    description="AI-powered PDF Question Answering Application",
    version="1.0.0"
)


# Request model for question answering
class QuestionRequest(BaseModel):

    document_id: str = Field(
        pattern=r"^[a-f0-9]{32}$"
    )

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to RAG PDF Assistant"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "RAG Backend",
        "openai_key_configured": bool(OPENAI_API_KEY)
    }


# PDF upload endpoint
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):

    # Validate file extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file."
        )

    # Read uploaded file
    max_size = 10 * 1024 * 1024

    content = file.file.read(max_size + 1)

    # Validate file size
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail="PDF size must be within 10 MB."
        )

    # Validate PDF header
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    # Validate OpenAI API key
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="OpenAI API key is missing."
        )

    # Generate document ID
    document_id = uuid4().hex

    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    vector_path = VECTOR_STORE_DIR / document_id

    processing_successful = False

    try:

        # Save PDF
        file_path.write_bytes(content)

        # Extract PDF text
        pages = extract_pdf_text(file_path)

        # Calculate total characters
        total_characters = sum(
            len(page["text"]) for page in pages
        )

        # Validate extracted text
        if total_characters == 0:
            raise ValueError(
                "No readable text found in this PDF."
            )

        # Split text into chunks
        chunks = split_text_into_chunks(
            pages,
            file.filename
        )

        # Validate chunks
        if not chunks:
            raise ValueError(
                "No text chunks were generated."
            )

        # Create embeddings and FAISS index
        vector_info = create_vector_store(
            chunks,
            document_id
        )

        processing_successful = True

        # Return upload result
        return {
            "message": "PDF processed and embeddings stored successfully",
            "document_id": document_id,
            "filename": file.filename,
            "total_pages": len(pages),
            "total_characters": total_characters,
            "total_chunks": len(chunks),
            "first_chunk_size": len(chunks[0].page_content),
            "largest_chunk_size": max(
                len(chunk.page_content) for chunk in chunks
            ),
            "first_chunk_preview": chunks[0].page_content[:300],
            "first_chunk_metadata": chunks[0].metadata,
            "total_vectors": vector_info["total_vectors"],
            "vector_dimension": vector_info["vector_dimension"],
            "embedding_model": vector_info["embedding_model"],
            "vector_store": "FAISS"
        }

    except (PdfReadError, ValueError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except AuthenticationError:

        raise HTTPException(
            status_code=502,
            detail="OpenAI authentication failed."
        )

    except RateLimitError:

        raise HTTPException(
            status_code=429,
            detail="OpenAI quota exceeded or rate limit reached."
        )

    except APIError:

        raise HTTPException(
            status_code=502,
            detail="OpenAI service request failed."
        )

    except Exception:

        logger.exception("PDF processing failed")

        raise HTTPException(
            status_code=500,
            detail="PDF processing failed. Check backend logs."
        )

    finally:

        if not processing_successful:

            file_path.unlink(missing_ok=True)

            if vector_path.exists():
                shutil.rmtree(vector_path, ignore_errors=True)


# Question answering endpoint
@app.post("/ask")
def ask(request: QuestionRequest):

    # Validate question
    if not request.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Validate OpenAI API key
    if not OPENAI_API_KEY:

        raise HTTPException(
            status_code=500,
            detail="OpenAI API key is missing."
        )

    try:

        # Execute RAG workflow
        result = ask_question(
            document_id=request.document_id,
            question=request.question.strip()
        )

        # Return final response
        return {
            "document_id": request.document_id,
            "question": request.question.strip(),
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"]
        }

    except FileNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Document not found. Check your document ID."
        )

    except AuthenticationError:

        raise HTTPException(
            status_code=502,
            detail="OpenAI authentication failed."
        )

    except RateLimitError:

        raise HTTPException(
            status_code=429,
            detail="OpenAI quota exceeded or rate limit reached."
        )

    except APIError:

        raise HTTPException(
            status_code=502,
            detail="OpenAI service request failed."
        )

    except Exception:

        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate answer. Check backend logs."
        )