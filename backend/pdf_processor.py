from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from backend.config import CHUNK_SIZE, CHUNK_OVERLAP


# Extract text from PDF
def extract_pdf_text(file_path):

    reader = PdfReader(file_path)

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        pages.append({
            "page_number": page_number,
            "text": text.strip()
        })

    return pages


# Split extracted text into chunks
def split_text_into_chunks(pages, filename):

    # Create text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )

    # Create LangChain documents
    documents = []

    for page in pages:

        if page["text"]:

            document = Document(
                page_content=page["text"],
                metadata={
                    "source": filename,
                    "page": page["page_number"]
                }
            )

            documents.append(document)

    # Split documents into smaller chunks
    chunks = splitter.split_documents(documents)

    return chunks