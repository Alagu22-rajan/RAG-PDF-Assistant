from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from backend.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    VECTOR_STORE_DIR
)


# Create and save FAISS vector store
def create_vector_store(chunks, document_id):

    # Step 1: Validate API key
    if not OPENAI_API_KEY:
        raise RuntimeError("OpenAI API key is missing.")

    # Step 2: Initialize embedding model
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY
    )

    # Step 3: Generate embeddings and create FAISS index
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Step 4: Create document-specific storage path
    save_path = VECTOR_STORE_DIR / document_id

    # Step 5: Save vector store locally
    vector_store.save_local(str(save_path))

    # Step 6: Return vector information
    return {
        "total_vectors": int(vector_store.index.ntotal),
        "vector_dimension": int(vector_store.index.d),
        "embedding_model": EMBEDDING_MODEL
    }