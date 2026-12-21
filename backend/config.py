import os
from pathlib import Path
from dotenv import load_dotenv


# Identify project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")


# OpenAI configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
)


# Text splitting configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "3"))


# Directory configuration
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"


# Create directories if they do not exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


# Validate chunk settings
if CHUNK_SIZE <= 0 or not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("Invalid chunk configuration.")


# Validate retrieval settings
if TOP_K <= 0:
    raise ValueError("TOP_K must be greater than zero.")