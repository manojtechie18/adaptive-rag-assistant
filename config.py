"""Central configuration for the Adaptive RAG Assistant.

Every path, model name, and limit lives here.
Other modules import from this file and never hardcode these values.
"""
from pathlib import Path
import os

from dotenv import load_dotenv

# Read variables from a .env file (if one exists) into the environment.
load_dotenv()

# --- Paths -------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", str(BASE_DIR / "data")))

DB_PATH = DATA_DIR / "database" / "application.db"
VECTOR_DIR = DATA_DIR / "vector_store" / "chroma"
UPLOAD_DIR = DATA_DIR / "uploaded_documents" / "original"
EXTRACTED_DIR = DATA_DIR / "processed_documents" / "extracted"
TABLES_DIR = DATA_DIR / "extracted_tables"
CACHE_DIR = DATA_DIR / "cache"
LOG_DIR = DATA_DIR / "logs"
BACKUP_DIR = DATA_DIR / "backups"

# --- Models ------------------------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b-instruct")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# --- LLM runtime limits ------------------------------------------------
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "3072"))
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "400"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))


def ensure_directories() -> None:
    """Create every runtime folder. Safe to call many times."""
    for folder in (
        DB_PATH.parent, VECTOR_DIR, UPLOAD_DIR, EXTRACTED_DIR,
        TABLES_DIR, CACHE_DIR, LOG_DIR, BACKUP_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


# --- Upload limits -----------------------------------------------------
ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".json",
    ".png", ".jpg", ".jpeg",
}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


# --- OCR ---------------------------------------------------------------
TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")
OCR_DPI = int(os.getenv("OCR_DPI", "200"))


# --- Chunking ----------------------------------------------------------
EMBEDDER_MAX_TOKENS = 256         # all-MiniLM-L6-v2 ignores everything after this
CHUNK_TARGET_TOKENS = 200         # 256 - 2 special tokens - overlap - heading prefix
CHUNK_HARD_MAX_TOKENS = 240       # a block up to this size stays in ONE chunk
CHUNK_OVERLAP_RATIO = 0.12
PARENT_MIN_TOKENS = 600           # sections longer than this use parent-child
PARENT_TOKENS = 500
ROW_CHUNK_MAX_ROWS = 300          # larger tables rely on SQL, not row chunks


# --- Embeddings and vector store ---------------------------------------
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
VECTOR_COLLECTION = "chunks"


# --- Retrieval ---------------------------------------------------------
RELEVANCE_FLOOR = float(os.getenv("RELEVANCE_FLOOR", "0.30"))
STRUCTURED_MAX_ROWS = 500_000

# --- Privacy: models are cached, so never contact the internet again ----
# To download a different model later, run once with:  $env:HF_HUB_OFFLINE="0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# --- Generation --------------------------------------------------------
CONTEXT_TOKEN_BUDGET = int(os.getenv("CONTEXT_TOKEN_BUDGET", "1900"))
LOW_RAM_GB = float(os.getenv("LOW_RAM_GB", "1.0"))
MAX_QUESTION_CHARS = 1000


os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
