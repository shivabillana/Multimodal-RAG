from pathlib import Path
import os
from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent

RAW_PDF_DIR = PROJECT_ROOT/"data"/"raw_pdfs"
PAGE_IMAGE_DIR = PROJECT_ROOT/"data"/"page_images"
EXTRACTED_TEXT_DIR = PROJECT_ROOT/"data"/"extracted_text"
PAGES_JSON = PROJECT_ROOT/"data"/"pages.json"
CHUNKS_JSON = PROJECT_ROOT/"data"/"chunks.json"
DATA_ROOT = PROJECT_ROOT / "data"

EMBEDDINGS_NPY = PROJECT_ROOT / "data" / "embeddings.npy"
EMBEDDING_IDS_JSON = PROJECT_ROOT / "data" / "embedding_ids.json"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_MAX_TOKENS = 512   # bge-small's max input length

def resolve_data_path(relative_path: str) -> Path:
    """Convert a relative data path (as stored in JSON) to an absolute local Path.

    In production this would return an S3 URL or a mounted volume path instead,
    but the calling code doesn't need to change.
    """
    return DATA_ROOT / relative_path

PDF_CORPUS = {
    "nvidia_fy24.pdf":"FY2024",
    "nvidia_fy25.pdf":"FY2025",
    "nvidia_fy26.pdf":"FY2026",
}

PAGE_IMAGE_ZOOM = 2.0

CHUNK_TARGET_CHARS = 1400
CHUNK_OVERLAP_CHARS = 175

# Qdrant Cloud
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = "Multimodal_Retrieval_Augmented_Generation"
QDRANT_UPSERT_BATCH_SIZE = 200

# Fail fast if credentials are missing.
if not QDRANT_URL or not QDRANT_API_KEY:
    raise RuntimeError(
        "QDRANT_URL and QDRANT_API_KEY must be set in .env "
        "(see https://cloud.qdrant.io/ to get them)"
    )

# Retrieval
RETRIEVAL_TOP_K = 5
MAX_IMAGES_PER_QUERY = 5
MIN_SCORE_THRESHOLD = 0.5  # below this, refuse to answer

# Query prefix required by bge-small for query embeddings
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# LLM Provider — swap providers by changing LLM_PROVIDER in .env
# Supported: "openai", "groq", "gemini"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")

if LLM_PROVIDER == "openai":
    LLM_BASE_URL = None  # SDK default
    LLM_API_KEY = os.getenv("OPENAI_API_KEY")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
elif LLM_PROVIDER == "groq":
    LLM_BASE_URL = "https://api.groq.com/openai/v1"
    LLM_API_KEY = os.getenv("GROQ_API_KEY")
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.6-27b")  # vision-capable
elif LLM_PROVIDER == "gemini":
    LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    LLM_API_KEY = os.getenv("GEMINI_API_KEY")
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
else:
    raise RuntimeError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")

if not LLM_API_KEY:
    raise RuntimeError(
        f"API key for provider '{LLM_PROVIDER}' is missing. "
        f"Set the appropriate *_API_KEY in .env."
    )
