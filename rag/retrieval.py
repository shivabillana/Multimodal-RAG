from typing import List, Optional
from functools import lru_cache
import re

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from ingestion.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    EMBEDDING_MODEL_NAME,
    BGE_QUERY_PREFIX,
    RETRIEVAL_TOP_K,
)
from rag.models import RetrievalResult


# Module-level cached instances. Loading the embedding model takes ~2s
# and connecting to Qdrant costs a round-trip — we don't want to do
# either on every query. lru_cache with maxsize=1 makes them singletons.
@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    """Load the bge-small model once, reuse forever."""
    print(f"[retrieval] Loading {EMBEDDING_MODEL_NAME}...")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_client() -> QdrantClient:
    """Connect to Qdrant Cloud once, reuse forever."""
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def embed_query(question: str) -> List[float]:
    """Embed a query string with the bge query prefix.

    Returns a Python list (not numpy array) because that's what the
    Qdrant client wants for the query vector.
    """
    model = _get_model()
    prefixed = f"{BGE_QUERY_PREFIX}{question}"
    vector = model.encode(
        prefixed,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vector.tolist()


def _build_filter(
    fiscal_year: Optional[str] = None,
    source_doc: Optional[str] = None,
) -> Optional[Filter]:
    """Build a Qdrant filter from optional metadata constraints.

    Returns None if no filters — Qdrant treats None as 'no filter'.
    """
    conditions = []
    if fiscal_year:
        conditions.append(FieldCondition(
            key="fiscal_year",
            match=MatchValue(value=fiscal_year),
        ))
    if source_doc:
        conditions.append(FieldCondition(
            key="source_doc",
            match=MatchValue(value=source_doc),
        ))

    if not conditions:
        return None
    return Filter(must=conditions)


def retrieve(
    question: str,
    top_k: int = RETRIEVAL_TOP_K,
    fiscal_year: Optional[str] = None,
    source_doc: Optional[str] = None,
) -> List[RetrievalResult]:
    """Retrieve the top-k most similar chunks for a question.

    Args:
        question: user's natural-language query.
        top_k: how many chunks to return.
        fiscal_year: optional filter, e.g. "FY2024".
        source_doc: optional filter, e.g. "nvidia_fy24.pdf".

    Returns:
        List of RetrievalResult, sorted by score descending.
    """
    query_vec = embed_query(question)
    client = _get_client()

    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vec,
        limit=top_k,
        with_payload=True,
        query_filter=_build_filter(fiscal_year, source_doc),
    )

    results = []
    for point in response.points:
        p = point.payload
        results.append(RetrievalResult(
            chunk_id=p["chunk_id"],
            source_doc=p["source_doc"],
            fiscal_year=p["fiscal_year"],
            page_number=p["page_number"],
            text=p["text"],
            image_path=p["image_path"],
            score=point.score,
        ))
    return results


def dedupe_by_page(results: List[RetrievalResult]) -> List[str]:
    """Extract unique image paths preserving retrieval order.

    Multiple retrieved chunks can share a page (and thus an image).
    We only want to send each page image to the LLM once.
    """
    seen = set()
    unique_paths = []
    for r in results:
        if r.image_path not in seen:
            seen.add(r.image_path)
            unique_paths.append(r.image_path)
    return unique_paths

def detect_fiscal_year(question: str) -> Optional[str]:
    """Detect fiscal year mentions in the query and return the matching FY label.
    
    Handles: 'FY24', 'FY2024', 'fiscal 2024', 'fiscal year 2024', 'in 2024'.
    Returns None if no year is mentioned (retrieval will span all years).
    """
    q = question.lower()
    for year in ["2024", "2025", "2026"]:
        short = year[-2:]
        patterns = [
            f"fy{short}",           # FY24
            f"fy{year}",            # FY2024
            f"fiscal {year}",       # fiscal 2024
            f"fiscal year {year}",  # fiscal year 2024
        ]
        if any(pat in q for pat in patterns):
            return f"FY{year}"
    return None