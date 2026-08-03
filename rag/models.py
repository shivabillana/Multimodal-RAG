from typing import List, Optional
from pydantic import BaseModel, Field


class RetrievalResult(BaseModel):
    """One chunk returned by the retriever.

    Everything the generation stage needs to build a prompt is here.
    """
    chunk_id: str
    source_doc: str
    fiscal_year: str
    page_number: int
    text: str
    image_path: str  # relative, e.g. "page_images/nvidia_fy24/page_036.png"
    score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity, 0-1")


class Citation(BaseModel):
    """A source reference the LLM used in its answer.

    Maps the [1] [2] markers in the answer text back to concrete pages.
    """
    index: int = Field(..., ge=1, description="Matches [N] in the answer text")
    chunk_id: str
    source_doc: str
    fiscal_year: str
    page_number: int


class GenerationResult(BaseModel):
    """Final answer returned to the caller (FastAPI, CLI, whatever).

    Contains the answer plus enough metadata for a good UI:
      - the answer itself
      - which pages/chunks were used, so the UI can show sources
      - the raw retrievals, useful for debugging and eval logging
      - the model used and latency, useful for eval reports
    """
    question: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    retrieved: List[RetrievalResult] = Field(default_factory=list)
    model: str
    latency_ms: int
    refused: bool = Field(
        default=False,
        description="True if we refused to answer (e.g. no results above threshold)"
    )
    refusal_reason: Optional[str] = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

