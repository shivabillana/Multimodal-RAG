from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Payload for POST /query."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural-language question about NVIDIA's 10-K filings"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many chunks to retrieve (max 10)"
    )


class InfoResponse(BaseModel):
    """Payload for GET /info."""
    service: str = "NVIDIA 10-K Multimodal RAG"
    llm_model: str
    embedding_model: str
    corpus: list[str]
    chunks_indexed: int | None = None
    eval_headline: str