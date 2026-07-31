from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ingestion.config import LLM_MODEL,EMBEDDING_MODEL_NAME,PDF_CORPUS
from rag.generation import answer_question
from rag.models import GenerationResult
from api.models import QueryRequest, InfoResponse

app = FastAPI(
    title = "NVIDIA 10-K Multimodal RAG",
    description="Ask question about NVIDIA's FY2024-FY2026 10-K filings. "
                "Uses multimodal RAG (text + page images) via bge-small + Qdrant + GPT-4o mini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET","POST"],
    allow_headers=["*"],
    )

@app.get("/",tags=["health"])
def health_check() -> dict:
    """Liveness probe. App Runner hits this to verify the container is up."""
    return {"status":"ok"}

@app.get("/info",response_model=InfoResponse, tags=["metadata"])
def info()->InfoResponse:
    """Service metadata - model choices, corpus, headline eval numbers."""
    return InfoResponse(
        llm_model = LLM_MODEL,
        embedding_model = EMBEDDING_MODEL_NAME,
        corpus = list(PDF_CORPUS.keys()),
        eval_headline = "Multimodal 48/60 (80%) vs text-only 41/60 (60%) on 30-question golden set",
    )


@app.post("/query", response_model=GenerationResult, tags=["rag"])
def query(req: QueryRequest) -> GenerationResult:
    """Answer a question about the NVIDIA 10-K corpus.

    Full pipeline: query embedding → Qdrant retrieval (with fiscal-year filter)
    → GPT-4o mini generation with page images → structured answer with citations.

    Returns a GenerationResult carrying the answer, citations, retrieved
    chunks (for debugging), and latency/model metadata.
    """
    try:
        result = answer_question(req.question, top_k=req.top_k)
        return result
    except Exception as e:
        # Any pipeline failure returns a 500 with the error message.
        # In production you'd want structured error responses + logging,
        # but for a demo this is enough.
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {e}")