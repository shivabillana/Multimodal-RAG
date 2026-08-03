from typing import Literal, Optional
from pydantic import BaseModel, Field


# Only these three category values are valid. Literal type makes Pydantic
# reject typos like "visusal" or "chart" immediately at load time.
Category = Literal["visual", "table", "text"]


class GoldenQuestion(BaseModel):
    """One entry from golden.json.

    Every question the eval will run against.
    """
    question_id: str = Field(..., description="Unique ID, e.g. 'visual_01'")
    category: Category = Field(..., description="visual, table, or text")
    question: str = Field(..., min_length=1)
    ground_truth: str = Field(..., min_length=1)
    source_doc: str = Field(..., description="Which PDF this question is from")

    # Optional — some questions we didn't nail down a specific page for.
    # If present, we can compute a retrieval hit-rate metric.
    source_page: Optional[int] = Field(default=None, ge=1)

    # Optional working notes — for you only, ignored by code.
    notes: Optional[str] = None


class JudgeResult(BaseModel):
    """Output of the LLM-as-judge on one (question, ground_truth, predicted) triple.

    score: 0 = wrong, 1 = partial, 2 = fully correct.
    reasoning: brief explanation of why the judge assigned that score.
    """
    score: int = Field(..., ge=0, le=2, description="0, 1, or 2")
    reasoning: str = Field(..., min_length=1)
    cost_usd: float = Field(default=0.0, ge=0.0)


class EvalRow(BaseModel):
    """One row of the results CSV — everything about one question's eval run.

    Contains inputs (question, ground_truth), both pipeline outputs,
    both judge scores, and retrieval metadata for debugging.
    """
    # Question metadata
    question_id: str
    category: Category
    question: str
    ground_truth: str
    source_doc: str
    source_page: Optional[int] = None

    # Multimodal pipeline
    answer_mm: str
    score_mm: int = Field(..., ge=0, le=2)
    reasoning_mm: str
    refused_mm: bool = False

    # Text-only pipeline
    answer_text: str
    score_text: int = Field(..., ge=0, le=2)
    reasoning_text: str
    refused_text: bool = False

    # Retrieval metadata (helpful for diagnosing where errors originate)
    top_retrieved_page: Optional[int] = Field(
        default=None,
        description="Page number of the top-1 retrieval result"
    )
    top_retrieved_doc: Optional[str] = Field(
        default=None,
        description="Source doc of the top-1 retrieval result"
    )
    retrieval_hit: Optional[bool] = Field(
        default=None,
        description="True if source_page appeared in top-k retrievals (None if source_page unknown)"
    )

    # Latency & model info for logging
    latency_ms_mm: int
    latency_ms_text: int
    model: str

    # Cost tracking (sum of answer + judge costs for each pipeline)
    cost_mm_usd: float = Field(default=0.0, ge=0.0)
    cost_text_usd: float = Field(default=0.0, ge=0.0)
    cost_judge_mm_usd: float = Field(default=0.0, ge=0.0)
    cost_judge_text_usd: float = Field(default=0.0, ge=0.0)

