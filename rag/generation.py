import re
import time
from typing import List

from ingestion.config import (
    MAX_IMAGES_PER_QUERY,
    MIN_SCORE_THRESHOLD,
    LLM_MODEL,
    resolve_data_path,
)
from rag.models import RetrievalResult, Citation, GenerationResult
from rag import llm_client, retrieval


SYSTEM_PROMPT = """You are a financial analyst answering questions about NVIDIA's 10-K annual reports.

Rules:
- Use ONLY the information in the text chunks and page images provided below.
- If the answer is not in the provided material, say "I don't have that information in the provided documents." Do NOT invent numbers or facts.
- When citing a specific piece of information, use bracket references like [1] or [2] that match the numbered chunks below.
- Numbers matter. Read them carefully from tables and charts in the page images. Prefer the page image over the extracted text when they disagree, because tables often extract messily.
- Be concise but complete. Cite every claim.
"""

SYSTEM_PROMPT_TEXT_ONLY = """You are a financial analyst answering questions about NVIDIA's 10-K annual reports.

Rules:
- Use ONLY the information in the text chunks provided below.
- If the answer is not in the provided material, say "I don't have that information in the provided documents." Do NOT invent numbers or facts.
- When citing a specific piece of information, use bracket references like [1] or [2] that match the numbered chunks below.
- Numbers matter. Read them carefully from the extracted text.
- Be concise but complete. Cite every claim.
"""


def _format_chunks_for_prompt(results: List[RetrievalResult]) -> str:
    """Turn retrieved chunks into a numbered text block for the prompt.

    Format:
        [1] Source: nvidia_fy24.pdf, FY2024, page 36
            <chunk text>

        [2] Source: nvidia_fy24.pdf, FY2024, page 45
            <chunk text>
    """
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(
            f"[{i}] Source: {r.source_doc}, {r.fiscal_year}, page {r.page_number}\n"
            f"    {r.text}"
        )
    return "\n\n".join(lines)


def _load_image_bytes(image_paths: List[str]) -> List[bytes]:
    """Read PNG bytes from disk for each relative image path.

    Uses resolve_data_path() so the same code works locally and in production
    (where images might come from S3 or a different mount point).
    """
    image_bytes = []
    for rel_path in image_paths:
        full_path = resolve_data_path(rel_path)
        image_bytes.append(full_path.read_bytes())
    return image_bytes


def _extract_citations(
    answer: str,
    results: List[RetrievalResult],
) -> List[Citation]:
    """Find [N] or [N, M] markers in the answer, map them back to results."""
    seen = set()
    indices_in_order = []

    # Match brackets containing one or more comma-separated numbers.
    # Examples: [1]  [1, 3]  [1,3,5]
    for match in re.finditer(r"\[([\d,\s]+)\]", answer):
        for num_str in match.group(1).split(","):
            num_str = num_str.strip()
            if not num_str.isdigit():
                continue
            idx = int(num_str)
            if idx not in seen:
                seen.add(idx)
                indices_in_order.append(idx)

    citations = []
    for idx in indices_in_order:
        if 1 <= idx <= len(results):
            r = results[idx - 1]
            citations.append(Citation(
                index=idx,
                chunk_id=r.chunk_id,
                source_doc=r.source_doc,
                fiscal_year=r.fiscal_year,
                page_number=r.page_number,
            ))
    return citations


def answer_question(
    question: str,
    top_k: int = None,
) -> GenerationResult:
    """End-to-end: retrieve, generate, return structured result.

    This is the main entry point for the RAG pipeline. FastAPI's /query
    endpoint will call this and return the result as JSON.
    """
    t0 = time.time()

    # Auto-detect fiscal year in query and apply as filter
    fy = retrieval.detect_fiscal_year(question)
    if fy:
        retrieved = retrieval.retrieve(question, top_k=top_k, fiscal_year=fy) if top_k \
            else retrieval.retrieve(question, fiscal_year=fy)
    else:
        retrieved = retrieval.retrieve(question, top_k=top_k) if top_k \
            else retrieval.retrieve(question)

    # --- Check if we have anything useful ---
    if not retrieved:
        return GenerationResult(
            question=question,
            answer="I couldn't find anything relevant in the documents.",
            model=LLM_MODEL,
            latency_ms=int((time.time() - t0) * 1000),
            refused=True,
            refusal_reason="No retrieval results",
        )

    top_score = retrieved[0].score
    if top_score < MIN_SCORE_THRESHOLD:
        return GenerationResult(
            question=question,
            answer="I don't have information about that in the provided documents.",
            retrieved=retrieved,  # keep for debugging
            model=LLM_MODEL,
            latency_ms=int((time.time() - t0) * 1000),
            refused=True,
            refusal_reason=f"Top score {top_score:.3f} below threshold {MIN_SCORE_THRESHOLD}",
        )

    # --- Prepare page images (dedupe, cap at MAX_IMAGES_PER_QUERY) ---
    unique_image_paths = retrieval.dedupe_by_page(retrieved)[:MAX_IMAGES_PER_QUERY]
    image_bytes_list = _load_image_bytes(unique_image_paths)

    # --- Build prompt ---
    chunks_block = _format_chunks_for_prompt(retrieved)
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"Question: {question}\n\n"
        f"Retrieved text chunks:\n{chunks_block}\n\n"
        f"Attached are {len(image_bytes_list)} page image(s) corresponding to the "
        f"pages referenced above. Read numbers directly from these images when needed."
    )

    # --- Call LLM ---
    llm_resp = llm_client.generate_with_images(prompt, image_bytes_list,temperature=0.0)
    answer = llm_resp.text

    # --- Extract citations from the answer ---
    citations = _extract_citations(answer, retrieved)

    return GenerationResult(
    question=question,
    answer=answer,
    citations=citations,
    retrieved=retrieved,
    model=LLM_MODEL,
    latency_ms=int((time.time() - t0) * 1000),
    prompt_tokens=llm_resp.prompt_tokens,
    completion_tokens=llm_resp.completion_tokens,
    cost_usd=llm_resp.cost_usd,
)

def answer_question_text_only(
    question: str,
    top_k: int = None,
) -> GenerationResult:
    """Text-only baseline: same retrieval, same LLM, but NO page images.

    Used for the eval to isolate the value added by the multimodal (image) path.
    Every design decision is identical to answer_question() EXCEPT:
      - No page images are loaded or attached.
      - The prompt doesn't mention page images.
      - Uses generate_text_only() instead of generate_with_images().

    Retrieval is intentionally identical (same vector search, same top_k) so
    that any accuracy difference is attributable purely to the image channel.
    """
    t0 = time.time()

    # Auto-detect fiscal year in query and apply as filter
    fy = retrieval.detect_fiscal_year(question)
    if fy:
        retrieved = retrieval.retrieve(question, top_k=top_k, fiscal_year=fy) if top_k \
            else retrieval.retrieve(question, fiscal_year=fy)
    else:
        retrieved = retrieval.retrieve(question, top_k=top_k) if top_k \
            else retrieval.retrieve(question)

    # --- Empty result guard ---
    if not retrieved:
        return GenerationResult(
            question=question,
            answer="I couldn't find anything relevant in the documents.",
            model=LLM_MODEL,
            latency_ms=int((time.time() - t0) * 1000),
            refused=True,
            refusal_reason="No retrieval results",
        )

    # --- Score threshold guard ---
    top_score = retrieved[0].score
    if top_score < MIN_SCORE_THRESHOLD:
        return GenerationResult(
            question=question,
            answer="I don't have information about that in the provided documents.",
            retrieved=retrieved,
            model=LLM_MODEL,
            latency_ms=int((time.time() - t0) * 1000),
            refused=True,
            refusal_reason=f"Top score {top_score:.3f} below threshold {MIN_SCORE_THRESHOLD}",
        )

    # --- Build prompt (no image references) ---
    chunks_block = _format_chunks_for_prompt(retrieved)
    prompt = (
        f"{SYSTEM_PROMPT_TEXT_ONLY}\n\n"
        f"Question: {question}\n\n"
        f"Retrieved text chunks:\n{chunks_block}"
    )

    # --- Call LLM (text-only) ---
    llm_resp = llm_client.generate_text_only(prompt, temperature=0.0)
    answer = llm_resp.text

    # --- Extract citations (same regex logic) ---
    citations = _extract_citations(answer, retrieved)

    return GenerationResult(
        question=question,
        answer=answer,
        citations=citations,
        retrieved=retrieved,
        model=LLM_MODEL,
        latency_ms=int((time.time() - t0) * 1000),
        prompt_tokens=llm_resp.prompt_tokens,
        completion_tokens=llm_resp.completion_tokens,
        cost_usd=llm_resp.cost_usd,
    )