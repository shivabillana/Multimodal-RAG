"""
LLM-as-judge scorer.

Given a question, the ground truth answer, and a predicted answer,
uses Gemini to score the prediction on a 0/1/2 scale.

Score meanings:
  0 = wrong, or refuses when it shouldn't
  1 = partially correct (some facts right, others wrong or missing)
  2 = fully correct (matches all key facts)

Judge is deliberately given the ground truth so it can compare directly
rather than needing to know the domain itself. This is standard practice
for LLM-as-judge evals — it's a comparison task, not a knowledge task.
"""

import json
import re
import time

from rag import llm_client
from evals.models import JudgeResult


JUDGE_PROMPT = """You are evaluating an answer to a financial question about NVIDIA's 10-K filings.

You will compare a predicted answer against the ground truth. Score on this scale:

- 2 = FULLY CORRECT. The key facts in the ground truth are present in the prediction. Minor differences in wording, formatting, or precision are ACCEPTABLE (e.g. "$60.9 billion" and "$60,922 million" are the same number; "approximately 13%" and "13%" are equivalent). Extra correct information does not lower the score.
- 1 = PARTIALLY CORRECT. Some of the ground truth facts are present, but others are missing, wrong, or the numbers are meaningfully different (not just rounded).
- 0 = INCORRECT. The prediction has wrong numbers, contradicts the ground truth, or refuses to answer when the ground truth clearly answers it.

Rules for scoring:
1. Numbers that round to the same value = same number. Do NOT penalize rounding.
2. Presenting the same fact in different units (millions vs billions) = same fact.
3. If the prediction gives the correct answer plus extra correct context, that is still a 2.
4. If the prediction says "I don't have that information" but the ground truth is a real fact, score 0.
5. Do NOT infer "truncation" from the input strings. Judge what is stated.

Question: {question}

Ground truth: {ground_truth}

Predicted answer: {predicted}

Return ONLY a JSON object in this exact format, with no other text before or after:
{{"score": 0, "reasoning": "<one sentence explaining the score>"}}

The score field must be exactly 0, 1, or 2.
"""

def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of the LLM's response.

    Gemini sometimes wraps JSON in ```json ... ``` fences or adds preamble
    despite instructions. This function tries several strategies:
      1. Direct parse (if the LLM was well-behaved).
      2. Strip markdown code fences and retry.
      3. Find the outermost {...} span by counting braces (handles nested).

    Raises ValueError if no valid JSON found after all strategies.
    """
    text = text.strip()

    # Strategy 1: try direct JSON parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: strip common markdown fences
    stripped = re.sub(r"^```(?:json)?\s*", "", text)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Strategy 3: brace-count to find the first balanced {...} span.
    # This handles cases where the LLM adds preamble like "Here is the JSON:\n{...}"
    start = stripped.find("{")
    if start == -1:
        raise ValueError(f"No opening brace found in judge response: {stripped[:200]!r}")

    depth = 0
    for i in range(start, len(stripped)):
        if stripped[i] == "{":
            depth += 1
        elif stripped[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = stripped[start:i + 1]
                return json.loads(candidate)

    raise ValueError(f"Unbalanced braces in judge response: {stripped[:200]!r}")


def judge(
    question: str,
    ground_truth: str,
    predicted: str,
    max_retries: int = 1,
) -> JudgeResult:
    """Score one predicted answer against the ground truth.

    Args:
        question: the original question.
        ground_truth: the correct answer from golden.json.
        predicted: what the RAG pipeline actually produced.
        max_retries: if JSON parsing fails, how many times to retry the LLM call.

    Returns:
        JudgeResult with score (0/1/2) and reasoning.

    If parsing fails even after retries, returns score=0 with a reasoning
    string explaining the parse failure — the eval continues, this question
    counts as 0, and you can inspect the log to see what happened.
    """
    prompt = JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        predicted=predicted,
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            llm_resp = llm_client.generate_text_only(prompt, temperature=0.0)
            parsed = _extract_json(llm_resp.text)
            return JudgeResult(
                score=int(parsed["score"]),
                reasoning=str(parsed["reasoning"]),
                cost_usd=llm_resp.cost_usd,
            )
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_error = str(e)
            # Retry with a small delay to avoid hammering the API on transient issues
            time.sleep(1)
            continue

    # All retries failed — return a defensive 0 with explanation.
    # This keeps the eval running rather than crashing on one bad judge call.
    return JudgeResult(
        score=0,
        reasoning=f"[Judge parse error after {max_retries + 1} attempts: {last_error}]",
    )