"""
Eval runner: measures multimodal vs text-only RAG performance on the golden dataset.

Reads: evals/golden.json (30 questions with ground truths)
Writes:
    evals/results.csv    — one row per question, full detail
    evals/summary.md     — headline numbers, ready to paste into README

For each question:
    1. Run multimodal pipeline → answer_mm
    2. Run text-only pipeline → answer_text
    3. Judge both against the ground truth → score_mm, score_text
    4. Record retrieval metadata (top page, hit correct page?)

Rate limiting: Gemini free tier is 15 requests/min. Each question does 4 calls
(2 answer + 2 judge), so 4 questions/min max. We sleep between questions to
stay under the limit. 30 questions ≈ 8-10 min total.
"""

import csv
import json
import time
from pathlib import Path
from typing import List

from ingestion.config import LLM_MODEL
from rag.generation import answer_question, answer_question_text_only
from evals.judge import judge
from evals.models import GoldenQuestion, EvalRow


GOLDEN_JSON = Path("evals/golden.json")
RESULTS_CSV = Path("evals/results.csv")
SUMMARY_MD = Path("evals/summary.md")

# Sleep between questions to stay under Gemini's 15 RPM free-tier limit.
# 4 calls per question → 15s between questions gives ~4 calls/15s = 16 RPM.
# Bump to 20s if you hit rate limit errors.
SLEEP_BETWEEN_QUESTIONS_SEC = 2


def load_golden() -> List[GoldenQuestion]:
    """Load and validate golden.json."""
    raw = json.loads(GOLDEN_JSON.read_text(encoding="utf-8"))
    return [GoldenQuestion(**item) for item in raw]


def evaluate_one(q: GoldenQuestion) -> EvalRow:
    """Run both pipelines against one question, judge both, return an EvalRow."""
    print(f"\n[{q.question_id}] ({q.category}) {q.question[:80]}...")

    # --- Multimodal ---
    mm = answer_question(q.question)
    print(f"  MM ({mm.latency_ms}ms): {mm.answer[:100]}...")

    # --- Text-only ---
    text = answer_question_text_only(q.question)
    print(f"  TX ({text.latency_ms}ms): {text.answer[:100]}...")

    # --- Judge both ---
    print(f"  Judging MM...", end=" ", flush=True)
    j_mm = judge(q.question, q.ground_truth, mm.answer)
    print(f"score={j_mm.score}")

    print(f"  Judging TX...", end=" ", flush=True)
    j_text = judge(q.question, q.ground_truth, text.answer)
    print(f"score={j_text.score}")

    # --- Retrieval metadata ---
    top_page = mm.retrieved[0].page_number if mm.retrieved else None
    top_doc = mm.retrieved[0].source_doc if mm.retrieved else None
    retrieval_hit = None
    if q.source_page is not None and mm.retrieved:
        # Check if the correct page appears anywhere in top-k retrievals
        # (and matches the correct source doc, since page 40 exists in all three PDFs)
        retrieval_hit = any(
            r.page_number == q.source_page and r.source_doc == q.source_doc
            for r in mm.retrieved
        )

    return EvalRow(
        question_id=q.question_id,
        category=q.category,
        question=q.question,
        ground_truth=q.ground_truth,
        source_doc=q.source_doc,
        source_page=q.source_page,
        answer_mm=mm.answer,
        score_mm=j_mm.score,
        reasoning_mm=j_mm.reasoning,
        refused_mm=mm.refused,
        answer_text=text.answer,
        score_text=j_text.score,
        reasoning_text=j_text.reasoning,
        refused_text=text.refused,
        top_retrieved_page=top_page,
        top_retrieved_doc=top_doc,
        retrieval_hit=retrieval_hit,
        latency_ms_mm=mm.latency_ms,
        latency_ms_text=text.latency_ms,
        model=LLM_MODEL,
        cost_mm_usd=mm.cost_usd,
        cost_text_usd=text.cost_usd,
        cost_judge_mm_usd=j_mm.cost_usd,
        cost_judge_text_usd=j_text.cost_usd,
    )


def save_csv(rows: List[EvalRow]) -> None:
    """Write all rows to a CSV file with a stable column order."""
    # Column order matters for readability — put IDs and scores first,
    # long text fields (answers, reasoning) at the end.
    columns = [
    "question_id", "category", "source_doc", "source_page",
    "score_mm", "score_text",
    "refused_mm", "refused_text",
    "retrieval_hit", "top_retrieved_doc", "top_retrieved_page",
    "latency_ms_mm", "latency_ms_text", "model",
    "cost_mm_usd", "cost_text_usd", "cost_judge_mm_usd", "cost_judge_text_usd",
    "question", "ground_truth",
    "answer_mm", "reasoning_mm",
    "answer_text", "reasoning_text",
]

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())

    print(f"\nSaved {len(rows)} rows to {RESULTS_CSV}")


def compute_summary(rows: List[EvalRow]) -> str:
    """Build a markdown summary of the results."""
    lines = []
    lines.append("# RAG Eval Results\n")
    lines.append(f"**Model:** {rows[0].model if rows else 'n/a'}  ")
    lines.append(f"**Questions:** {len(rows)}\n")

    # Overall totals — each question is scored 0/1/2, so max = 2 * len(rows)
    total_mm = sum(r.score_mm for r in rows)
    total_text = sum(r.score_text for r in rows)
    max_score = 2 * len(rows)

    lines.append("## Headline Numbers\n")
    lines.append(f"- **Multimodal:** {total_mm} / {max_score}  ({total_mm / max_score * 100:.1f}%)")
    lines.append(f"- **Text-only:** {total_text} / {max_score}  ({total_text / max_score * 100:.1f}%)")
    lines.append(f"- **Gap:** +{total_mm - total_text} points for multimodal\n")

    # Per-category breakdown
    lines.append("## By Category\n")
    lines.append("| Category | Multimodal | Text-only | Gap |")
    lines.append("|---|---|---|---|")
    for cat in ["visual", "table", "text"]:
        cat_rows = [r for r in rows if r.category == cat]
        if not cat_rows:
            continue
        mm_score = sum(r.score_mm for r in cat_rows)
        tx_score = sum(r.score_text for r in cat_rows)
        cat_max = 2 * len(cat_rows)
        lines.append(
            f"| {cat} | {mm_score}/{cat_max} | {tx_score}/{cat_max} | +{mm_score - tx_score} |"
        )
    lines.append("")

    # Perfect-answer counts (score == 2)
    lines.append("## Fully Correct (score = 2)\n")
    lines.append("| Category | Multimodal | Text-only |")
    lines.append("|---|---|---|")
    for cat in ["visual", "table", "text"]:
        cat_rows = [r for r in rows if r.category == cat]
        if not cat_rows:
            continue
        mm_perfect = sum(1 for r in cat_rows if r.score_mm == 2)
        tx_perfect = sum(1 for r in cat_rows if r.score_text == 2)
        lines.append(f"| {cat} | {mm_perfect}/{len(cat_rows)} | {tx_perfect}/{len(cat_rows)} |")
    lines.append("")

    # Retrieval hit rate (only for questions with known source_page)
    rows_with_page = [r for r in rows if r.source_page is not None and r.retrieval_hit is not None]
    if rows_with_page:
        hits = sum(1 for r in rows_with_page if r.retrieval_hit)
        lines.append("## Retrieval Hit Rate\n")
        lines.append(
            f"- **Correct page in top-k:** {hits} / {len(rows_with_page)} "
            f"({hits / len(rows_with_page) * 100:.1f}%)\n"
        )

    # Latency
    avg_mm_latency = sum(r.latency_ms_mm for r in rows) / len(rows)
    avg_text_latency = sum(r.latency_ms_text for r in rows) / len(rows)
    lines.append("## Latency\n")
    lines.append(f"- **Avg multimodal:** {avg_mm_latency:.0f}ms")
    lines.append(f"- **Avg text-only:** {avg_text_latency:.0f}ms")

    # Cost analysis
    total_mm_cost = sum(r.cost_mm_usd for r in rows)
    total_tx_cost = sum(r.cost_text_usd for r in rows)
    total_judge_cost = sum(r.cost_judge_mm_usd + r.cost_judge_text_usd for r in rows)
    total_all = total_mm_cost + total_tx_cost + total_judge_cost

    lines.append("\n## Cost Analysis\n")
    lines.append(f"- **Total eval cost:** ${total_all:.4f}")
    lines.append(f"- **Multimodal answers:** ${total_mm_cost:.4f} (avg ${total_mm_cost/len(rows):.4f}/query)")
    lines.append(f"- **Text-only answers:** ${total_tx_cost:.4f} (avg ${total_tx_cost/len(rows):.4f}/query)")
    lines.append(f"- **Judge calls (both pipelines):** ${total_judge_cost:.4f}")
    if total_tx_cost > 0:
        ratio = total_mm_cost / total_tx_cost
        lines.append(f"- **Multimodal is {ratio:.1f}x more expensive** than text-only (due to image tokens)\n")

    return "\n".join(lines)


def run_all() -> None:
    """Main entry point: run eval on all golden questions, save results."""
    questions = load_golden()
    print(f"Loaded {len(questions)} golden questions\n")
    print(f"Estimated runtime: ~{len(questions) * (SLEEP_BETWEEN_QUESTIONS_SEC + 25) / 60:.0f} min "
          f"(4 calls per question)\n")

    rows: List[EvalRow] = []
    start = time.time()

    for i, q in enumerate(questions):
        try:
            row = evaluate_one(q)
            rows.append(row)
        except Exception as e:
            print(f"  ERROR: {e}")
            # Continue with next question rather than aborting entire eval
            continue

        # Rate limit: sleep between questions (except after the last one)
        if i < len(questions) - 1:
            print(f"  Sleeping {SLEEP_BETWEEN_QUESTIONS_SEC}s...")
            time.sleep(SLEEP_BETWEEN_QUESTIONS_SEC)

    # Save results
    save_csv(rows)

    # Print + save summary
    summary = compute_summary(rows)
    SUMMARY_MD.write_text(summary, encoding="utf-8")

    elapsed = (time.time() - start) / 60
    print(f"\n{'=' * 70}")
    print(f"Eval complete in {elapsed:.1f} min.")
    print(f"{'=' * 70}\n")
    print(summary)
    print(f"\nDetailed results: {RESULTS_CSV}")
    print(f"Summary: {SUMMARY_MD}")


if __name__ == "__main__":
    run_all()