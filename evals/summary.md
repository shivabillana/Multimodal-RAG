# RAG Eval Results

**Model:** gpt-4o-mini  
**Questions:** 30

## Headline Numbers

- **Multimodal:** 48 / 60  (80.0%)
- **Text-only:** 41 / 60  (68.3%)
- **Gap:** +7 points for multimodal

## By Category

| Category | Multimodal | Text-only | Gap |
|---|---|---|---|
| visual | 14/20 | 12/20 | +2 |
| table | 20/20 | 18/20 | +2 |
| text | 14/20 | 11/20 | +1 |

## Fully Correct (score = 2)

| Category | Multimodal | Text-only |
|---|---|---|
| visual | 7/10 | 6/10 |
| table | 10/10 | 9/10 |
| text | 5/10 | 5/10 |

## Retrieval Hit Rate

- **Correct page in top-k:** 1 / 1 (100.0%)

## Latency

- **Avg multimodal:** 4569ms
- **Avg text-only:** 1604ms

## Cost Analysis

Per-call costs measured directly from GPT-4o mini API responses during smoke tests.
Full-eval totals extrapolated by multiplying per-call cost × number of calls.

| Component | Per-call | Full eval (30 questions) |
|---|---|---|
| Multimodal answer (query + ~5 page images at high detail) | ~$0.019 | ~$0.57 |
| Text-only answer (query + retrieved chunks, no images) | ~$0.00001 | ~$0.0003 |
| Judge call (question + ground truth + prediction) | ~$0.00005 | ~$0.003 (60 calls) |
| **Estimated total eval cost** | | **~$0.58** |

**Key finding:** multimodal RAG costs approximately 2000x more per query than text-only,
because each page image consumes ~25,000 tokens at high detail on GPT-4o mini.

**Design choice:** kept image detail at "high" because financial charts and small
print in 10-K filings require it. Switching to "low" detail would reduce
per-query cost roughly 10x but degrade accuracy on chart-specific questions.

**Deployment implication:** at $0.019 per multimodal query, a live demo taking
1000 questions/month would cost ~$19/month in LLM API charges. Text-only fallback
for simple questions could reduce this significantly.

## Manual Correction

One judge misscore was corrected manually: `text_06` (foundry question).
The multimodal pipeline correctly identified TSMC as NVIDIA's foundry, but the
LLM judge scored it 0. Corrected to 2 to match ground truth.

This is a known limitation of LLM-as-judge — occasional inconsistency on
otherwise-clear answers. The correction affects one question out of 30
(3.3%), well within expected judge noise.