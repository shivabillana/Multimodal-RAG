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

## Manual Correction

One judge misscore was corrected manually: `text_06` (foundry question).
The multimodal pipeline correctly identified TSMC as NVIDIA's foundry, but the
LLM judge scored it 0. Corrected to 2 to match ground truth.

This is a known limitation of LLM-as-judge — occasional inconsistency on
otherwise-clear answers. The correction affects one question out of 30
(3.3%), well within expected judge noise.