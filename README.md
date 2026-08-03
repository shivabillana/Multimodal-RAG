```markdown
# NVIDIA 10-K Multimodal RAG

[![tests](https://github.com/shivabillana/Multimodal-RAG/actions/workflows/tests.yml/badge.svg)](https://github.com/shivabillana/Multimodal-RAG/actions/workflows/tests.yml)

Retrieval-Augmented Generation over NVIDIA's fiscal year 2024, 2025, and 2026 10-K annual reports. Ask natural-language questions and get answers grounded in the actual filings, with page citations.

The system is **multimodal** — retrieved chunks come with their corresponding page images, which are sent to a vision-capable LLM alongside the text. This lets the model read financial tables, charts, and formatted content directly rather than relying only on extracted text.

---

## Headline Results

Evaluated on a hand-crafted 30-question golden dataset with LLM-as-judge scoring (temperature=0):

| Category | Multimodal | Text-only | Gap |
|---|---|---|---|
| Visual (10) | 14/20 | 12/20 | +2 |
| Table (10) | **20/20 (perfect)** | 18/20 | +2 |
| Text (10) | 14/20 | 11/20 | +3 |
| **Total (30)** | **48/60 (80%)** | 41/60 (68%) | **+7** |

Multimodal RAG scored 12 percentage points higher than a text-only baseline using the same retrieval and same LLM. The full evaluation, per-question breakdowns, and cost analysis live in [`evals/`](evals/).

---

## Architecture

```
┌──────────────────┐     ┌────────────────────┐     ┌─────────────────┐
│   Streamlit UI   │────▶│  FastAPI Backend   │────▶│  Qdrant Cloud   │
│                  │◀────│    (rag/, api/)    │     │  (vectors +     │
└──────────────────┘     └────────────────────┘     │   metadata)     │
                                    │                └─────────────────┘
                                    │
                                    ▼
                         ┌────────────────────┐
                         │   OpenAI GPT-4o    │
                         │  mini (vision)     │
                         └────────────────────┘

                    (Offline, one-time)
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│  PDFs   │────▶│ Extract │────▶│  Chunk  │────▶│ Embed   │────▶ Qdrant
│         │     │(PyMuPDF)│     │(recur.) │     │(bge-sml)│
└─────────┘     └─────────┘     └─────────┘     └─────────┘
                     │
                     ▼
              Page images (PNG)
```

**Query path:** user question → bge-small embedding (with fiscal-year metadata filter) → Qdrant top-5 retrieval → GPT-4o mini receives text chunks + page images → structured answer with `[1] [2]` citations.

---

## Tech Stack

- **Language:** Python 3.12
- **Embeddings:** `BAAI/bge-small-en-v1.5` (384-dim, local inference)
- **Vector store:** Qdrant Cloud (free tier)
- **LLM:** GPT-4o mini via OpenAI SDK (also compatible with Groq, Gemini via OpenAI-compatible endpoints)
- **PDF processing:** PyMuPDF (text extraction + page rasterization at 144 DPI)
- **Backend:** FastAPI + Uvicorn
- **Frontend:** Streamlit
- **Validation:** Pydantic v2 throughout (config, models, request/response)
- **Testing:** pytest, 15 unit tests, GitHub Actions CI on every push

---

## Engineering Journey

The eval wasn't smooth on the first attempt — the initial run showed multimodal only +2 points ahead of text-only, and a second run had text-only *ahead*. Diagnosing this uncovered two bugs and one design gap:

**Problem 1: Non-reproducible evaluation.**
LLM answers used default temperature=1.0, meaning the same question gave different-worded answers on each run. The judge scored these varying phrasings differently, so the eval was noisy across runs.
**Fix:** locked answer generation to `temperature=0`.

**Problem 2: Cross-year retrieval leakage.**
For questions specific to a fiscal year (e.g., "FY2025 Data Center revenue"), retrieval sometimes landed on the wrong year's 10-K because `bge-small` doesn't strongly encode fiscal year labels — chunks about "Data Center segment revenue" from FY2024, FY2025, and FY2026 all cluster together in embedding space.

Vision made this worse: when the wrong-year page image was sent to the model, the model confidently reported numbers from the wrong document. Text-only pipelines were more likely to refuse when context was mismatched, so text-only accidentally *benefited* from bad retrieval.

**Fix:** added query-time fiscal-year detection (regex matches "FY24", "FY2025", "fiscal 2026", "fiscal year 2024") that applies a Qdrant metadata filter to constrain search to the correct 10-K.

**Impact:** multimodal accuracy moved from 38/60 to 48/60. Gap widened from -7 (text-only ahead) to +7 (multimodal ahead).

---

## Cost Analysis

Per-call costs measured directly from OpenAI API responses. Full-eval totals extrapolated from per-call measurements.

| Component | Per-call | Full eval (30 questions) |
|---|---|---|
| Multimodal answer (query + ~5 page images at high detail) | ~$0.019 | ~$0.57 |
| Text-only answer (query + retrieved chunks, no images) | ~$0.00001 | ~$0.0003 |
| Judge call (question + ground truth + prediction) | ~$0.00005 | ~$0.003 |
| **Total estimated eval cost** | | **~$0.58** |

**Key finding:** multimodal is roughly 2000× more expensive per query than text-only. Each page image consumes ~25,000 tokens at high detail on GPT-4o mini.

**Design choice:** kept image detail at `"high"` because financial charts and small print in 10-K filings require it. Switching to `"low"` would reduce per-query cost ~10x but degrade accuracy on chart-specific questions.

---

## Project Structure

```
.
├── ingestion/          # Offline pipeline: extract → chunk → embed → store
│   ├── extract.py      # PyMuPDF text + page image extraction
│   ├── chunk.py        # Recursive character splitting (2000 chars, 250 overlap)
│   ├── embed.py        # bge-small embeddings, L2-normalized
│   ├── store.py        # Qdrant upsert with payload indexes
│   ├── checks.py       # Pre-flight token-count check
│   ├── config.py       # Config (env vars, pricing, paths)
│   └── models.py       # Pydantic: PageRecord, Chunk
│
├── rag/                # Runtime retrieval + generation
│   ├── retrieval.py    # Query embedding, Qdrant search, fiscal-year filter
│   ├── generation.py   # Prompt building, LLM call, citation extraction
│   ├── llm_client.py   # Provider-agnostic OpenAI-compat client with cost tracking
│   ├── models.py       # Pydantic: RetrievalResult, Citation, GenerationResult
│   └── run.py          # CLI entry point
│
├── api/                # FastAPI HTTP layer
│   ├── main.py         # /, /info, /query endpoints
│   └── models.py       # QueryRequest, InfoResponse
│
├── frontend/           # Streamlit UI
│   └── app.py
│
├── evals/              # Evaluation harness
│   ├── golden.json     # 30 hand-crafted questions with ground truths
│   ├── judge.py        # LLM-as-judge (0/1/2 scoring)
│   ├── runner.py       # Runs both pipelines, judges, writes CSV + summary
│   ├── models.py       # GoldenQuestion, JudgeResult, EvalRow
│   ├── results.csv     # Full per-question results
│   └── summary.md      # Headline numbers + analysis
│
├── tests/              # pytest suite (15 tests)
│   ├── test_chunk.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   ├── test_models.py
│   └── test_api.py
│
└── .github/workflows/  # CI runs pytest on every push
    └── tests.yml
```

---

## Setup and Running Locally

### Prerequisites
- Python 3.12
- Qdrant Cloud account (free tier)
- OpenAI API key (~$1 covers dev + full eval)

### Install

```bash
git clone https://github.com/shivabillana/Multimodal-RAG.git
cd Multimodal-RAG
pip install -r requirements.txt
```

### Configure

Create `.env` in the project root:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-...
QDRANT_URL=https://xxxxx.cloud.qdrant.io:6333
QDRANT_API_KEY=your-qdrant-key
```

### Reproduce the corpus

Download NVIDIA's 10-K filings for FY2024, FY2025, and FY2026 from [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001045810&type=10-K) or [NVIDIA Investor Relations](https://investor.nvidia.com/). Save them as:

```
data/raw_pdfs/nvidia_fy24.pdf
data/raw_pdfs/nvidia_fy25.pdf
data/raw_pdfs/nvidia_fy26.pdf
```

Then run the ingestion pipeline:

```bash
python -m ingestion.extract      # PDFs → text + page PNGs
python -m ingestion.chunk        # Text → chunks with metadata
python -m ingestion.checks       # Verify all chunks fit in embedding token limit
python -m ingestion.embed        # Chunks → 384-dim vectors
python -m ingestion.store        # Vectors + metadata → Qdrant Cloud
```

### Run the demo

Terminal 1 — backend:
```bash
uvicorn api.main:app --reload --port 8000
```

Terminal 2 — frontend:
```bash
streamlit run frontend/app.py
```

Open http://localhost:8501 and ask questions.

### Run the eval

```bash
python -m evals.runner
```

Takes ~7 minutes, costs ~$0.60. Writes `evals/results.csv` and `evals/summary.md`.

### Run the tests

```bash
pytest -v
```

---

## Known Limitations

- **Cover-page retrieval gap.** Questions about content on the 10-K cover page (e.g., filer-type checkboxes) don't retrieve well — bge-small doesn't score front-matter chunks highly for these queries. 1 out of 30 eval questions affected.
- **Single-model judge.** The eval uses GPT-4o mini for both answer generation and scoring, which introduces some correlation bias. A separate judge model (e.g., Claude) would be more rigorous. One judge misscore was manually corrected (documented in [`evals/summary.md`](evals/summary.md)).
- **Retrieval remains the primary bottleneck.** When retrieval hits the wrong section, both pipelines fail together. Improvements would come from hybrid search (dense + sparse), reranking, or query rewriting — not from a bigger LLM.

---

## Roadmap

- [ ] Docker + AWS App Runner deployment for a live demo URL
- [ ] Hybrid retrieval (BM25 + dense) with reranker
- [ ] Multi-provider judge (Claude alongside GPT) for reduced correlation
- [ ] Extend corpus to other tech companies (AMD, Intel) — pipeline is corpus-agnostic; only metadata schema and eval set need refresh

---

## License

MIT
```