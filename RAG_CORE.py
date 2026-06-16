"""
rag_core.py -- shared config, clients, and RAG logic.
Imported by app.py / ingest.py / query.py so the logic lives in ONE place.

Note: os.getenv() always returns strings, so every numeric setting is cast
(int/float) here. That's why DPI and TOP_K were behaving like strings before.
"""

import io
import os
import time
import base64
import uuid
from pathlib import Path

import fitz                      # PyMuPDF
from PIL import Image
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
)
from dotenv import load_dotenv

load_dotenv()

# ---------------- config (cast numbers!) ----------------
API_KEY     = os.getenv("API_KEY")
BASE_URL    = os.getenv("BASE_URL")
EMBED_MODEL = os.getenv("EMBED_MODEL")
VLM         = os.getenv("VLM")
COLLECTION  = os.getenv("COLLECTION")
QDRANT_PATH = os.getenv("QDRANT_PATH")
DPI         = int(os.getenv("DPI"))        # <-- cast: env vars are strings
TOP_K       = 5
MAX_SIDE    = 1568
RATE_DELAY  = 60 / 35                            # ~35 embeds/min, under the limit

# ---------------- shared clients ----------------
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
qc = QdrantClient(path=QDRANT_PATH)

if not qc.collection_exists(COLLECTION):
    qc.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
    )


# ---------------- embedding helpers ----------------
def embed_image(path, retries=3):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    for attempt in range(retries):
        try:
            r = client.embeddings.create(
                model=EMBED_MODEL,
                input=[f"data:image/png;base64,{b64}"],
                extra_body={"modality": ["image"], "input_type": "passage", "truncate": "NONE"},
            )
            return r.data[0].embedding
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"retry {attempt + 1}: {e}")
            time.sleep(10)


def embed_query(text):
    r = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text],
        extra_body={"modality": ["text"], "input_type": "query", "truncate": "NONE"},
    )
    return r.data[0].embedding


def img_data_url(path, max_side=MAX_SIDE):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def list_companies():
    pts, _ = qc.scroll(collection_name=COLLECTION, limit=10000,
                       with_payload=True, with_vectors=False)
    return sorted({p.payload.get("company") for p in pts if p.payload.get("company")})


# ---------------- ingestion (one file) ----------------
def ingest_file(file_path, company, year, progress_cb=None):
    """
    Render -> embed -> store one PDF. UI-agnostic: pass an optional
    progress_cb(fraction, message) so any front-end can show progress.
    Returns the number of pages stored.
    """
    company = company.strip()
    name = Path(file_path).stem
    out_dir = f"pages/{name}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    doc = fitz.open(file_path)
    zoom = DPI / 72                      # DPI is an int now, so this is safe
    mat = fitz.Matrix(zoom, zoom)
    total = len(doc)

    points = []
    for i, page in enumerate(doc):
        img_path = f"{out_dir}/page_{i:03d}.png"
        page.get_pixmap(matrix=mat).save(img_path)
        vec = embed_image(img_path)
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}:{i}"))
        points.append(PointStruct(
            id=pid,
            vector=vec,
            payload={
                "company":  company,
                "year":     int(year),
                "filename": Path(file_path).name,
                "page":     i,
                "path":     img_path,
            },
        ))
        if progress_cb:
            progress_cb((i + 1) / total, f"Embedding page {i + 1}/{total}")
        time.sleep(RATE_DELAY)
    doc.close()

    qc.upsert(collection_name=COLLECTION, points=points)
    return len(points)


# ---------------- ask a question ----------------
SYSTEM_PROMPT = (
    "You are a financial-analysis assistant. You are shown page images from one or more "
    "annual reports (10-Ks) that may span different fiscal years. Read ALL the pages before answering.\n"
    "- Use only figures actually shown on the pages; never estimate or invent numbers.\n"
    "- For every figure, state which fiscal year it belongs to.\n"
    "- If the question covers multiple years or a trend, report the MOST RECENT years available "
    "and compare them; when the same year appears in more than one report, prefer the newest report.\n"
    "- If the answer isn't shown on the provided pages, say so."
)


def answer(question, company, top_k=TOP_K):
    """Retrieve the most relevant page(s) for a company, then generate an answer.
    Returns (answer_text, hits)."""
    hits = qc.query_points(
        collection_name=COLLECTION,
        query=embed_query(question),
        query_filter=Filter(
            must=[FieldCondition(key="company", match=MatchValue(value=company))]
        ),
        limit=int(top_k),
    ).points

    if not hits:
        return f"No documents found for '{company}'.", []

    content = [
        {"type": "image_url", "image_url": {"url": img_data_url(h.payload["path"])}}
        for h in hits
    ]
    content.append({"type": "text", "text":f"Question: {question}"})

    resp = client.chat.completions.create(
        model=VLM,
        messages=[{"role": "user", "content": content},
                  {"role": "system", "content": SYSTEM_PROMPT}],
        max_tokens=512,
        temperature=0.2,
    )
    return resp.choices[0].message.content, hits