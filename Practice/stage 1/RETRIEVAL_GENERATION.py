"""
Multimodal RAG -- Query phase (retrieval + generation)
--------------------------------------------------------
Run this AFTER building the index (render pages -> embed as images -> store in Qdrant).

  1. Embed the question as TEXT.
  2. Search Qdrant for the most relevant page(s)  -> embeddings used here only.
  3. Downscale + send those page IMAGES to a vision LLM with the question
     -> the model reads the actual page (as compact vision tokens, not text).
  4. Print the answer + the source pages.

Requires:  pip install openai qdrant-client pymupdf pillow
"""

import io
import base64
from PIL import Image
from openai import OpenAI
from qdrant_client import QdrantClient

# ---------------- config ----------------
API_KEY     = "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"                            # <-- your NVIDIA Build key
EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"      # multimodal retriever
VLM         = "meta/llama-3.2-11b-vision-instruct"        # REAL vision model (confirm id on build.nvidia.com)
COLLECTION  = "pdf_pages"
QDRANT_PATH = "./qdrant_data"
TOP_K       = 1            # llama-3.2-11b-vision handles one image best; raise with a multi-image model
MAX_SIDE    = 1568         # downscale the long edge before sending
# -----------------------------------------

client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=API_KEY)
qc = QdrantClient(path=QDRANT_PATH)


def embed_query(text):
    """Embed the question as text (modality=text, input_type=query)."""
    r = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text],
        extra_body={"modality": ["text"], "input_type": "query", "truncate": "NONE"},
    )
    return r.data[0].embedding


def img_data_url(path, max_side=MAX_SIDE):
    """Downscale the page and return a compact JPEG data URL."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))          # keeps aspect ratio, only shrinks
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def answer(question, top_k=TOP_K):
    # 1. retrieve the most relevant page(s)  -- embeddings used here only
    hits = qc.query_points(
        collection_name=COLLECTION,
        query=embed_query(question),
        limit=top_k,
    ).points

    # 2. send the actual page IMAGE(s) + question to the vision model
    #    (proper image_url block -> processed as vision tokens, not text)
    content = [
        {"type": "image_url", "image_url": {"url": img_data_url(h.payload["path"])}}
        for h in hits
    ]
    content.append({
        "type": "text",
        "text": ("Answer the question using only these document pages. "
                 "If the answer is not shown on them, say so.\n\n"
                 f"Question: {question}"),
    })

    resp = client.chat.completions.create(
        model=VLM,
        messages=[{"role": "user", "content": content}],
        max_tokens=512,
        temperature=0.2,
    )
    return resp.choices[0].message.content, hits


if __name__ == "__main__":
    question = "what is the bond amount and expiry date?"

    text, hits = answer(question)

    print("Q:", question)
    print("\nAnswer:\n", text)
    print("\nRetrieved pages (score | page | path):")
    for h in hits:
        print(f"  {h.score:.3f} | page {h.payload['page']} | {h.payload['path']}")

    qc.close()