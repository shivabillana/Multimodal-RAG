"""
Ask-a-question mode -- retrieval + generation, filtered to one company.
"""
import io, base64
from PIL import Image
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL")
COLLECTION = os.getenv("COLLECTION")
QDRANT_PATH = os.getenv("QDRANT_PATH")
VLM = os.getenv("VLM")
TOP_K = 1
MAX_SIDE = 1568
BASE_URL = os.getenv("BASE_URL")


client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
qc = QdrantClient(path=QDRANT_PATH)


def embed_query(text):
    r = client.embeddings.create(
        model=EMBED_MODEL, input=[text],
        extra_body={"modality": ["text"], "input_type": "query", "truncate": "NONE"},
    )
    return r.data[0].embedding


def img_data_url(path, max_side=MAX_SIDE):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"


def answer(question, company, top_k=TOP_K):
    hits = qc.query_points(
        collection_name=COLLECTION,
        query=embed_query(question),
        query_filter=Filter(                      # <-- restrict search to this company
            must=[FieldCondition(key="company", match=MatchValue(value=company))]
        ),
        limit=top_k,
    ).points

    content = [
        {"type": "image_url", "image_url": {"url": img_data_url(h.payload["path"])}}
        for h in hits
    ]
    content.append({"type": "text", "text":
        ("Answer using only these document pages. If the answer is not shown, say so.\n\n"
         f"Question: {question}")})

    resp = client.chat.completions.create(
        model=VLM,
        messages=[{"role": "user", "content": content}],
        max_tokens=512,
        temperature=0.2,
    )
    return resp.choices[0].message.content, hits


if __name__ == "__main__":
    company  = "NVIDIA"
    question = "What was the total revenue for the fiscal year 2024?"

    text, hits = answer(question, company)
    print("Company:", company, "| Q:", question)
    print("\nAnswer:\n", text)
    print("\nSources (score | company | year | page | path):")
    for h in hits:
        pl = h.payload
        print(f"  {h.score:.3f} | {pl.get('company','?')} | {pl.get('year','?')} "
              f"| page {pl.get('page','?')} | {pl.get('path','')}")

    qc.close()