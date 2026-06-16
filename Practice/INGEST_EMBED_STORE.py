import time
import base64
import uuid
from pathlib import Path
import fitz
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv
import os

load_dotenv()

API_KEY = os.getenv("API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL")
COLLECTION = os.getenv("COLLECTION")
QDRANT_PATH = os.getenv("QDRANT_PATH")
DPI = os.getenv("DPI")
RATE_DELAY = 60 / 35
BASE_URL = os.getenv("BASE_URL")

DOCS = [
    {"path": "data/nvidia-2024.pdf","company": "NVIDIA", "year": 2024},
]

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
qc = QdrantClient(path=QDRANT_PATH)

if not qc.collection_exists(COLLECTION):
    qc.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
    )

def render(pdf_path, out_dir):
    """Render every page of a PDF to PNG; return [(page_no, img_path), ....]."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    zoom = float(DPI) / 72
    mat = fitz.Matrix(zoom, zoom)
    pages = []
    for i,page in enumerate(doc):
        img_path = f"{out_dir}/page_{i:03d}.png"
        page.get_pixmap(matrix=mat).save(img_path)
        pages.append((i,img_path))
    doc.close()
    return pages

def embed_image(path, retries=3):
    """Embed one page image; retry with a pause if the rate limit is hit."""
    with open(path,"rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    for attempt in range(retries):
        try:
            r = client.embeddings.create(
                model = EMBED_MODEL,
                input = [f"data:image/png;base64,{b64}"],
                extra_body={"modality": ["image"], "input_type": "passage", "truncate": "NONE"},
            )
            return r.data[0].embedding
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"   retry {attempt + 1} after error: {e}")
            time.sleep(10)

def ingest(doc):
    name = Path(doc["path"]).stem
    pages = render(doc["path"], f"pages/{name}")
    print(f"{doc['company']} {doc['year']}: rendered {len(pages)} pages")

    points = []
    for page_no, img_path in pages:
        vec = embed_image(img_path)
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL,f"{name}:{page_no}"))
        points.append(PointStruct(
            id = pid,
            vector = vec,
            payload={
                "company": doc["company"],
                "year": doc["year"],
                "page": page_no,
                "path": img_path,
            }
        ))
        print(f"embedded page {page_no +1}/{len(pages)}",end="\r")
        time.sleep(RATE_DELAY)

    qc.upsert(collection_name=COLLECTION, points=points)
    print(f"\n stored {len(points)} pages for {doc['company']} {doc['year']}")


if __name__ == "__main__":
    for doc in DOCS:
        ingest(doc)
    print("ingestion complete")
    qc.close()