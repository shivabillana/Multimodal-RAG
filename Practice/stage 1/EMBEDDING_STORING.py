import base64
from pathlib import Path
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)
MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2"

qc = QdrantClient(path="./qdrant_data")
COLLECTION = "pdf_pages"

if not qc.collection_exists(COLLECTION):
    qc.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
    )

# ingestion — documents are IMAGES
def embed_image(path, input_type="passage"):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    resp = client.embeddings.create(
        model=MODEL,
        input=[f"data:image/png;base64,{b64}"],
        extra_body={"modality": ["image"], "input_type": input_type, "truncate": "NONE"},
    )
    return resp.data[0].embedding

points = []
for p in sorted(Path("pages").glob("page_*.png")):
    page_num = int(p.stem.split("_")[1])
    points.append(PointStruct(
        id = page_num,
        vector = embed_image(str(p)),
        payload= {"page": page_num, "path": str(p) },
    ))

qc.upsert(collection_name=COLLECTION, points=points)
print(f"Stored {len(points)} pages in '{COLLECTION}'")

qc.close()