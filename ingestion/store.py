import json
import time
import uuid
from typing import Dict, List

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    PayloadSchemaType,
)

from ingestion.config import (
    CHUNKS_JSON,
    EMBEDDINGS_NPY,
    EMBEDDING_IDS_JSON,
    EMBEDDING_DIM,
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_UPSERT_BATCH_SIZE,
)
from ingestion.models import Chunk


# A fixed UUID namespace for deriving deterministic UUIDs from chunk_ids.
# uuid5(namespace, name) is stable: same inputs → same UUID, forever.
# Using a project-specific namespace prevents collisions with other systems
# that might use uuid5 with default namespaces.
CHUNK_UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # standard DNS namespace


def _chunk_id_to_uuid(chunk_id: str) -> str:
    """Deterministically convert a chunk_id string to a UUID string.

    Qdrant point IDs must be integers or UUIDs, not arbitrary strings.
    We derive a UUID from the chunk_id so re-ingestion produces the same IDs.
    """
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, chunk_id))


def _image_path_for_chunk(chunk: Chunk) -> str:
    """Compute the relative image path for a chunk's page.

    Mirror of the pattern in extract.py: page_images/<doc_stem>/page_NNN.png
    """
    doc_stem = chunk.source_doc.replace(".pdf", "")
    return f"page_images/{doc_stem}/page_{chunk.page_number:03d}.png"


def _build_payload(chunk: Chunk) -> Dict:
    """Build the Qdrant payload dict for one chunk.

    This is what gets returned alongside the vector at retrieval time,
    so include everything the downstream consumer (FastAPI + LLM prompt) needs.
    """
    return {
        "chunk_id": chunk.chunk_id,
        "source_doc": chunk.source_doc,
        "fiscal_year": chunk.fiscal_year,
        "page_number": chunk.page_number,
        "chunk_index_on_page": chunk.chunk_index_on_page,
        "text": chunk.text,
        "image_path": _image_path_for_chunk(chunk),
    }


def create_collection(client: QdrantClient) -> None:
    """Delete the existing collection (if any) and create a fresh one.

    Also creates payload indexes on fields we plan to filter on.
    """
    # Check if collection exists; delete if so. Idempotent setup.
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION in existing:
        print(f"Deleting existing collection '{QDRANT_COLLECTION}'...")
        client.delete_collection(collection_name=QDRANT_COLLECTION)

    print(f"Creating collection '{QDRANT_COLLECTION}'...")
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )

    # Payload indexes make filtered search fast.
    # Without these, filtering by fiscal_year would scan every point linearly.
    print("Creating payload indexes...")
    for field_name, schema in [
        ("fiscal_year", PayloadSchemaType.KEYWORD),
        ("source_doc", PayloadSchemaType.KEYWORD),
        ("page_number", PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name=field_name,
            field_schema=schema,
        )
        print(f"  Indexed: {field_name}")


def store_all() -> None:
    """Load all artifacts, create collection, upload in batches, verify."""
    # --- Load everything from disk ---
    for required in [CHUNKS_JSON, EMBEDDINGS_NPY, EMBEDDING_IDS_JSON]:
        if not required.exists():
            raise FileNotFoundError(
                f"{required} not found. Run earlier ingestion stages first."
            )

    print("Loading artifacts...")
    raw_chunks = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in raw_chunks]
    vectors = np.load(EMBEDDINGS_NPY)
    embedding_ids = json.loads(EMBEDDING_IDS_JSON.read_text(encoding="utf-8"))

    # --- Consistency check across the three files ---
    # If any of these fail, ingestion state is corrupted — better to bail
    # than upload half-broken data to Qdrant.
    assert len(chunks) == len(vectors) == len(embedding_ids), (
        f"Count mismatch: {len(chunks)} chunks, {len(vectors)} vectors, "
        f"{len(embedding_ids)} embedding IDs"
    )
    # Build a lookup for chunks by chunk_id, then verify order matches embedding_ids.
    chunks_by_id = {c.chunk_id: c for c in chunks}
    for i, eid in enumerate(embedding_ids):
        assert eid in chunks_by_id, f"embedding_id {eid} not found in chunks.json"

    print(f"  {len(chunks)} chunks, {vectors.shape} vectors, {len(embedding_ids)} IDs")

    # --- Connect and set up collection ---
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    create_collection(client)

    # --- Build points in embedding_ids order (so vector rows match) ---
    print(f"\nBuilding {len(embedding_ids)} points...")
    points: List[PointStruct] = []
    for i, chunk_id in enumerate(embedding_ids):
        chunk = chunks_by_id[chunk_id]
        points.append(PointStruct(
            id=_chunk_id_to_uuid(chunk_id),
            # vectors[i] is a numpy array; Qdrant client accepts np arrays
            # but converting to list is more portable across client versions.
            vector=vectors[i].tolist(),
            payload=_build_payload(chunk),
        ))

    # --- Upload in batches ---
    print(f"Uploading in batches of {QDRANT_UPSERT_BATCH_SIZE}...")
    t0 = time.time()
    for i in range(0, len(points), QDRANT_UPSERT_BATCH_SIZE):
        batch = points[i:i + QDRANT_UPSERT_BATCH_SIZE]
        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=batch,
            wait=True,  # block until Qdrant confirms — slower but safer for dev
        )
        print(f"  Uploaded {i + len(batch)}/{len(points)}")
    elapsed = time.time() - t0

    # --- Verify ---
    info = client.get_collection(collection_name=QDRANT_COLLECTION)
    print(f"\nUpload done in {elapsed:.1f}s.")
    print(f"  Collection '{QDRANT_COLLECTION}' now has {info.points_count} points.")

    # --- Smoke-test retrieval ---
    print("\nSmoke test: retrieving for a sample query...")
    _smoke_test(client)


def _smoke_test(client: QdrantClient) -> None:
    """Embed a test query, search Qdrant, print top-3 results.

    Not real retrieval logic — just proves the round-trip works.
    """
    from sentence_transformers import SentenceTransformer
    from ingestion.config import EMBEDDING_MODEL_NAME

    query = "What was NVIDIA's data center revenue in fiscal 2024?"
    print(f"  Query: {query!r}")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    # For bge-small, queries need this specific prefix. Passages do not.
    prefixed_query = f"Represent this sentence for searching relevant passages: {query}"
    query_vec = model.encode(
        prefixed_query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    response = client.query_points(
    collection_name=QDRANT_COLLECTION,
    query=query_vec,
    limit=3,
    with_payload=True,
    )
    results = response.points

    print(f"\n  Top {len(results)} results:")
    for i, r in enumerate(results, 1):
        p = r.payload
        print(f"    {i}. score={r.score:.4f}  "
              f"{p['chunk_id']}  "
              f"({p['source_doc']} page {p['page_number']})")
        print(f"       {p['text'][:120]}...")


if __name__ == "__main__":
    store_all()