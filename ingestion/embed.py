"""
Stage 3 of ingestion: embed each chunk using BAAI/bge-small-en-v1.5.

Reads: data/chunks.json
Writes:
    data/embeddings.npy       -> shape (N, 384), float32, L2-normalized
    data/embedding_ids.json   -> list[str] of chunk_ids in the same order

Design notes:
  - We embed PASSAGES here (chunks to be searched). bge-small distinguishes
    queries from passages: queries need a special instruction prefix, passages
    do not. The query prefix will be applied later in the retrieval stage.
  - normalize_embeddings=True → vectors come out unit-length. This makes
    cosine similarity == dot product, simplifying the Qdrant setup.
  - Batching (32 per pass) speeds up embedding significantly vs one-at-a-time.
"""

import json
import time
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion.config import (
    CHUNKS_JSON,
    EMBEDDINGS_NPY,
    EMBEDDING_IDS_JSON,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIM,
    EMBEDDING_BATCH_SIZE,
)
from ingestion.models import Chunk


def load_model() -> SentenceTransformer:
    """Load the bge-small model.

    First call downloads weights (~130MB) to ~/.cache/huggingface/.
    Subsequent calls load from cache in a few seconds.
    """
    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    t0 = time.time()
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model


def embed_chunks(
    chunks: List[Chunk],
    model: SentenceTransformer,
) -> Tuple[np.ndarray, List[str]]:
    """Embed a list of chunks. Returns (vectors, chunk_ids) in matching order.

    vectors: np.ndarray of shape (len(chunks), EMBEDDING_DIM), float32, normalized.
    chunk_ids: list of chunk_id strings, so vectors[i] corresponds to chunk_ids[i].
    """
    texts = [c.text for c in chunks]
    chunk_ids = [c.chunk_id for c in chunks]

    # encode() handles batching internally when given a list.
    # show_progress_bar prints a tqdm bar so you can see progress on large corpora.
    # convert_to_numpy=True returns np.ndarray instead of torch.Tensor.
    # normalize_embeddings=True L2-normalizes each vector to unit length.
    vectors = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Sanity check: shape should be (N, EMBEDDING_DIM). If it's not, something
    # is wrong with the model or config and we want to know immediately.
    assert vectors.shape == (len(chunks), EMBEDDING_DIM), (
        f"Unexpected embedding shape: {vectors.shape}, "
        f"expected ({len(chunks)}, {EMBEDDING_DIM})"
    )

    # sentence-transformers returns float32 by default, but let's be explicit.
    # Qdrant expects float32 vectors; astype is a no-op if already float32.
    vectors = vectors.astype(np.float32)

    return vectors, chunk_ids


def embed_all() -> None:
    """Read chunks.json, embed everything, write embeddings.npy + embedding_ids.json."""
    if not CHUNKS_JSON.exists():
        raise FileNotFoundError(
            f"{CHUNKS_JSON} not found. Run `python -m ingestion.chunk` first."
        )

    # Load and validate chunks on the way in.
    raw = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in raw]
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_JSON.name}\n")

    model = load_model()

    print(f"\nEmbedding {len(chunks)} chunks (batch size {EMBEDDING_BATCH_SIZE})...")
    t0 = time.time()
    vectors, chunk_ids = embed_chunks(chunks, model)
    elapsed = time.time() - t0

    # Save vectors. np.save appends .npy automatically but our path already has it.
    np.save(EMBEDDINGS_NPY, vectors)
    # Save the ID list. Order matches vectors row-for-row.
    EMBEDDING_IDS_JSON.write_text(
        json.dumps(chunk_ids, indent=2), encoding="utf-8"
    )

    # Quick sanity: normalized vectors should have norm ≈ 1.0.
    # np.linalg.norm on axis=1 gives per-row norms; mean should be ~1.0.
    mean_norm = float(np.linalg.norm(vectors, axis=1).mean())

    print(f"\nEmbedding done in {elapsed:.1f}s "
          f"({len(chunks) / elapsed:.0f} chunks/sec).")
    print(f"  Vectors shape: {vectors.shape}")
    print(f"  Dtype: {vectors.dtype}")
    print(f"  Mean L2 norm: {mean_norm:.4f}  (should be ~1.0 for normalized)")
    print(f"  Saved vectors to: {EMBEDDINGS_NPY}")
    print(f"  Saved IDs to:     {EMBEDDING_IDS_JSON}")


if __name__ == "__main__":
    embed_all()