"""
Pre-flight check: verify all chunks fit under the embedding model's token limit.

bge-small-en-v1.5 truncates input to 512 tokens silently. If chunks exceed
this, their tails are dropped from the embedding — retrieval quality suffers
without any warning. This script catches oversized chunks before embedding.

Uses only the tokenizer (not the full embedding model), so it's fast and
doesn't require downloading the full model weights.
"""

import json
from typing import List

from transformers import AutoTokenizer

from ingestion.config import (
    CHUNKS_JSON,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_MAX_TOKENS,
)
from ingestion.models import Chunk


# Warning threshold: chunks with token count in this range are "close to the limit."
# Not broken, but worth knowing about — they have little room for future edits.
DANGER_THRESHOLD = 480


def check_all_chunks() -> None:
    """Load chunks, count tokens for each, print stats and any warnings."""
    if not CHUNKS_JSON.exists():
        raise FileNotFoundError(
            f"{CHUNKS_JSON} not found. Run `python -m ingestion.chunk` first."
        )

    print(f"Loading tokenizer: {EMBEDDING_MODEL_NAME}...")
    # AutoTokenizer downloads only the tokenizer files (~500KB), not the model.
    # Cached in ~/.cache/huggingface after first download.
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)

    raw = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))
    chunks = [Chunk(**item) for item in raw]
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_JSON.name}\n")

    # Encode every chunk. add_special_tokens=True mimics what the embedding
    # model does internally (adds [CLS] and [SEP] tokens), so our count
    # matches what the model will actually see.
    token_counts: List[int] = []
    over_limit: List[Chunk] = []
    danger_zone: List[Chunk] = []

    for chunk in chunks:
        n = len(tokenizer.encode(chunk.text, add_special_tokens=True))
        token_counts.append(n)

        if n > EMBEDDING_MAX_TOKENS:
            over_limit.append(chunk)
        elif n > DANGER_THRESHOLD:
            danger_zone.append(chunk)

    # Stats
    token_counts.sort()
    n_total = len(token_counts)
    p95_index = int(n_total * 0.95)

    print("Token count distribution:")
    print(f"  Min:  {token_counts[0]}")
    print(f"  Avg:  {sum(token_counts) // n_total}")
    print(f"  P95:  {token_counts[p95_index]}")
    print(f"  Max:  {token_counts[-1]}")
    print(f"  Limit: {EMBEDDING_MAX_TOKENS}")
    print()

    # Warnings
    if over_limit:
        print(f"⚠️  {len(over_limit)} chunks EXCEED the {EMBEDDING_MAX_TOKENS}-token limit.")
        print("   These will be silently truncated during embedding.")
        print("   First 5 offenders:")
        for c in over_limit[:5]:
            n = len(tokenizer.encode(c.text, add_special_tokens=True))
            print(f"     {c.chunk_id}  ({n} tokens, {c.char_count} chars)")
        print()
        print("   Fix: reduce CHUNK_TARGET_CHARS in config.py and re-run chunk.py")
    else:
        print(f"✅ All chunks fit within {EMBEDDING_MAX_TOKENS} tokens.")

    if danger_zone:
        print(f"\nℹ️  {len(danger_zone)} chunks are in the {DANGER_THRESHOLD}-{EMBEDDING_MAX_TOKENS} token danger zone.")
        print("   Not broken, but close to the limit. Worth watching.")


if __name__ == "__main__":
    check_all_chunks()