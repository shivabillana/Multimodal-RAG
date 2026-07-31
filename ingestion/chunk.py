"""
Stage 2 of ingestion: split each page's text into overlapping chunks.

Reads: data/pages.json (produced by extract.py)
Writes: data/chunks.json

Algorithm: recursive character splitting.
  - Try to split on paragraph breaks (\n\n) first.
  - If any piece is still too big, recurse into it with the next separator.
  - Separator hierarchy: \n\n → \n → ". " → hard character split.
  - After splitting, greedily merge adjacent small pieces up toward CHUNK_TARGET_CHARS.
  - Finally, apply overlap: prepend the last CHUNK_OVERLAP_CHARS of each chunk
    to the next chunk.

Why recursive: financial disclosures have varied structure — some pages are
one dense paragraph, others are dozens of short bullet points. A recursive
splitter adapts to both without producing garbage boundaries.
"""

import json
import time
from typing import List

from ingestion.config import (
    PAGES_JSON,
    CHUNKS_JSON,
    CHUNK_TARGET_CHARS,
    CHUNK_OVERLAP_CHARS,
)
from ingestion.models import PageRecord, Chunk


# Separator hierarchy, in priority order.
# Each has a "cost" implied by its position: paragraph breaks are the cleanest,
# hard character splits are the ugliest.
SEPARATORS = ["\n\n", "\n", ". ", ""]


def _split_by_separator(text: str, sep: str) -> List[str]:
    """Split text on a separator, but keep the separator attached to the
    preceding piece (except for the empty-string 'hard split' sep).

    Example: "a. b. c." split on ". " → ["a. ", "b. ", "c."]
    Rationale: keeping the separator preserves readability. If we naively
    used str.split(), 'Revenue grew. Costs fell.' would become
    ['Revenue grew', 'Costs fell.'] and we'd lose the period on 'grew'.
    """
    if sep == "":
        # Hard character split at target size. Only reached as last resort.
        return [text[i:i + CHUNK_TARGET_CHARS] for i in range(0, len(text), CHUNK_TARGET_CHARS)]

    parts = text.split(sep)
    # Re-attach the separator to every piece except the last.
    result = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            result.append(part + sep)
        else:
            if part:  # skip trailing empty piece if text ended with sep
                result.append(part)
    return result


def _split_recursive(text: str, sep_index: int = 0) -> List[str]:
    """Recursively split text until every piece is <= CHUNK_TARGET_CHARS.

    Args:
        text: the text to split.
        sep_index: which separator to try (index into SEPARATORS).

    Returns:
        List of strings, each <= CHUNK_TARGET_CHARS.
    """
    # Base case: text already fits.
    if len(text) <= CHUNK_TARGET_CHARS:
        return [text]

    # No more separators to try — fall back to hard split.
    if sep_index >= len(SEPARATORS):
        return _split_by_separator(text, "")

    sep = SEPARATORS[sep_index]
    pieces = _split_by_separator(text, sep)

    # If splitting on this separator didn't actually reduce piece count
    # (e.g. no paragraph breaks in the text), skip to the next separator.
    if len(pieces) == 1:
        return _split_recursive(text, sep_index + 1)

    # Recurse into any piece that's still too big.
    result = []
    for piece in pieces:
        if len(piece) <= CHUNK_TARGET_CHARS:
            result.append(piece)
        else:
            result.extend(_split_recursive(piece, sep_index + 1))
    return result


def _merge_small_pieces(pieces: List[str]) -> List[str]:
    """Greedily merge adjacent pieces while their combined size stays under target.

    After recursive splitting, we can end up with lots of small pieces
    (e.g. a page of short bullet points → 20 pieces of ~100 chars each).
    Merging them up to the target size reduces chunk count and gives
    each chunk more context for retrieval.
    """
    if not pieces:
        return []

    merged = []
    current = pieces[0]

    for piece in pieces[1:]:
        # If adding this piece keeps us under target, merge it in.
        if len(current) + len(piece) <= CHUNK_TARGET_CHARS:
            current = current + piece
        else:
            merged.append(current)
            current = piece
    merged.append(current)

    return merged


def _apply_overlap(pieces: List[str]) -> List[str]:
    """Prepend the last CHUNK_OVERLAP_CHARS of each chunk to the next chunk.

    Overlap prevents information at chunk boundaries from being orphaned.
    We take from the END of the previous chunk because that's the context
    the current chunk was flowing out of.
    """
    if len(pieces) <= 1 or CHUNK_OVERLAP_CHARS == 0:
        return pieces

    result = [pieces[0]]  # first chunk gets no overlap prepended
    for i in range(1, len(pieces)):
        prev_tail = pieces[i - 1][-CHUNK_OVERLAP_CHARS:]
        result.append(prev_tail + pieces[i])
    return result


def chunk_page_text(text: str) -> List[str]:
    """Public entry point for the splitter algorithm.

    Given one page's text, produce a list of chunk strings.
    """
    text = text.strip()
    if not text:
        return []

    # If the whole page fits in one chunk, skip all the machinery.
    if len(text) <= CHUNK_TARGET_CHARS:
        return [text]

    pieces = _split_recursive(text, sep_index=0)
    pieces = _merge_small_pieces(pieces)
    pieces = _apply_overlap(pieces)
    return pieces


def chunk_page(page: PageRecord) -> List[Chunk]:
    """Turn one PageRecord into a list of Chunk records with proper metadata."""
    chunk_texts = chunk_page_text(page.text)

    chunks = []
    for idx, chunk_text in enumerate(chunk_texts):
        # Chunk ID format: 'nvidia_fy24_p042_c03'
        # Strip '.pdf' from source_doc for cleaner IDs.
        doc_stem = page.source_doc.replace(".pdf", "")
        chunk_id = f"{doc_stem}_p{page.page_number:03d}_c{idx:02d}"

        chunks.append(Chunk(
            chunk_id=chunk_id,
            source_doc=page.source_doc,
            fiscal_year=page.fiscal_year,
            page_number=page.page_number,
            chunk_index_on_page=idx,
            text=chunk_text,
            char_count=len(chunk_text),
        ))

    return chunks


def chunk_all() -> List[Chunk]:
    """Read pages.json, chunk every page, write chunks.json, print summary."""
    if not PAGES_JSON.exists():
        raise FileNotFoundError(
            f"{PAGES_JSON} not found. Run `python -m ingestion.extract` first."
        )

    # Load and validate every page record on the way in.
    raw = json.loads(PAGES_JSON.read_text(encoding="utf-8"))
    pages = [PageRecord(**item) for item in raw]
    print(f"Loaded {len(pages)} pages from {PAGES_JSON.name}")

    start = time.time()
    all_chunks: List[Chunk] = []

    for page in pages:
        chunks = chunk_page(page)
        all_chunks.extend(chunks)

    elapsed = time.time() - start

    # Save chunks to JSON for the next stage.
    chunks_data = [c.model_dump() for c in all_chunks]
    CHUNKS_JSON.write_text(json.dumps(chunks_data, indent=2), encoding="utf-8")

    # Summary stats — useful for sanity-checking chunk size distribution.
    char_counts = [c.char_count for c in all_chunks]
    total_chunks = len(all_chunks)
    non_empty_pages = sum(1 for p in pages if p.text.strip())
    avg_chunks_per_page = total_chunks / non_empty_pages if non_empty_pages else 0

    print(f"\nChunking done in {elapsed:.1f}s.")
    print(f"  Total chunks: {total_chunks}")
    print(f"  Non-empty pages: {non_empty_pages}")
    print(f"  Avg chunks per page: {avg_chunks_per_page:.2f}")
    print(f"  Chunk size — min: {min(char_counts)}, "
          f"max: {max(char_counts)}, "
          f"avg: {sum(char_counts) // total_chunks}")
    print(f"Saved to {CHUNKS_JSON}")

    return all_chunks


if __name__ == "__main__":
    chunk_all()