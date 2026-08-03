from ingestion.chunk import chunk_page_text
from ingestion.config import CHUNK_TARGET_CHARS, CHUNK_OVERLAP_CHARS


class TestChunking:
    def test_short_text_produces_one_chunk(self):
        """Text under the target size should not be split."""
        text = "This is a short paragraph. It fits in one chunk."
        chunks = chunk_page_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_produces_multiple_chunks_under_limit(self):
        """Text well over the target should be split into multiple chunks,
        each within (target + overlap) size."""
        # Build a text much longer than the target, made of sentences separated by ". "
        # so the splitter has real separators to work with.
        sentence = "This is a test sentence with enough words to have real content. "
        text = sentence * 100  # 100 sentences, ~6400 chars

        chunks = chunk_page_text(text)

        # Must produce multiple chunks
        assert len(chunks) > 1

        # Every chunk must be within the target + overlap ceiling
        max_expected = CHUNK_TARGET_CHARS + CHUNK_OVERLAP_CHARS
        for chunk in chunks:
            assert len(chunk) <= max_expected, (
                f"Chunk of size {len(chunk)} exceeds max {max_expected}"
            )

    def test_empty_text_produces_no_chunks(self):
        """Empty or whitespace-only text should return an empty list."""
        assert chunk_page_text("") == []
        assert chunk_page_text("   ") == []
        assert chunk_page_text("\n\n\n") == []