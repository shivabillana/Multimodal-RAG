import pytest
from pydantic import ValidationError

from ingestion.models import Chunk
from evals.models import GoldenQuestion


class TestChunkModel:
    def test_valid_chunk_constructs(self, sample_chunk_data):
        """Well-formed data should construct a Chunk without error."""
        chunk = Chunk(**sample_chunk_data)
        assert chunk.chunk_id == "test_doc_p001_c00"
        assert chunk.page_number == 1

    def test_empty_text_rejected(self, sample_chunk_data):
        """text has min_length=1 — empty strings should be rejected."""
        sample_chunk_data["text"] = ""
        with pytest.raises(ValidationError):
            Chunk(**sample_chunk_data)

    def test_negative_page_number_rejected(self, sample_chunk_data):
        """page_number has ge=1 — page 0 or negative should be rejected."""
        sample_chunk_data["page_number"] = 0
        with pytest.raises(ValidationError):
            Chunk(**sample_chunk_data)


class TestGoldenQuestionModel:
    def test_valid_question_constructs(self, sample_golden_question):
        """Well-formed golden question data constructs cleanly."""
        q = GoldenQuestion(**sample_golden_question)
        assert q.category == "text"

    def test_invalid_category_rejected(self, sample_golden_question):
        """category is Literal['visual','table','text'] — other values reject."""
        sample_golden_question["category"] = "chart"  # not a valid category
        with pytest.raises(ValidationError):
            GoldenQuestion(**sample_golden_question)