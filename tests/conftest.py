import pytest


@pytest.fixture
def sample_chunk_data():
    """A valid Chunk dict for testing model construction."""
    return {
        "chunk_id": "test_doc_p001_c00",
        "source_doc": "test.pdf",
        "fiscal_year": "FY2024",
        "page_number": 1,
        "chunk_index_on_page": 0,
        "text": "Sample chunk text for testing.",
        "char_count": 30,
    }


@pytest.fixture
def sample_golden_question():
    """A valid GoldenQuestion dict."""
    return {
        "question_id": "test_01",
        "category": "text",
        "question": "What year did NVIDIA IPO?",
        "ground_truth": "NVIDIA IPO'd in 1999.",
        "source_doc": "nvidia_fy24.pdf",
        "source_page": 1,
    }