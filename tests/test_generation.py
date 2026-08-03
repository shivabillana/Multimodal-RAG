from rag.generation import _extract_citations
from rag.models import RetrievalResult


def _make_results(n: int) -> list[RetrievalResult]:
    """Build N dummy retrieval results — for citation extraction we only
    care about which index maps to which chunk, not the actual text/score."""
    return [
        RetrievalResult(
            chunk_id=f"doc_p{i:03d}_c00",
            source_doc="nvidia_fy24.pdf",
            fiscal_year="FY2024",
            page_number=i + 1,
            text=f"Chunk {i}",
            image_path=f"page_images/doc/page_{i+1:03d}.png",
            score=0.9,
        )
        for i in range(n)
    ]


class TestCitationExtraction:
    def test_single_bracket_citation(self):
        """[1] should map to the first retrieved chunk."""
        answer = "Revenue was $60.9B [1]."
        results = _make_results(3)
        citations = _extract_citations(answer, results)

        assert len(citations) == 1
        assert citations[0].index == 1
        assert citations[0].page_number == 1  # results[0]

    def test_multi_number_bracket_citation(self):
        """[1, 3] should extract as two separate citations, both valid."""
        answer = "Revenue was $60.9B [1, 3]. Growth was 217% [2]."
        results = _make_results(3)
        citations = _extract_citations(answer, results)

        # Should extract 1, 3, 2 in order of first appearance
        indices = [c.index for c in citations]
        assert 1 in indices
        assert 3 in indices
        assert 2 in indices
        assert len(citations) == 3