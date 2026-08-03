from rag.retrieval import detect_fiscal_year


class TestFiscalYearDetection:
    def test_detects_various_year_formats(self):
        """detect_fiscal_year should match FY24, FY2024, fiscal 2024,
        and fiscal year 2024 syntax."""
        assert detect_fiscal_year("What was FY24 revenue?") == "FY2024"
        assert detect_fiscal_year("Revenue in FY2025") == "FY2025"
        assert detect_fiscal_year("data center in fiscal 2026") == "FY2026"
        assert detect_fiscal_year("fiscal year 2024 earnings") == "FY2024"

    def test_returns_none_when_no_year_mentioned(self):
        """Queries without any fiscal year reference return None
        so retrieval doesn't apply a filter."""
        assert detect_fiscal_year("Who is the CEO?") is None
        assert detect_fiscal_year("What is CUDA?") is None
        assert detect_fiscal_year("") is None