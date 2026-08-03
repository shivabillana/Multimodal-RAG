from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from rag.models import GenerationResult


client = TestClient(app)


class TestHealthCheck:
    def test_root_returns_ok(self):
        """GET / should return {"status": "ok"} for App Runner's liveness probe."""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestQueryEndpoint:
    def test_query_calls_pipeline_and_returns_result(self):
        """POST /query with a valid question should call answer_question
        and return the GenerationResult as JSON. LLM/Qdrant are mocked."""
        # Build a fake result our mocked answer_question will return
        fake_result = GenerationResult(
            question="What was FY24 revenue?",
            answer="$60.9 billion.",
            citations=[],
            retrieved=[],
            model="gpt-4o-mini",
            latency_ms=1234,
        )

        # Patch answer_question in the api.main module (where it's imported).
        # Note: we patch WHERE it's used, not where it's defined.
        with patch("api.main.answer_question", return_value=fake_result):
            response = client.post(
                "/query",
                json={"question": "What was FY24 revenue?"},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "$60.9 billion."
        assert data["model"] == "gpt-4o-mini"
        assert data["latency_ms"] == 1234

    def test_query_rejects_empty_question(self):
        """QueryRequest has min_length=1 on question — empty should be 422."""
        response = client.post("/query", json={"question": ""})
        assert response.status_code == 422