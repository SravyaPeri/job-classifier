"""
tests/integration/test_api.py

Integration tests for the FastAPI endpoints.

These tests spin up the full application (with a test database and a
mock inference engine) and test the HTTP interface end-to-end.

Key differences from unit tests:
  - Use the real FastAPI app, not mocked components
  - Use an in-memory SQLite database instead of PostgreSQL
  - Mock the inference engine to avoid S3 dependency in CI
  - Test the full request/response cycle including serialization
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.schemas import ClassProbability, PredictResponse
from src.config import get_settings


# Fixtures

def _make_predict_response(label: str = "senior", confidence: float = 0.88) -> PredictResponse:
    """Build a fake PredictResponse for mocking inference."""
    proba_map = {"entry": 0.05, "mid": 0.07, "senior": 0.88}
    proba_map[label] = confidence
    return PredictResponse(
        prediction_id="test-uuid-1234",
        label=label,
        confidence=confidence,
        probabilities=[
            ClassProbability(label=k, probability=v)
            for k, v in proba_map.items()
        ],
        model_version="v1",
        inference_duration_ms=12.5,
    )


@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with the app configured for testing.

    We patch:
      - The inference engine (avoids loading a real model from S3)
      - The database (uses SQLite in-memory instead of PostgreSQL)
    """
    import os
    os.environ["ENVIRONMENT"] = "testing"
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"

    # Clear the settings cache so our test env vars take effect
    get_settings.cache_clear()

    from src.api.app import create_app
    from src.db.database import create_tables

    app = create_app()

    with patch("src.api.inference._engine") as mock_engine:
        mock_engine.predict_one.return_value = _make_predict_response()
        mock_engine.version = "v1"

        with patch("src.api.inference.is_engine_ready", return_value=True):
            with patch("src.db.database.check_connection", return_value=True):
                with TestClient(app, raise_server_exceptions=True) as c:
                    yield c


# Health endpoints
class TestHealthEndpoints:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_loaded" in data
        assert "database_connected" in data
        assert "environment" in data

    def test_health_status_is_healthy(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"


# Predict endpoint

VALID_JD = (
    "We are looking for a Senior Software Engineer with 7+ years of experience "
    "in Python, distributed systems, and cloud infrastructure. You will lead "
    "architectural decisions and mentor junior engineers on our platform team."
)

SHORT_JD = "Short text"

INVALID_URL_TEXT = "Not a job description at all"


class TestPredictEndpoint:
    def test_predict_returns_200(self, client):
        response = client.post("/predict/", json={"text": VALID_JD})
        assert response.status_code == 200

    def test_predict_response_has_required_fields(self, client):
        data = client.post("/predict/", json={"text": VALID_JD}).json()
        assert "prediction_id" in data
        assert "label" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "model_version" in data
        assert "inference_duration_ms" in data

    def test_predict_label_is_valid_seniority(self, client):
        data = client.post("/predict/", json={"text": VALID_JD}).json()
        assert data["label"] in {"entry", "mid", "senior"}

    def test_predict_confidence_is_between_0_and_1(self, client):
        data = client.post("/predict/", json={"text": VALID_JD}).json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_probabilities_sum_to_one(self, client):
        data = client.post("/predict/", json={"text": VALID_JD}).json()
        total = sum(p["probability"] for p in data["probabilities"])
        assert abs(total - 1.0) < 0.01  # allow floating point tolerance

    def test_predict_rejects_empty_text(self, client):
        response = client.post("/predict/", json={"text": ""})
        assert response.status_code == 422

    def test_predict_rejects_too_short_text(self, client):
        response = client.post("/predict/", json={"text": SHORT_JD})
        assert response.status_code == 422

    def test_predict_rejects_missing_text_field(self, client):
        response = client.post("/predict/", json={})
        assert response.status_code == 422

    def test_predict_rejects_extra_fields(self, client):
        response = client.post("/predict/", json={"text": VALID_JD, "unknown_field": "value"})
        assert response.status_code == 422

    def test_predict_returns_prediction_id(self, client):
        data = client.post("/predict/", json={"text": VALID_JD}).json()
        pid = data["prediction_id"]
        assert isinstance(pid, str)
        assert len(pid) > 0


# Batch predict endpoint

class TestBatchPredictEndpoint:
    def test_batch_predict_returns_200(self, client):
        response = client.post("/predict/batch", json={"texts": [VALID_JD, VALID_JD]})
        assert response.status_code == 200

    def test_batch_predict_returns_correct_count(self, client):
        texts = [VALID_JD] * 3
        data = client.post("/predict/batch", json={"texts": texts}).json()
        assert data["batch_size"] == 3
        assert len(data["results"]) == 3

    def test_batch_predict_rejects_empty_list(self, client):
        response = client.post("/predict/batch", json={"texts": []})
        assert response.status_code == 422

    def test_batch_predict_returns_total_duration(self, client):
        data = client.post("/predict/batch", json={"texts": [VALID_JD]}).json()
        assert "total_duration_ms" in data
        assert data["total_duration_ms"] > 0


# Feedback endpoint

class TestFeedbackEndpoint:
    def test_feedback_correct_prediction(self, client):
        # First make a prediction to get an ID
        predict_data = client.post("/predict/", json={"text": VALID_JD}).json()
        pid = predict_data["prediction_id"]

        # Submit feedback
        response = client.post(
            f"/predict/{pid}/feedback",
            json={"is_correct": True},
        )
        assert response.status_code == 200

    def test_feedback_incorrect_requires_true_label(self, client):
        response = client.post(
            "/predict/nonexistent-id/feedback",
            json={"is_correct": False},  # missing true_label
        )
        assert response.status_code == 422

    def test_feedback_nonexistent_id_returns_404(self, client):
        response = client.post(
            "/predict/nonexistent-prediction-id/feedback",
            json={"is_correct": False, "true_label": "mid"},
        )
        assert response.status_code == 404
