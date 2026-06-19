"""Pydantic v2 schemas for API request/response validation."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# Request schemas

class PredictRequest(BaseModel):
    """Body for POST /predict."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: Annotated[str, Field(
        min_length=20,
        max_length=50_000,
        description="Raw job description text to classify.",
        examples=["We are looking for an entry-level Python engineer with 1-2 years of experience..."],
    )]

    @field_validator("text")
    @classmethod
    def text_must_have_content(cls, v: str) -> str:
        # Strip and re-check, avoids accepting "   " (all whitespace)
        stripped = v.strip()
        if len(stripped) < 20:
            raise ValueError("Job description is too short to classify reliably.")
        return stripped


class BatchPredictRequest(BaseModel):
    """Body for POST /predict/batch, classify multiple JDs at once."""

    model_config = ConfigDict(extra="forbid")

    texts: Annotated[list[str], Field(
        min_length=1,
        max_length=50,
        description="List of job description texts. Maximum 50 per batch.",
    )]

    @model_validator(mode="after")
    def validate_texts(self) -> "BatchPredictRequest":
        for i, text in enumerate(self.texts):
            if len(text.strip()) < 20:
                raise ValueError(f"texts[{i}] is too short (minimum 20 characters).")
        return self


class FeedbackRequest(BaseModel):
    """Body for POST /predict/{id}/feedback, label a prediction as correct/incorrect."""

    model_config = ConfigDict(extra="forbid")

    is_correct: bool
    true_label: Annotated[str | None, Field(
        default=None,
        description="The actual seniority level, if known. Required when is_correct=False.",
        pattern=r"^(entry|mid|senior)$",
    )] = None

    @model_validator(mode="after")
    def true_label_required_when_wrong(self) -> "FeedbackRequest":
        if not self.is_correct and self.true_label is None:
            raise ValueError("true_label is required when is_correct is False.")
        return self


# Response schemas

class ClassProbability(BaseModel):
    """Probability for a single seniority class."""
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    """Response for a single prediction request."""
    prediction_id: str
    label: str = Field(description="Predicted seniority level: entry, mid, or senior")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in the top prediction")
    probabilities: list[ClassProbability] = Field(
        description="Full probability distribution over all classes"
    )
    model_version: str
    inference_duration_ms: float


class BatchPredictResponse(BaseModel):
    """Response for a batch prediction request."""
    results: list[PredictResponse]
    batch_size: int
    total_duration_ms: float


class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str
    model_loaded: bool
    model_version: str | None
    database_connected: bool
    environment: str


class ModelInfoResponse(BaseModel):
    """Response for GET /model/info, model metadata without loading the model."""
    version: str
    model_name: str
    trained_at: str
    macro_f1: float
    accuracy: float
    train_size: int
    label_order: list[str]


class ErrorResponse(BaseModel):
    """Standard error response body."""
    error: str
    detail: str | None = None
    request_id: str | None = None
