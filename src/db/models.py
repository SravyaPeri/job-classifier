"""SQLAlchemy ORM models for the prediction log database."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    """
    Logs every prediction request received by the API.

    Design notes:
      - id uses UUID (not auto-increment integer) so IDs are globally unique
        across shards if we ever horizontally partition this table.
      - input_text_hash stores MD5 of the input for deduplication analysis
        without storing PII (full job descriptions can be long/sensitive).
      - model_version lets us correlate predictions with model releases.
      - is_correct is nullable, set via feedback endpoint if user confirms.
    """
    __tablename__ = "prediction_log"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    # Input
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    input_char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    input_text_hash: Mapped[str] = mapped_column(String(32), nullable=False, index=True)

    # Output
    predicted_label: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    entry_probability: Mapped[float] = mapped_column(Float, nullable=False)
    mid_probability: Mapped[float] = mapped_column(Float, nullable=False)
    senior_probability: Mapped[float] = mapped_column(Float, nullable=False)

    # Context
    model_version: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    inference_duration_ms: Mapped[float] = mapped_column(Float, nullable=True)

    # Feedback (nullable, filled in later)
    is_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    true_label: Mapped[str | None] = mapped_column(String(20), nullable=True)

    # Compound index for efficient dashboard queries
    __table_args__ = (
        Index("ix_prediction_log_version_label", "model_version", "predicted_label"),
        Index("ix_prediction_log_created_version", "created_at", "model_version"),
    )

    def __repr__(self) -> str:
        return (
            f"<PredictionLog id={self.id!r} "
            f"label={self.predicted_label!r} "
            f"confidence={self.confidence:.2f}>"
        )
