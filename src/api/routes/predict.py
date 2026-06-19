"""Prediction endpoints: single and batch job description classification."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.api import inference
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    FeedbackRequest,
    PredictRequest,
    PredictResponse,
)
from src.db.database import get_db_session
from src.db.models import PredictionLog
from src.utils.exceptions import ModelNotReadyError, PredictionError
from src.utils.logging import get_logger

log = get_logger(__name__)
router = APIRouter(prefix="/predict", tags=["Predictions"])


def _get_session():
    with get_db_session() as session:
        yield session


def _log_prediction(session: Session, response: PredictResponse, text: str) -> None:
    try:
        proba_map = {p.label: p.probability for p in response.probabilities}
        record = PredictionLog(
            id=response.prediction_id,
            input_text=text[:10_000],  # truncate very long JDs
            input_char_count=len(text),
            input_text_hash=inference.InferenceEngine.text_fingerprint(text),
            predicted_label=response.label,
            confidence=response.confidence,
            entry_probability=proba_map.get("entry", 0.0),
            mid_probability=proba_map.get("mid", 0.0),
            senior_probability=proba_map.get("senior", 0.0),
            model_version=response.model_version,
            inference_duration_ms=response.inference_duration_ms,
        )
        session.add(record)
        session.commit()
    except Exception as exc:
        log.warning("prediction_log_failed", error=str(exc), prediction_id=response.prediction_id)


@router.post(
    "/",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify a single job description",
    description=(
        "Accepts a raw job description and returns the predicted seniority level "
        "(entry, mid, or senior) along with confidence scores for all classes."
    ),
)
def predict_single(
    body: PredictRequest,
    session: Session = Depends(_get_session),
) -> PredictResponse:
    try:
        engine = inference.get_engine()
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Please try again shortly.",
        ) from exc

    try:
        result = engine.predict_one(body.text)
    except PredictionError as exc:
        log.error("prediction_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal error.",
        ) from exc

    _log_prediction(session, result, body.text)
    return result


@router.post(
    "/batch",
    response_model=BatchPredictResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify multiple job descriptions in one request",
    description="Accepts up to 50 job descriptions and returns predictions for each.",
)
def predict_batch(
    body: BatchPredictRequest,
    session: Session = Depends(_get_session),
) -> BatchPredictResponse:
    try:
        engine = inference.get_engine()
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet.",
        ) from exc

    start = time.perf_counter()

    results = []
    for text in body.texts:
        try:
            result = engine.predict_one(text)
            _log_prediction(session, result, text)
            results.append(result)
        except PredictionError as exc:
            log.warning("batch_item_failed", error=str(exc))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction failed for one or more items: {exc}",
            ) from exc

    total_ms = (time.perf_counter() - start) * 1000
    return BatchPredictResponse(
        results=results,
        batch_size=len(results),
        total_duration_ms=round(total_ms, 2),
    )


@router.post(
    "/{prediction_id}/feedback",
    status_code=status.HTTP_200_OK,
    summary="Submit feedback for a prediction",
    description="Mark a prediction as correct or incorrect. Used to improve future models.",
)
def submit_feedback(
    prediction_id: str,
    body: FeedbackRequest,
    session: Session = Depends(_get_session),
) -> dict:
    record = session.get(PredictionLog, prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction '{prediction_id}' not found.",
        )

    record.is_correct = body.is_correct
    record.true_label = body.true_label
    session.commit()

    log.info(
        "feedback_received",
        prediction_id=prediction_id,
        is_correct=body.is_correct,
        true_label=body.true_label,
    )
    return {"status": "ok", "prediction_id": prediction_id}
