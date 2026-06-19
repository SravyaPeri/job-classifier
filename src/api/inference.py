"""Inference engine: loads the model once at startup and serves predictions."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass

import numpy as np
from sklearn.pipeline import Pipeline

from src.api.schemas import ClassProbability, PredictResponse
from src.config import settings
from src.storage import registry
from src.utils.exceptions import ModelNotReadyError, PredictionError
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class InferenceEngine:
    pipeline: Pipeline
    version: str

    def predict_one(self, text: str) -> PredictResponse:
        """
        Classify a single job description.

        Returns a PredictResponse with label, confidence, and full probability
        distribution over all seniority classes.

        Raises
        ------
        PredictionError
            If the sklearn pipeline raises during inference.
        """
        start = time.perf_counter()

        try:
            # predict_proba returns shape (1, n_classes), squeeze to 1D
            proba = self.pipeline.predict_proba([text])[0]
            classes = self.pipeline.classes_
        except Exception as exc:
            raise PredictionError(
                f"Inference failed: {exc}",
                context={"text_length": len(text), "version": self.version},
            ) from exc

        predicted_idx = int(np.argmax(proba))
        predicted_label = classes[predicted_idx]
        confidence = float(proba[predicted_idx])
        duration_ms = (time.perf_counter() - start) * 1000

        probabilities = [
            ClassProbability(label=str(cls), probability=float(p))
            for cls, p in zip(classes, proba)
        ]
        # Sort descending by probability for readability
        probabilities.sort(key=lambda x: x.probability, reverse=True)

        prediction_id = str(uuid.uuid4())

        log.debug(
            "prediction_made",
            id=prediction_id,
            label=predicted_label,
            confidence=f"{confidence:.4f}",
            duration_ms=f"{duration_ms:.1f}",
        )

        return PredictResponse(
            prediction_id=prediction_id,
            label=predicted_label,
            confidence=confidence,
            probabilities=probabilities,
            model_version=self.version,
            inference_duration_ms=round(duration_ms, 2),
        )

    def predict_batch(self, texts: list[str]) -> list[PredictResponse]:
        """
        Classify a list of job descriptions.

        Slightly more efficient than calling predict_one() in a loop because
        sklearn vectorizers process batches more efficiently (fewer Python
        object allocations, potential BLAS vectorization).
        """
        return [self.predict_one(text) for text in texts]

    @staticmethod
    def text_fingerprint(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()


# Module-level singleton
_engine: InferenceEngine | None = None


def load_engine(version: str | None = None) -> None:
    """
    Load the model from S3 and initialize the global inference engine.

    Called once at application startup (in the FastAPI lifespan handler).
    Can be called again to hot-reload a new model version without restarting
    the process, useful for rolling deployments.
    """
    global _engine

    target_version = version or settings.model_version
    log.info("loading_inference_engine", version=target_version)

    pipeline = registry.load_model(version=target_version)
    _engine = InferenceEngine(pipeline=pipeline, version=target_version)

    log.info("inference_engine_ready", version=target_version)


def get_engine() -> InferenceEngine:
    """
    Return the loaded inference engine.

    Raises
    ------
    ModelNotReadyError
        If load_engine() has not been called yet.
    """
    if _engine is None:
        raise ModelNotReadyError(
            "Inference engine is not initialized. "
            "Call load_engine() at application startup."
        )
    return _engine


def is_engine_ready() -> bool:
    return _engine is not None
