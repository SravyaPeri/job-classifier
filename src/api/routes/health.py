"""Health check and model information endpoints."""

from __future__ import annotations

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from src.api import inference
from src.api.schemas import HealthResponse, ModelInfoResponse
from src.config import settings
from src.db.database import check_connection
from src.storage import registry
from src.utils.exceptions import ModelNotFoundError
from src.utils.logging import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["Operations"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns 200 if the service is ready to serve predictions, 503 otherwise.",
)
def health_check() -> JSONResponse:
    model_ready = inference.is_engine_ready()
    db_ok = check_connection()

    healthy = model_ready and db_ok

    payload = HealthResponse(
        status="healthy" if healthy else "degraded",
        model_loaded=model_ready,
        model_version=settings.model_version if model_ready else None,
        database_connected=db_ok,
        environment=settings.environment,
    )

    status_code = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(content=payload.model_dump(), status_code=status_code)


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Model metadata",
    description="Returns version, training metrics, and configuration of the loaded model.",
)
def model_info() -> ModelInfoResponse:
    try:
        metadata = registry.load_metadata()
    except ModelNotFoundError:
        return JSONResponse(
            content={"error": "Model metadata not found. Has a model been trained?"},
            status_code=status.HTTP_404_NOT_FOUND,
        )

    evaluation = metadata.get("evaluation", {})
    return ModelInfoResponse(
        version=metadata["version"],
        model_name=metadata["model_name"],
        trained_at=metadata["trained_at"],
        macro_f1=evaluation.get("macro_f1", 0.0),
        accuracy=evaluation.get("accuracy", 0.0),
        train_size=metadata.get("train_size", 0),
        label_order=evaluation.get("label_order", settings.seniority_labels),
    )


@router.get(
    "/model/versions",
    summary="List available model versions",
    description="Returns all model versions stored in S3.",
)
def list_model_versions() -> dict:
    versions = registry.list_versions()
    return {"versions": versions, "current": settings.model_version}
