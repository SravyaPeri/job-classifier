"""FastAPI application factory with lifespan management."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api import inference
from src.api.routes import health, predict
from src.config import settings
from src.db.database import create_tables
from src.utils.exceptions import ClassifierError, ModelNotFoundError
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application startup and shutdown lifecycle.

    Startup:
      1. Configure structured logging
      2. Create database tables (idempotent)
      3. Load the ML model from S3 into memory

    Shutdown:
      - Logs shutdown event (connection pools close automatically via SQLAlchemy GC)
    """
    # Startup
    configure_logging()
    log.info("application_starting", version=settings.app_version, env=settings.environment)

    create_tables()

    try:
        inference.load_engine()
    except ModelNotFoundError:
        log.warning(
            "model_not_found_at_startup",
            message="No trained model found in S3. Run 'python scripts/train.py' first.",
        )
    except Exception as exc:
        log.error("model_load_failed", error=str(exc))

    log.info("application_ready")
    yield

    # Shutdown
    log.info("application_shutting_down")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "ML-powered API that classifies job descriptions by seniority level "
            "(entry, mid, senior). Built with scikit-learn, FastAPI, PostgreSQL, and AWS S3."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else [],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # Global exception handlers
    @app.exception_handler(ClassifierError)
    async def classifier_error_handler(request: Request, exc: ClassifierError):
        log.warning("handled_classifier_error", error=str(exc), context=exc.context)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": exc.message, "detail": str(exc.context)},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        log.error("unhandled_exception", error=str(exc), path=str(request.url))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "An unexpected error occurred."},
        )

    # Routes
    app.include_router(health.router)
    app.include_router(predict.router)

    return app


app = create_app()
