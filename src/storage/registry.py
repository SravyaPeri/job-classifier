"""Model artifact registry backed by AWS S3."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass

import boto3
import joblib
from botocore.exceptions import ClientError
from sklearn.pipeline import Pipeline

from src.config import settings
from src.models.evaluator import EvaluationReport
from src.utils.exceptions import ArtifactDownloadError, ArtifactUploadError, ModelNotFoundError
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class ModelMetadata:
    """
    Everything you need to know about a model version without loading it.

    Stored alongside the model artifact in S3 so you can compare versions,
    audit deployments, and reproduce training runs.
    """
    version: str
    model_name: str
    trained_at: str          # ISO 8601 timestamp
    dataset_fingerprint: str # MD5 of the training dataset
    train_size: int
    evaluation: dict         # serialized EvaluationReport
    python_packages: dict    # key library versions for reproducibility

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "model_name": self.model_name,
            "trained_at": self.trained_at,
            "dataset_fingerprint": self.dataset_fingerprint,
            "train_size": self.train_size,
            "evaluation": self.evaluation,
            "python_packages": self.python_packages,
        }


def _get_s3_client():
    kwargs = {
        "region_name": settings.aws_region,
        "aws_access_key_id": settings.aws_access_key_id,
        "aws_secret_access_key": settings.aws_secret_access_key,
    }
    if settings.aws_endpoint_url:
        kwargs["endpoint_url"] = settings.aws_endpoint_url

    return boto3.client("s3", **kwargs)


def _ensure_bucket(s3_client, bucket: str) -> None:
    try:
        s3_client.head_bucket(Bucket=bucket)
    except ClientError:
        s3_client.create_bucket(Bucket=bucket)
        log.info("s3_bucket_created", bucket=bucket)


def save_model(
    pipeline: Pipeline,
    evaluation: EvaluationReport,
    dataset_fingerprint: str,
    train_size: int,
) -> str:
    """
    Serialize and upload a fitted pipeline and its metadata to S3.

    The pipeline is serialized with joblib (more efficient than pickle for
    large numpy arrays in TF-IDF matrices). Metadata is stored as JSON
    alongside the artifact for easy inspection without loading the model.

    Returns
    -------
    str
        The S3 key of the uploaded model artifact.

    Raises
    ------
    ArtifactUploadError
        If the S3 upload fails.
    """
    import sklearn
    import numpy

    s3 = _get_s3_client()
    _ensure_bucket(s3, settings.s3_model_bucket)

    # Serialize pipeline to an in-memory buffer, avoids writing to disk
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=("zlib", 3))
    buffer.seek(0)

    # Upload model artifact
    try:
        s3.put_object(
            Bucket=settings.s3_model_bucket,
            Key=settings.model_s3_key,
            Body=buffer.read(),
            ContentType="application/octet-stream",
            Metadata={
                "model-version": settings.model_version,
                "model-name": evaluation.model_name,
                "macro-f1": str(round(evaluation.macro_f1, 4)),
            },
        )
        log.info(
            "model_artifact_uploaded",
            bucket=settings.s3_model_bucket,
            key=settings.model_s3_key,
        )
    except ClientError as exc:
        raise ArtifactUploadError(
            f"Failed to upload model artifact: {exc}",
            context={"bucket": settings.s3_model_bucket, "key": settings.model_s3_key},
        ) from exc

    # Upload metadata JSON
    metadata = ModelMetadata(
        version=settings.model_version,
        model_name=evaluation.model_name,
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dataset_fingerprint=dataset_fingerprint,
        train_size=train_size,
        evaluation=evaluation.to_dict(),
        python_packages={
            "scikit-learn": sklearn.__version__,
            "numpy": numpy.__version__,
        },
    )

    try:
        s3.put_object(
            Bucket=settings.s3_model_bucket,
            Key=settings.metadata_s3_key,
            Body=json.dumps(metadata.to_dict(), indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        log.info("model_metadata_uploaded", key=settings.metadata_s3_key)
    except ClientError as exc:
        raise ArtifactUploadError(
            f"Failed to upload model metadata: {exc}",
            context={"key": settings.metadata_s3_key},
        ) from exc

    return settings.model_s3_key


def load_model(version: str | None = None) -> Pipeline:
    """
    Download and deserialize a model pipeline from S3.

    Parameters
    ----------
    version : str, optional
        Model version to load. Defaults to settings.model_version.

    Returns
    -------
    Pipeline
        A fitted sklearn Pipeline ready for inference.

    Raises
    ------
    ModelNotFoundError
        If the requested version does not exist in S3.
    ArtifactDownloadError
        If the download or deserialization fails.
    """
    target_version = version or settings.model_version
    s3_key = f"models/{target_version}/classifier.joblib"

    s3 = _get_s3_client()

    try:
        response = s3.get_object(Bucket=settings.s3_model_bucket, Key=s3_key)
        buffer = io.BytesIO(response["Body"].read())
        pipeline = joblib.load(buffer)
        log.info("model_loaded", version=target_version, key=s3_key)
        return pipeline
    except ClientError as exc:
        error_code = exc.response["Error"]["Code"]
        if error_code in ("NoSuchKey", "404"):
            raise ModelNotFoundError(
                f"Model version '{target_version}' not found in S3.",
                context={"bucket": settings.s3_model_bucket, "key": s3_key},
            ) from exc
        raise ArtifactDownloadError(
            f"Failed to download model from S3: {exc}",
            context={"bucket": settings.s3_model_bucket, "key": s3_key},
        ) from exc


def load_metadata(version: str | None = None) -> dict:
    """
    Load model metadata JSON from S3 without loading the model itself.

    Useful for health checks and /info endpoints, cheap to call.
    """
    target_version = version or settings.model_version
    s3_key = f"models/{target_version}/metadata.json"

    s3 = _get_s3_client()
    try:
        response = s3.get_object(Bucket=settings.s3_model_bucket, Key=s3_key)
        return json.loads(response["Body"].read().decode("utf-8"))
    except ClientError as exc:
        error_code = exc.response["Error"]["Code"]
        if error_code in ("NoSuchKey", "404"):
            raise ModelNotFoundError(
                f"Metadata for version '{target_version}' not found.",
                context={"key": s3_key},
            ) from exc
        raise ArtifactDownloadError(str(exc)) from exc


def list_versions() -> list[str]:
    """
    List all available model versions in the S3 bucket.

    Returns version strings (e.g., ["v1", "v2"]) by inspecting
    the S3 key prefix structure.
    """
    s3 = _get_s3_client()
    try:
        _ensure_bucket(s3, settings.s3_model_bucket)
        response = s3.list_objects_v2(
            Bucket=settings.s3_model_bucket,
            Prefix="models/",
            Delimiter="/",
        )
        prefixes = response.get("CommonPrefixes", [])
        versions = [p["Prefix"].split("/")[1] for p in prefixes]
        return sorted(versions)
    except ClientError as exc:
        log.warning("list_versions_failed", error=str(exc))
        return []
