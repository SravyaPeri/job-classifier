"""Central configuration module."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # silently ignore unknown env vars
        protected_namespaces=("settings_",),  # allow model_version etc.
    )

    # App
    app_name: str = "Job Seniority Classifier"
    app_version: str = "1.0.0"
    environment: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Database
    database_url: str = Field(
        default="postgresql://classifier:classifier@localhost:5432/jobclassifier",
        description="PostgreSQL connection string",
    )

    # AWS / LocalStack
    aws_access_key_id: str = "test"
    aws_secret_access_key: str = "test"
    aws_region: str = "us-east-1"
    aws_endpoint_url: str | None = Field(
        default="http://localhost:4566",
        description="Override to None in production to use real AWS",
    )
    s3_model_bucket: str = "job-classifier-models"

    # ML
    model_version: str = "v1"
    min_training_samples: int = 50
    test_split_ratio: float = 0.2
    cross_validation_folds: int = 5
    random_seed: int = 42

    # Labels
    seniority_labels: list[str] = ["entry", "mid", "senior"]

    @computed_field
    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @computed_field
    @property
    def is_testing(self) -> bool:
        return self.environment == "testing"

    @computed_field
    @property
    def model_s3_key(self) -> str:
        return f"models/{self.model_version}/classifier.joblib"

    @computed_field
    @property
    def metadata_s3_key(self) -> str:
        return f"models/{self.model_version}/metadata.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Module-level singleton, import this directly in most cases
settings = get_settings()
