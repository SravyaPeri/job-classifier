"""Dataset management: loading, validation, and train/test splitting."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import settings
from src.utils.exceptions import DataValidationError, InsufficientDataError
from src.utils.logging import get_logger

log = get_logger(__name__)

REQUIRED_COLUMNS = {"text", "label"}
VALID_LABELS = set(settings.seniority_labels)


@dataclass(frozen=True)
class DatasetSplit:
    X_train: list[str]
    X_test: list[str]
    y_train: list[str]
    y_test: list[str]

    @property
    def train_size(self) -> int:
        return len(self.X_train)

    @property
    def test_size(self) -> int:
        return len(self.X_test)

    @property
    def total_size(self) -> int:
        return self.train_size + self.test_size

    def class_distribution(self, split: str = "train") -> dict[str, int]:
        labels = self.y_train if split == "train" else self.y_test
        counts: dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return counts


def load_csv(path: str | Path) -> pd.DataFrame:
    """
    Load a CSV file and return a validated DataFrame.

    Raises
    ------
    DataValidationError
        If required columns are missing or labels are invalid.
    InsufficientDataError
        If the dataset is too small to train on.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    log.info("loading_dataset", path=str(path))

    df = pd.read_csv(path)
    _validate_dataframe(df, source=str(path))

    # Drop rows with null text or label, log how many we dropped
    original_count = len(df)
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    df = df[df["text"].str.strip() != ""]
    df = df[df["label"].isin(VALID_LABELS)]

    dropped = original_count - len(df)
    if dropped > 0:
        log.warning("dropped_invalid_rows", count=dropped, path=str(path))

    if len(df) < settings.min_training_samples:
        raise InsufficientDataError(
            f"Dataset has only {len(df)} valid samples; "
            f"minimum required is {settings.min_training_samples}.",
            context={"path": str(path), "valid_count": len(df)},
        )

    log.info(
        "dataset_loaded",
        total_rows=len(df),
        label_counts=df["label"].value_counts().to_dict(),
    )
    return df


def create_split(df: pd.DataFrame) -> DatasetSplit:
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=settings.test_split_ratio,
        random_state=settings.random_seed,
    )

    indices = list(splitter.split(df["text"], df["label"]))
    train_idx, test_idx = indices[0]

    split = DatasetSplit(
        X_train=df["text"].iloc[train_idx].tolist(),
        X_test=df["text"].iloc[test_idx].tolist(),
        y_train=df["label"].iloc[train_idx].tolist(),
        y_test=df["label"].iloc[test_idx].tolist(),
    )

    log.info(
        "dataset_split_created",
        train_size=split.train_size,
        test_size=split.test_size,
        train_distribution=split.class_distribution("train"),
        test_distribution=split.class_distribution("test"),
    )
    return split


def compute_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute a stable MD5 fingerprint for a dataset.

    Used in model metadata to track which exact dataset version produced
    a given model, essential for reproducibility and debugging.
    """
    content = df.to_csv(index=False).encode("utf-8")
    return hashlib.md5(content).hexdigest()


def _validate_dataframe(df: pd.DataFrame, source: str) -> None:
    """Raise DataValidationError if the dataframe doesn't meet our schema."""
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Dataset is missing required columns: {missing}",
            context={"source": source, "found_columns": list(df.columns)},
        )

    invalid_labels = set(df["label"].dropna().unique()) - VALID_LABELS
    if invalid_labels:
        raise DataValidationError(
            f"Dataset contains unrecognized labels: {invalid_labels}. "
            f"Valid labels are: {VALID_LABELS}",
            context={"source": source, "invalid_labels": list(invalid_labels)},
        )
