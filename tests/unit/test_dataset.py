"""
tests/unit/test_dataset.py

Unit tests for dataset loading and splitting logic.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.dataset import (
    DatasetSplit,
    compute_fingerprint,
    create_split,
    load_csv,
)
from src.utils.exceptions import DataValidationError, InsufficientDataError


def _make_csv(rows: list[dict], path: Path) -> Path:
    """Helper: write a list of dicts to a CSV file."""
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


def _make_balanced_rows(n_per_class: int = 30) -> list[dict]:
    """Helper: create a balanced set of labeled rows."""
    rows = []
    for label in ["entry", "mid", "senior"]:
        for i in range(n_per_class):
            rows.append({
                "text": f"This is a {label} level job description number {i} with enough text content to be valid.",
                "label": label,
            })
    return rows


class TestLoadCsv:
    def test_loads_valid_csv(self, tmp_path):
        rows = _make_balanced_rows(30)
        csv_path = _make_csv(rows, tmp_path / "data.csv")
        df = load_csv(csv_path)
        assert len(df) == 90
        assert set(df.columns) >= {"text", "label"}

    def test_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_csv("/nonexistent/path/data.csv")

    def test_raises_on_missing_columns(self, tmp_path):
        # CSV with wrong column names
        df = pd.DataFrame({"description": ["text"], "seniority": ["entry"]})
        path = tmp_path / "bad.csv"
        df.to_csv(path, index=False)
        with pytest.raises(DataValidationError, match="missing required columns"):
            load_csv(path)

    def test_raises_on_invalid_labels(self, tmp_path):
        rows = [{"text": "Some job description text here", "label": "executive"}]
        path = _make_csv(rows, tmp_path / "bad_labels.csv")
        with pytest.raises(DataValidationError, match="unrecognized labels"):
            load_csv(path)

    def test_raises_on_insufficient_data(self, tmp_path):
        # Only 3 rows, below minimum threshold
        rows = [
            {"text": "Entry level job description with enough text content", "label": "entry"},
            {"text": "Mid level job description with enough text content", "label": "mid"},
            {"text": "Senior level job description with enough text content", "label": "senior"},
        ]
        path = _make_csv(rows, tmp_path / "tiny.csv")
        with pytest.raises(InsufficientDataError):
            load_csv(path)

    def test_drops_null_rows_silently(self, tmp_path):
        rows = _make_balanced_rows(20)
        rows.append({"text": None, "label": "entry"})
        rows.append({"text": "Valid text content here", "label": None})
        path = _make_csv(rows, tmp_path / "with_nulls.csv")
        df = load_csv(path)
        assert df["text"].notna().all()
        assert df["label"].notna().all()


class TestCreateSplit:
    def test_creates_correct_sizes(self):
        rows = _make_balanced_rows(40)
        df = pd.DataFrame(rows)
        split = create_split(df)
        # 120 total, 20% test = 24 test, 96 train (approximate due to stratification)
        assert split.total_size == 120
        assert split.test_size > 0
        assert split.train_size > split.test_size

    def test_all_labels_present_in_train(self):
        rows = _make_balanced_rows(40)
        df = pd.DataFrame(rows)
        split = create_split(df)
        train_labels = set(split.y_train)
        assert "entry" in train_labels
        assert "mid" in train_labels
        assert "senior" in train_labels

    def test_all_labels_present_in_test(self):
        rows = _make_balanced_rows(40)
        df = pd.DataFrame(rows)
        split = create_split(df)
        test_labels = set(split.y_test)
        assert "entry" in test_labels
        assert "mid" in test_labels
        assert "senior" in test_labels

    def test_no_overlap_between_train_and_test(self):
        rows = _make_balanced_rows(40)
        df = pd.DataFrame(rows)
        split = create_split(df)
        train_set = set(split.X_train)
        test_set = set(split.X_test)
        # No text should appear in both train and test
        assert len(train_set & test_set) == 0

    def test_split_is_deterministic(self):
        rows = _make_balanced_rows(40)
        df = pd.DataFrame(rows)
        split1 = create_split(df)
        split2 = create_split(df)
        assert split1.X_train == split2.X_train
        assert split1.y_train == split2.y_train


class TestComputeFingerprint:
    def test_same_data_same_fingerprint(self):
        df = pd.DataFrame(_make_balanced_rows(10))
        fp1 = compute_fingerprint(df)
        fp2 = compute_fingerprint(df)
        assert fp1 == fp2

    def test_different_data_different_fingerprint(self):
        df1 = pd.DataFrame(_make_balanced_rows(10))
        df2 = pd.DataFrame(_make_balanced_rows(11))
        assert compute_fingerprint(df1) != compute_fingerprint(df2)

    def test_fingerprint_is_hex_string(self):
        df = pd.DataFrame(_make_balanced_rows(10))
        fp = compute_fingerprint(df)
        assert isinstance(fp, str)
        assert len(fp) == 32  # MD5 produces 32 hex characters
        int(fp, 16)  # raises ValueError if not valid hex
