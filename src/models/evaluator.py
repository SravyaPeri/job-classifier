"""Model evaluation: generates a performance report after training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import settings
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class ClassMetrics:
    label: str
    precision: float
    recall: float
    f1: float
    support: int  # number of test samples with this label


@dataclass
class EvaluationReport:
    """
    Complete evaluation report for a trained model.

    This is what gets stored in model metadata (JSON in S3) alongside
    the serialized pipeline. When reviewing historical model versions,
    you can compare reports without reloading the models.
    """
    model_name: str
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    per_class: list[ClassMetrics]
    confusion_matrix: list[list[int]]
    label_order: list[str]
    test_size: int

    def passes_quality_gate(self, min_macro_f1: float = 0.70) -> bool:
        """
        Simple quality gate: refuse to register a model below a minimum F1.

        In a production MLOps system this would also check:
          - No class F1 below a floor (e.g., 0.50)
          - Performance regression vs. the currently deployed model
          - Data drift between training and serving distributions
        """
        return self.macro_f1 >= min_macro_f1

    def to_dict(self) -> dict:
        """Serialize to a plain dict for JSON storage in S3."""
        return {
            "model_name": self.model_name,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "test_size": self.test_size,
            "label_order": self.label_order,
            "per_class": [
                {
                    "label": m.label,
                    "precision": round(m.precision, 4),
                    "recall": round(m.recall, 4),
                    "f1": round(m.f1, 4),
                    "support": m.support,
                }
                for m in self.per_class
            ],
            "confusion_matrix": self.confusion_matrix,
        }

    def summary(self) -> str:
        """Human-readable one-liner for logs."""
        return (
            f"Accuracy={self.accuracy:.2%}, "
            f"Macro-F1={self.macro_f1:.4f}, "
            f"Test-N={self.test_size}"
        )


def evaluate(
    pipeline: Pipeline,
    model_name: str,
    X_test: list[str],
    y_test: list[str],
) -> EvaluationReport:
    """
    Evaluate a fitted pipeline on the held-out test set.

    Parameters
    ----------
    pipeline : Pipeline
        A fitted sklearn Pipeline (from trainer.train()).
    model_name : str
        Name of the winning classifier configuration.
    X_test : list[str]
        Raw (uncleaned) job description texts from the test split.
    y_test : list[str]
        True labels for the test split.

    Returns
    -------
    EvaluationReport
        Comprehensive metrics report.
    """
    log.info("evaluation_started", test_size=len(X_test))

    y_pred = pipeline.predict(X_test)
    labels = settings.seniority_labels

    # Compute per-class metrics
    precision_per_class = precision_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
    recall_per_class = recall_score(y_test, y_pred, labels=labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0)

    # Count support (true instances) per class
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    support_per_class = cm.sum(axis=1).tolist()

    per_class_metrics = [
        ClassMetrics(
            label=label,
            precision=float(precision_per_class[i]),
            recall=float(recall_per_class[i]),
            f1=float(f1_per_class[i]),
            support=int(support_per_class[i]),
        )
        for i, label in enumerate(labels)
    ]

    report = EvaluationReport(
        model_name=model_name,
        accuracy=float(accuracy_score(y_test, y_pred)),
        macro_f1=float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        macro_precision=float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        per_class=per_class_metrics,
        confusion_matrix=cm.tolist(),
        label_order=labels,
        test_size=len(y_test),
    )

    log.info("evaluation_complete", **{
        "accuracy": f"{report.accuracy:.2%}",
        "macro_f1": f"{report.macro_f1:.4f}",
        "passes_quality_gate": report.passes_quality_gate(),
    })

    # Log per-class breakdown at debug level
    for m in per_class_metrics:
        log.debug(
            "class_metrics",
            label=m.label,
            precision=f"{m.precision:.4f}",
            recall=f"{m.recall:.4f}",
            f1=f"{m.f1:.4f}",
            support=m.support,
        )

    return report
