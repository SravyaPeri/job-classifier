"""Training pipeline: cross-validation, model selection, and final fit."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import settings
from src.data.dataset import DatasetSplit
from src.data.preprocessor import JobDescriptionPreprocessor
from src.features.extractor import build_feature_extractor
from src.utils.exceptions import TrainingError
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class CrossValidationResult:
    """Results from a single cross-validation experiment."""
    model_name: str
    mean_f1: float
    std_f1: float
    mean_accuracy: float
    fit_time_seconds: float

    def __str__(self) -> str:
        return (
            f"{self.model_name}: "
            f"F1={self.mean_f1:.4f}±{self.std_f1:.4f}, "
            f"Acc={self.mean_accuracy:.4f}, "
            f"Time={self.fit_time_seconds:.1f}s"
        )


@dataclass
class TrainingResult:
    """Output of a completed training run."""
    pipeline: Pipeline
    model_name: str
    cv_results: list[CrossValidationResult]
    best_cv_f1: float
    training_duration_seconds: float
    label_classes: list[str] = field(default_factory=list)


def _candidate_classifiers() -> dict[str, object]:
    """
    Returns a dictionary of classifier name → unfitted classifier.

    We wrap LinearSVC in CalibratedClassifierCV because LinearSVC does not
    natively support predict_proba(), which we need for confidence scores.
    Platt scaling (CalibratedClassifierCV) adds this at a small cost.

    All random_state parameters are set from config to ensure reproducibility.
    """
    return {
        "logistic_regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            multi_class="multinomial",
            class_weight="balanced",  # compensates for class imbalance
            random_state=settings.random_seed,
        ),
        "logistic_regression_l1": LogisticRegression(
            C=0.5,
            max_iter=1000,
            solver="saga",
            penalty="l1",
            multi_class="multinomial",
            class_weight="balanced",
            random_state=settings.random_seed,
        ),
        "linear_svc": CalibratedClassifierCV(
            LinearSVC(
                C=1.0,
                max_iter=2000,
                class_weight="balanced",
                random_state=settings.random_seed,
            ),
            cv=3,
            method="isotonic",
        ),
        "sgd_log_loss": SGDClassifier(
            loss="modified_huber",  # supports predict_proba
            max_iter=1000,
            class_weight="balanced",
            random_state=settings.random_seed,
            n_jobs=-1,
        ),
    }


def _build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", JobDescriptionPreprocessor()),
            ("features", build_feature_extractor()),
            ("classifier", classifier),
        ],
        memory=None,  # set to a directory path to cache fitted transformers
    )


def run_cross_validation(
    pipeline: Pipeline,
    model_name: str,
    X: list[str],
    y: list[str],
) -> CrossValidationResult:
    """
    Run k-fold cross-validation and return aggregated metrics.

    We use macro-averaged F1 because our three classes (entry, mid, senior)
    are equally important to classify correctly, regardless of their
    frequency in the dataset.
    """
    kfold = StratifiedKFold(
        n_splits=settings.cross_validation_folds,
        shuffle=True,
        random_state=settings.random_seed,
    )

    cv_output = cross_validate(
        pipeline,
        X,
        y,
        cv=kfold,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        return_train_score=False,
        n_jobs=-1,  # parallelize folds across available CPUs
    )

    result = CrossValidationResult(
        model_name=model_name,
        mean_f1=float(np.mean(cv_output["test_f1_macro"])),
        std_f1=float(np.std(cv_output["test_f1_macro"])),
        mean_accuracy=float(np.mean(cv_output["test_accuracy"])),
        fit_time_seconds=float(np.sum(cv_output["fit_time"])),
    )

    log.info("cv_complete", **{
        "model": model_name,
        "mean_f1": f"{result.mean_f1:.4f}",
        "std_f1": f"{result.std_f1:.4f}",
        "mean_accuracy": f"{result.mean_accuracy:.4f}",
    })

    return result


def train(split: DatasetSplit) -> TrainingResult:
    """
    Full training pipeline:
      1. Run cross-validation for each candidate classifier
      2. Select the best-performing configuration
      3. Refit on the entire training set
      4. Return the fitted pipeline and training metadata

    Parameters
    ----------
    split : DatasetSplit
        Train/test split produced by dataset.create_split().

    Returns
    -------
    TrainingResult
        Contains the fitted pipeline and all CV metrics.

    Raises
    ------
    TrainingError
        If all candidate models fail during cross-validation.
    """
    log.info(
        "training_started",
        train_size=split.train_size,
        test_size=split.test_size,
        cv_folds=settings.cross_validation_folds,
    )

    start_time = time.perf_counter()
    candidates = _candidate_classifiers()
    cv_results: list[CrossValidationResult] = []

    for model_name, classifier in candidates.items():
        log.info("evaluating_model", model=model_name)
        try:
            pipeline = _build_pipeline(classifier)
            result = run_cross_validation(
                pipeline, model_name, split.X_train, split.y_train
            )
            cv_results.append(result)
        except Exception as exc:
            log.warning("model_cv_failed", model=model_name, error=str(exc))

    if not cv_results:
        raise TrainingError(
            "All candidate models failed during cross-validation.",
            context={"train_size": split.train_size},
        )

    # Select the model with the highest mean macro F1
    best_result = max(cv_results, key=lambda r: r.mean_f1)
    log.info(
        "best_model_selected",
        model=best_result.model_name,
        cv_f1=f"{best_result.mean_f1:.4f}",
    )

    # Refit the best configuration on the FULL training set
    best_classifier = candidates[best_result.model_name]
    final_pipeline = _build_pipeline(best_classifier)
    final_pipeline.fit(split.X_train, split.y_train)

    duration = time.perf_counter() - start_time
    log.info("training_complete", duration_seconds=f"{duration:.1f}")

    return TrainingResult(
        pipeline=final_pipeline,
        model_name=best_result.model_name,
        cv_results=cv_results,
        best_cv_f1=best_result.mean_f1,
        training_duration_seconds=duration,
        label_classes=list(final_pipeline.classes_) if hasattr(final_pipeline, "classes_") else settings.seniority_labels,
    )
