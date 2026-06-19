#!/usr/bin/env python3
"""End-to-end training pipeline: load data, train, evaluate, and upload to S3."""

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure the project root is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.data.dataset import compute_fingerprint, create_split, load_csv
from src.models.evaluator import EvaluationReport, evaluate
from src.models.trainer import TrainingResult, train
from src.storage import registry
from src.utils.exceptions import InsufficientDataError, TrainingError
from src.utils.logging import configure_logging, get_logger

configure_logging()
log = get_logger(__name__)


def print_report(result: TrainingResult, report: EvaluationReport) -> None:
    separator = "─" * 60

    print(f"\n{separator}")
    print(f"  TRAINING COMPLETE: {result.model_name.upper()}")
    print(separator)
    print(f"  Model version   : {settings.model_version}")
    print(f"  Training time   : {result.training_duration_seconds:.1f}s")
    print(f"  Training samples: {result.training_duration_seconds}")
    print()
    print(f"  Cross-Validation Results (on training set):")
    for cv in sorted(result.cv_results, key=lambda r: r.mean_f1, reverse=True):
        marker = " ← selected" if cv.model_name == result.model_name else ""
        print(f"    {cv.model_name:35s}  F1={cv.mean_f1:.4f}±{cv.std_f1:.4f}{marker}")
    print()
    print(f"  Test Set Evaluation (held-out, never seen during training):")
    print(f"    Accuracy  : {report.accuracy:.2%}")
    print(f"    Macro F1  : {report.macro_f1:.4f}")
    print(f"    Macro P   : {report.macro_precision:.4f}")
    print(f"    Macro R   : {report.macro_recall:.4f}")
    print(f"    Test size : {report.test_size}")
    print()
    print(f"  Per-Class Breakdown:")
    print(f"    {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"    {'-'*52}")
    for m in report.per_class:
        print(
            f"    {m.label:<10} {m.precision:>10.4f} {m.recall:>10.4f} "
            f"{m.f1:>10.4f} {m.support:>10}"
        )
    print()
    print(f"  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"    Labels: {report.label_order}")
    for row in report.confusion_matrix:
        print(f"    {row}")
    print()

    gate = report.passes_quality_gate()
    gate_icon = "✓" if gate else "✗"
    print(f"  Quality Gate (macro F1 >= 0.70): {gate_icon} {'PASSED' if gate else 'FAILED'}")
    print(separator)


def run_training(data_path: Path, dry_run: bool = False) -> int:
    """
    Execute the full training pipeline.

    Returns
    -------
    int
        Exit code: 0 on success, 1 on failure.
    """
    log.info("pipeline_started", data_path=str(data_path), dry_run=dry_run)
    start = time.perf_counter()

    # Load data
    try:
        df = load_csv(data_path)
    except (FileNotFoundError, InsufficientDataError) as exc:
        log.error("data_load_failed", error=str(exc))
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 1

    fingerprint = compute_fingerprint(df)
    log.info("dataset_fingerprinted", md5=fingerprint, rows=len(df))

    # Split
    split = create_split(df)

    # Train
    try:
        result = train(split)
    except TrainingError as exc:
        log.error("training_failed", error=str(exc))
        print(f"\nERROR: Training failed: {exc}\n", file=sys.stderr)
        return 1

    # Evaluate
    report = evaluate(
        pipeline=result.pipeline,
        model_name=result.model_name,
        X_test=split.X_test,
        y_test=split.y_test,
    )

    print_report(result, report)

    # Quality gate
    if not report.passes_quality_gate():
        print(
            f"\nWARNING: Model did not pass the quality gate "
            f"(macro F1={report.macro_f1:.4f} < 0.70). "
            f"Not uploading to S3.\n",
            file=sys.stderr,
        )
        return 1

    if dry_run:
        print("\nDRY RUN: skipping S3 upload.\n")
        return 0

    # Upload
    try:
        s3_key = registry.save_model(
            pipeline=result.pipeline,
            evaluation=report,
            dataset_fingerprint=fingerprint,
            train_size=split.train_size,
        )
        print(f"\nModel uploaded to S3: s3://{settings.s3_model_bucket}/{s3_key}\n")
    except Exception as exc:
        log.error("upload_failed", error=str(exc))
        print(f"\nERROR: Failed to upload model: {exc}\n", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - start
    log.info("pipeline_complete", total_seconds=f"{elapsed:.1f}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and register a job seniority classification model."
    )
    parser.add_argument(
        "--data",
        default="data/raw/job_descriptions.csv",
        help="Path to the training CSV file (default: data/raw/job_descriptions.csv)",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Model version string to register (default: from config/env MODEL_VERSION)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train and evaluate but do not upload to S3",
    )
    args = parser.parse_args()

    if args.version:
        # Override the version from config for this run
        settings.model_version = args.version

    exit_code = run_training(Path(args.data), dry_run=args.dry_run)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
