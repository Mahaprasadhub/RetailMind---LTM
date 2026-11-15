"""Evaluation utilities for Day 12 sentiment models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day12"


def evaluate_sentiment_model(model, texts: list[str], labels: list[int]) -> dict:
    """Compute accuracy, precision, recall, F1, confusion matrix and report for a saved model."""
    predictions = model.predict(texts)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(labels, predictions, target_names=["Negative", "Positive"], digits=4, zero_division=0),
    }
    return metrics


def save_confusion_matrix(path: str | Path, labels: list[int], predictions: list[int]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["actual_negative", "actual_positive"])
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        writer.writerow(matrix[0].tolist())
        writer.writerow(matrix[1].tolist())


def export_model_comparison(path: str | Path, comparison_rows: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model_name", "accuracy", "precision", "recall", "f1_score"]
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)


def main() -> None:
    print(json.dumps({"status": "Evaluation utilities are available."}, indent=2))


if __name__ == "__main__":
    main()
