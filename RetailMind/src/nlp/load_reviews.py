"""Load and inspect product-review datasets for Day 12 NLP sentiment work."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIRECTORY = PROJECT_ROOT / "data"


def _candidate_dataset_paths(dataset_directory: str | Path | None = None) -> list[Path]:
    base_dir = Path(dataset_directory) if dataset_directory is not None else DEFAULT_DATASET_DIRECTORY
    if base_dir.is_file():
        return [base_dir]
    paths: list[Path] = []
    if base_dir.is_dir():
        for candidate in sorted(base_dir.rglob("*.csv")):
            lowercase_name = candidate.name.lower()
            if any(token in lowercase_name for token in ("amazon", "review", "polarity")):
                paths.append(candidate)
        if not paths:
            paths.extend(sorted(base_dir.rglob("*.csv")))
    return paths


def find_reviews_dataset(dataset_directory: str | Path | None = None) -> Path | None:
    """Find a local Amazon review CSV if one is already present in the project."""
    for path in _candidate_dataset_paths(dataset_directory):
        if path.is_file():
            return path
    return None


def _normalise_label(value) -> int | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if cleaned.lower() in {"positive", "pos", "1", "true", "yes"}:
        return 1
    if cleaned.lower() in {"negative", "neg", "0", "false", "no"}:
        return 0
    try:
        label = int(float(cleaned))
    except ValueError:
        return None
    if label in {0, 1}:
        return label
    return None


def _coalesce(row: dict, *names: str) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def load_reviews(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 100_000,
    label_column: str | None = None,
    title_column: str | None = None,
    content_column: str | None = None,
) -> tuple[list[dict], dict, Path | None]:
    """Load a small review sample without dragging in the full Amazon dataset."""
    dataset_path = find_reviews_dataset(dataset_directory)
    if dataset_path is None:
        raise FileNotFoundError(
            "Amazon review dataset not found. Download the Amazon Polarity CSV files into "
            "data/ or a subfolder such as data/amazon-polarity/, then rerun the Day 12 pipeline."
        )

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"The dataset at {dataset_path} does not contain a CSV header.")

        fieldnames = [name.strip() for name in reader.fieldnames]
        normalized = {name.lower(): name for name in fieldnames}
        label_name = (label_column or "").lower()
        title_name = (title_column or "").lower()
        content_name = (content_column or "").lower()

        if not label_name:
            label_name = next((key for key in ("label", "class", "sentiment") if key in normalized), None)
        if not title_name:
            title_name = next((key for key in ("title", "headline", "summary") if key in normalized), None)
        if not content_name:
            content_name = next((key for key in ("content", "review", "text", "review_text", "reviewbody") if key in normalized), None)

        if label_name is None or content_name is None:
            available = ", ".join(fieldnames)
            raise ValueError(
                f"Could not identify the required label and text columns in {dataset_path}. "
                f"Available columns: {available}"
            )

        actual_label = normalized.get(label_name, label_name)
        actual_title = normalized.get(title_name, title_name) if title_name else None
        actual_content = normalized.get(content_name, content_name)

        records: list[dict] = []
        counts = Counter()
        positive_examples: list[str] = []
        negative_examples: list[str] = []
        for row in reader:
            if max_reviews is not None and len(records) >= max_reviews:
                break

            label = _normalise_label(row.get(actual_label))
            if label is None:
                continue

            title = _coalesce(row, *(name for name in [actual_title] if name))
            content = _coalesce(row, actual_content)
            combined = " ".join(part for part in (title, content) if part)
            if not combined:
                continue

            record = {
                "label": label,
                "title": title,
                "content": content,
                "text": combined,
            }
            records.append(record)
            counts[label] += 1
            if label == 1 and len(positive_examples) < 2:
                positive_examples.append(combined)
            if label == 0 and len(negative_examples) < 2:
                negative_examples.append(combined)

    if not records:
        raise ValueError(f"No usable review rows were found in {dataset_path} after cleaning and filtering.")

    summary = {
        "dataset_path": str(dataset_path),
        "dataset_name": dataset_path.stem,
        "records_loaded": len(records),
        "class_distribution": {"negative": counts.get(0, 0), "positive": counts.get(1, 0)},
        "label_column": actual_label,
        "title_column": actual_title,
        "content_column": actual_content,
        "positive_examples": positive_examples,
        "negative_examples": negative_examples,
    }
    return records, summary, dataset_path


def main() -> None:
    try:
        rows, summary, _ = load_reviews(max_reviews=10)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(summary, indent=2))
    print(rows[0]["text"] if rows else "")


if __name__ == "__main__":
    main()
