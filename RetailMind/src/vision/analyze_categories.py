"""Identify under-represented categories for Day 11 GAN augmentation."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from src.vision.product_image_loader import DEFAULT_DATASET_DIRECTORY, inspect_product_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day11"


def analyze_categories(
    dataset_directory: str | Path = DEFAULT_DATASET_DIRECTORY,
    output_path: str | Path | None = None,
    min_category_count: int = 50,
    metadata_path: str | Path | None = None,
    label_column: str | None = None,
) -> dict:
    """Count product categories and return the under-represented subset."""
    dataset_dir = Path(dataset_directory)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Fashion product dataset not found at {dataset_dir}. "
            "Place the extracted Fashion Product Images (Small) folder under data/fashion-product-images-small/."
        )

    records, dataset_report = inspect_product_dataset(
        dataset_directory=dataset_dir,
        metadata_path=metadata_path,
        label_column=label_column,
    )
    counts = Counter(record["label"] for record in records)
    sorted_counts = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    rare = [
        {"category": label, "count": total}
        for label, total in sorted_counts
        if total < min_category_count
    ]
    output = Path(output_path) if output_path is not None else OUTPUT_DIRECTORY / "category_analysis.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["category", "count", "is_rare"])
        writer.writeheader()
        for label, total in sorted_counts:
            writer.writerow({
                "category": label,
                "count": total,
                "is_rare": total < min_category_count,
            })

    return {
        "dataset_report": dataset_report,
        "category_counts": dict(sorted_counts),
        "rare_categories": rare,
        "output_path": str(output),
    }


def main() -> None:
    summary = analyze_categories()
    print(summary["category_counts"])
    print(f"Rare categories: {[item['category'] for item in summary['rare_categories']]}")


if __name__ == "__main__":
    main()
