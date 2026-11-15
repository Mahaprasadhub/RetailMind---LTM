"""Create a synthetic-augmentation manifest for Day 11 training."""

from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYNTHETIC_DIRECTORY = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "day11" / "augmentation_manifest.csv"


def create_augmentation_manifest(
    synthetic_directory: str | Path = DEFAULT_SYNTHETIC_DIRECTORY,
    output_path: str | Path = OUTPUT_PATH,
) -> list[dict[str, str]]:
    """Create a CSV manifest listing every approved synthetic sample and its required label."""
    root = Path(synthetic_directory)
    if not root.exists():
        raise FileNotFoundError(f"Synthetic image directory not found: {root}")

    rows: list[dict[str, str]] = []
    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        label = category_dir.name
        for image_path in sorted(category_dir.glob("*.png")):
            rows.append({
                "label": label,
                "image_path": str(image_path),
                "source": "synthetic",
            })

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["label", "image_path", "source"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    rows = create_augmentation_manifest()
    print(f"Synthetic rows: {len(rows)}")


if __name__ == "__main__":
    main()
