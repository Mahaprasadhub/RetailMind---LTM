"""Summarize generated image quality and dataset statistics for Day 11."""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATED_DIRECTORY = PROJECT_ROOT / "data" / "synthetic"


def evaluate_generated_images(directory: str | Path = DEFAULT_GENERATED_DIRECTORY) -> dict:
    """Count generated files and compute a simple quality summary without assuming visual realism."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Generated image directory not found: {root}")

    records = []
    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        for image_path in sorted(category_dir.glob("*.png")):
            image = tf.io.decode_image(tf.io.read_file(str(image_path)), channels=3, expand_animations=False)
            image = tf.cast(image, tf.float32)
            records.append({
                "category": category_dir.name,
                "image_path": str(image_path),
                "shape": list(image.shape),
                "mean_value": float(tf.reduce_mean(image).numpy()),
                "std_value": float(tf.math.reduce_std(image).numpy()),
            })

    summary = {
        "category_count": len({record["category"] for record in records}),
        "image_count": len(records),
        "records": records,
    }
    return summary


def main() -> None:
    print(json.dumps(evaluate_generated_images(), indent=2))


if __name__ == "__main__":
    main()
