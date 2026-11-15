"""Compare a baseline product classifier with a synthetic-augmented version."""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

from src.vision.evaluate_product_cnn import evaluate_model
from src.vision.product_image_loader import DEFAULT_DATASET_DIRECTORY, inspect_product_dataset, make_image_dataset, stratified_group_split

VISION_MODEL_DIRECTORY = Path(__file__).resolve().parents[2] / "models" / "vision"
BASELINE_MODEL_PATH = VISION_MODEL_DIRECTORY / "product_cnn_v1.keras"
BASELINE_MAPPING_PATH = VISION_MODEL_DIRECTORY / "product_class_mapping.json"


def compare_classifier_before_after(
    dataset_directory: str | Path = DEFAULT_DATASET_DIRECTORY,
    metadata_csv: str | Path | None = None,
    label_column: str | None = None,
    image_column: str | None = None,
    product_id_column: str | None = None,
    augmented_model_path: str | Path | None = None,
    augmented_mapping_path: str | Path | None = None,
) -> dict:
    """Evaluate a baseline and optionally an augmented product CNN on the same test split."""
    if not BASELINE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Baseline product classifier not found: {BASELINE_MODEL_PATH}")
    if not BASELINE_MAPPING_PATH.is_file():
        raise FileNotFoundError(f"Baseline class mapping not found: {BASELINE_MAPPING_PATH}")

    records, _ = inspect_product_dataset(
        dataset_directory=dataset_directory,
        metadata_path=metadata_csv,
        label_column=label_column,
        image_column=image_column,
        product_id_column=product_id_column,
    )
    splits, _ = stratified_group_split(records)
    class_mapping = json.loads(BASELINE_MAPPING_PATH.read_text(encoding="utf-8"))
    label_mapping = {label: int(index) for index, label in class_mapping.items()}
    baseline_dataset = make_image_dataset(splits["test"], label_mapping, batch_size=32)
    baseline_model = tf.keras.models.load_model(BASELINE_MODEL_PATH)
    baseline_metrics = evaluate_model(baseline_model, baseline_dataset, class_mapping)

    comparison = {
        "baseline": baseline_metrics,
        "augmented": None,
    }
    if augmented_model_path is not None and augmented_mapping_path is not None:
        aug_model = tf.keras.models.load_model(augmented_model_path)
        aug_mapping = json.loads(Path(augmented_mapping_path).read_text(encoding="utf-8"))
        augmented_metrics = evaluate_model(aug_model, baseline_dataset, aug_mapping)
        comparison["augmented"] = augmented_metrics
    return comparison


def main() -> None:
    comparison = compare_classifier_before_after()
    print(json.dumps({"baseline_accuracy": comparison["baseline"]["test_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
