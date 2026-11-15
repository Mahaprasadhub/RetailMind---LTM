"""Preprocess fashion images for Day 11 GAN training and augmentation."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from src.vision.product_image_loader import DEFAULT_DATASET_DIRECTORY, inspect_product_dataset

IMAGE_SHAPE = (64, 64, 3)


def prepare_gan_dataset(
    dataset_directory: str | Path = DEFAULT_DATASET_DIRECTORY,
    category_names: list[str] | None = None,
    metadata_path: str | Path | None = None,
    label_column: str | None = None,
    max_per_category: int | None = None,
):
    """Load a subset of categories and return normalized image tensors for GAN training."""
    dataset_dir = Path(dataset_directory)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Fashion product dataset not found at {dataset_dir}. "
            "Download Fashion Product Images (Small) into data/fashion-product-images-small/."
        )

    records, _ = inspect_product_dataset(
        dataset_directory=dataset_dir,
        metadata_path=metadata_path,
        label_column=label_column,
    )
    valid_categories = sorted({record["label"] for record in records})
    selected_categories = category_names if category_names is not None else valid_categories
    selected_categories = [label for label in selected_categories if label in valid_categories]
    if not selected_categories:
        selected_categories = valid_categories[: min(3, len(valid_categories))]
    if not selected_categories:
        raise ValueError("No candidate categories are available in the dataset.")

    batches = []
    for category in selected_categories:
        category_records = [record for record in records if record["label"] == category]
        if max_per_category is not None:
            category_records = category_records[:max_per_category]
        if not category_records:
            continue
        images = []
        for record in category_records:
            image = tf.io.decode_image(tf.io.read_file(record["path"]), channels=3, expand_animations=False)
            image = tf.image.resize(image, IMAGE_SHAPE[:2])
            image = tf.cast(image, tf.float32) / 127.5 - 1.0
            images.append(image)
        if images:
            batches.append(tf.stack(images))
    if not batches:
        raise ValueError("No usable image tensors were available after filtering the selected categories.")

    images = tf.concat(batches, axis=0)
    shuffled = tf.random.shuffle(images)
    split_index = max(1, int(0.8 * len(shuffled)))
    train_images = shuffled[:split_index]
    validation_images = shuffled[split_index:]
    return {
        "train": train_images,
        "validation": validation_images,
        "selected_categories": selected_categories,
        "image_shape": IMAGE_SHAPE,
    }


def main() -> None:
    dataset = prepare_gan_dataset(max_per_category=4)
    print(f"Train images: {dataset['train'].shape}")
    print(f"Validation images: {dataset['validation'].shape}")


if __name__ == "__main__":
    main()
