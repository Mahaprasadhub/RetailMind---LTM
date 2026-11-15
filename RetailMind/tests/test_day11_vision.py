"""Focused tests for the Day 11 GAN augmentation workflow."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path

import tensorflow as tf

from src.vision.analyze_categories import analyze_categories
from src.vision.augment_dataset import create_augmentation_manifest
from src.vision.evaluate_generated_images import evaluate_generated_images
from src.vision.generate_images import generate_synthetic_images
from src.vision.preprocess_images import prepare_gan_dataset
from src.vision.train_gan import train_category_gan


class Day11VisionTests(unittest.TestCase):
    @staticmethod
    def _write_fake_dataset(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        images_dir = path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {"id": 101, "articleType": "Dress"},
            {"id": 102, "articleType": "Dress"},
            {"id": 103, "articleType": "Dress"},
            {"id": 104, "articleType": "Dress"},
            {"id": 105, "articleType": "Dress"},
            {"id": 201, "articleType": "Coat"},
            {"id": 202, "articleType": "Coat"},
            {"id": 203, "articleType": "Coat"},
            {"id": 204, "articleType": "Coat"},
            {"id": 205, "articleType": "Coat"},
            {"id": 301, "articleType": "Shoes"},
            {"id": 302, "articleType": "Shoes"},
            {"id": 303, "articleType": "Shoes"},
            {"id": 304, "articleType": "Shoes"},
            {"id": 305, "articleType": "Shoes"},
        ]
        with (path / "styles.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["id", "articleType"])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
                image = tf.random.uniform((32, 32, 3), minval=0, maxval=1, dtype=tf.float32)
                tf.keras.utils.save_img(str(images_dir / f"{row['id']}.png"), image)

    def test_analyze_categories_and_prepare_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "fashion-product-images-small"
            self._write_fake_dataset(dataset_dir)
            summary = analyze_categories(dataset_directory=dataset_dir, min_category_count=5)
            self.assertIn("Dress", summary["category_counts"])
            self.assertIn("Coat", summary["category_counts"])
            dataset = prepare_gan_dataset(dataset_directory=dataset_dir, category_names=["Dress", "Coat"], max_per_category=4)
            self.assertEqual(dataset["train"].shape[0] > 0, True)
            self.assertEqual(dataset["validation"].shape[0] > 0, True)
            self.assertEqual(dataset["image_shape"], (64, 64, 3))

    def test_gan_training_and_synthetic_generation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "fashion-product-images-small"
            output_dir = Path(temp_dir) / "outputs"
            model_dir = Path(temp_dir) / "models"
            self._write_fake_dataset(dataset_dir)
            metadata = train_category_gan(
                dataset_directory=dataset_dir,
                category_names=["Dress"],
                epochs=1,
                batch_size=2,
                latent_dim=16,
                model_directory=model_dir,
                output_directory=output_dir,
            )
            self.assertIn("generator_loss", metadata)
            self.assertTrue((model_dir / "generator.keras").is_file())
            self.assertTrue((model_dir / "discriminator.keras").is_file())
            saved = generate_synthetic_images(
                generator_path=model_dir / "generator.keras",
                output_directory=Path(temp_dir) / "synthetic",
                category_names=["Dress"],
                count_per_category=2,
                latent_dim=16,
            )
            self.assertEqual(len(saved), 2)
            summary = evaluate_generated_images(Path(temp_dir) / "synthetic")
            self.assertEqual(summary["image_count"], 2)
            manifest = create_augmentation_manifest(Path(temp_dir) / "synthetic", Path(temp_dir) / "augmentation_manifest.csv")
            self.assertEqual(len(manifest), 2)


if __name__ == "__main__":
    unittest.main()
