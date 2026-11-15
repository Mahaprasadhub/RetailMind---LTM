"""Generate synthetic images from a trained Day 11 generator model."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from src.vision.generator import build_generator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GENERATOR_PATH = PROJECT_ROOT / "models" / "day11" / "generator.keras"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "synthetic"


def generate_synthetic_images(
    generator_path: str | Path = DEFAULT_GENERATOR_PATH,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    category_names: list[str] | None = None,
    count_per_category: int = 12,
    latent_dim: int = 100,
) -> list[Path]:
    """Create a synthetic dataset with one directory per selected category."""
    generator_path = Path(generator_path)
    if not generator_path.is_file():
        raise FileNotFoundError(f"Generator model not found: {generator_path}. Train the GAN first.")

    generator = tf.keras.models.load_model(generator_path)
    categories = category_names or ["category_1"]
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for category in categories:
        category_dir = output_dir / str(category)
        category_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count_per_category):
            noise = tf.random.normal((1, latent_dim))
            image = generator(noise, training=False)[0].numpy()
            image = ((image + 1.0) * 127.5).astype("uint8")
            saved_path = category_dir / f"{category}_{index:03d}.png"
            tf.keras.utils.save_img(str(saved_path), image)
            saved_paths.append(saved_path)
    return saved_paths


def main() -> None:
    for path in generate_synthetic_images(category_names=["demo_category"], count_per_category=2):
        print(path)


if __name__ == "__main__":
    main()
