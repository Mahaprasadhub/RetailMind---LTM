"""Train a small DCGAN for under-represented categories in Day 11."""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

from src.vision.analyze_categories import analyze_categories
from src.vision.discriminator import build_discriminator
from src.vision.generator import build_generator
from src.vision.preprocess_images import IMAGE_SHAPE, prepare_gan_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "day11"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day11"


def train_category_gan(
    dataset_directory: str | Path,
    category_names: list[str] | None = None,
    epochs: int = 2,
    batch_size: int = 8,
    latent_dim: int = 100,
    min_category_count: int = 50,
    output_directory: str | Path | None = None,
    model_directory: str | Path | None = None,
) -> dict:
    """Train a category-specific DCGAN and save the model plus loss history."""
    dataset_dir = Path(dataset_directory)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Fashion product images not found at {dataset_dir}. "
            "Place the dataset in data/fashion-product-images-small/ before training the GAN."
        )

    if category_names is None:
        category_summary = analyze_categories(dataset_directory=dataset_dir, min_category_count=min_category_count)
        selected = [category for category, count in category_summary["category_counts"].items() if count < min_category_count]
        if not selected:
            selected = list(category_summary["category_counts"].keys())[: min(3, len(category_summary["category_counts"]))]
    else:
        selected = list(category_names)

    dataset = prepare_gan_dataset(
        dataset_directory=dataset_dir,
        category_names=selected,
        max_per_category=max(2, min(32, batch_size * 4)),
    )
    train_images = dataset["train"]
    if len(train_images) < batch_size:
        raise ValueError("Not enough images are available for a valid GAN batch; reduce batch_size or use more data.")

    generator = build_generator(latent_dim=latent_dim, image_shape=IMAGE_SHAPE)
    discriminator = build_discriminator(image_shape=IMAGE_SHAPE)
    discriminator.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5), loss="binary_crossentropy")
    discriminator.trainable = False

    z = tf.keras.layers.Input(shape=(latent_dim,))
    generated = generator(z)
    validity = discriminator(generated)
    gan = tf.keras.Model(z, validity, name="day11_gan")
    gan.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5), loss="binary_crossentropy")

    out_dir = Path(output_directory) if output_directory is not None else OUTPUT_DIRECTORY
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_directory) if model_directory is not None else MODEL_DIRECTORY
    model_dir.mkdir(parents=True, exist_ok=True)

    generator_losses: list[float] = []
    discriminator_losses: list[float] = []
    total_batches = max(1, len(train_images) // batch_size)
    for epoch in range(epochs):
        for index in range(total_batches):
            start = index * batch_size
            end = min(start + batch_size, len(train_images))
            real_batch = train_images[start:end]
            valid = tf.ones((len(real_batch), 1))
            fake = tf.zeros((len(real_batch), 1))
            noise = tf.random.normal((len(real_batch), latent_dim))
            fake_images = generator(noise, training=False)
            discriminator_loss_real = discriminator.train_on_batch(real_batch, valid)
            discriminator_loss_fake = discriminator.train_on_batch(fake_images, fake)
            discriminator_loss = 0.5 * (float(discriminator_loss_real) + float(discriminator_loss_fake))
            discriminator_losses.append(discriminator_loss)
            noise = tf.random.normal((len(real_batch), latent_dim))
            generator_loss = gan.train_on_batch(noise, valid)
            generator_losses.append(float(generator_loss))

    generator.save(model_dir / "generator.keras")
    discriminator.save(model_dir / "discriminator.keras")
    metadata = {
        "model_version": "day11_dcgan_v1",
        "epochs": epochs,
        "batch_size": batch_size,
        "latent_dim": latent_dim,
        "image_shape": list(IMAGE_SHAPE),
        "selected_categories": selected,
        "generator_loss": generator_losses,
        "discriminator_loss": discriminator_losses,
        "dataset_directory": str(dataset_dir),
    }
    (model_dir / "gan_training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    try:
        result = train_category_gan(
            dataset_directory="data/fashion-product-images-small",
            epochs=1,
            batch_size=4,
            min_category_count=50,
        )
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({"selected_categories": result["selected_categories"], "epochs": result["epochs"]}, indent=2))


if __name__ == "__main__":
    main()
