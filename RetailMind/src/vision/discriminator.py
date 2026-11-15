"""Discriminator network for Day 11 GAN augmentation."""

from __future__ import annotations

import tensorflow as tf


def build_discriminator(image_shape: tuple[int, int, int] = (64, 64, 3)) -> tf.keras.Model:
    """Build a DCGAN discriminator that decides if an image is real or synthetic."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=image_shape),
            tf.keras.layers.Conv2D(64, (5, 5), strides=(2, 2), padding="same"),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(128, (5, 5), strides=(2, 2), padding="same"),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Conv2D(256, (5, 5), strides=(2, 2), padding="same"),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="day11_discriminator",
    )
    return model
