"""Generator network for Day 11 style-based GAN augmentation."""

from __future__ import annotations

import tensorflow as tf


def build_generator(latent_dim: int = 100, image_shape: tuple[int, int, int] = (64, 64, 3)) -> tf.keras.Model:
    """Build a DCGAN-style generator that outputs 64x64 RGB images."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(latent_dim,)),
            tf.keras.layers.Dense(4 * 4 * 256, use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Reshape((4, 4, 256)),
            tf.keras.layers.Conv2DTranspose(128, (5, 5), strides=(2, 2), padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Conv2DTranspose(32, (5, 5), strides=(2, 2), padding="same", use_bias=False),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(alpha=0.2),
            tf.keras.layers.Conv2DTranspose(image_shape[2], (5, 5), strides=(2, 2), padding="same", activation="tanh"),
        ],
        name="day11_generator",
    )
    return model
