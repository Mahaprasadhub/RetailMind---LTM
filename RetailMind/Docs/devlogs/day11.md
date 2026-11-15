# Day 11 Devlog: GAN-Augmented Fashion Category Expansion

**Date:** 2026-11-15

## Goal

Extend the existing RetailMind vision stack with a GAN-based augmentation workflow for under-represented fashion product categories. This day is intentionally incremental: it builds on the existing product-image loader, the Day 6/7 product CNN, and the same error-handling philosophy used in Day 9 and Day 10.

## Why this is needed

The Fashion Product Images Small dataset is valuable because it contains a realistic retail catalog with many product labels, but some categories are much smaller than others. A small category can be under-trained in a classifier because there are too few examples, which makes synthetic augmentation a reasonable experiment. The key is to keep the workflow honest: the project does not claim that synthetic augmentation helps unless the augmented model is actually trained and evaluated on the real dataset.

## Project constraints

The implementation follows the same project rules used earlier:

- Use TensorFlow/Keras only for the neural-network code.
- Keep the earlier Day 1–10 work intact.
- Reuse the product-image loader and class-split workflow rather than reinventing them.
- Do not fabricate gains or metrics if the actual dataset is absent.
- Keep the new modules easy to read and straightforward to reuse.

## Real dataset requirement

The pipeline expects the Kaggle Fashion Product Images Small dataset to live under:

`data/fashion-product-images-small/`

That directory must contain the metadata CSV and the `images/` folder. The code explicitly checks for the real dataset and raises a helpful message if it is missing. This prevents the project from running on fake or made-up category counts.

## Category analysis

The first major step is understanding the live metadata before training. The category analysis module inspects the dataset, identifies the label column, counts how many rows exist for each category, and marks categories under a configurable threshold as rare. This is the input to the GAN selection step.

The choice is deliberate: the project does not train a generator on every category equally. It targets the under-represented categories where the synthetic augmentation is most likely to be useful.

## Data preparation for GAN training

For the selected categories, the pipeline loads the relevant image files, resizes them to 64x64, and scales them to the generator training range of `[-1, 1]`. This keeps the images compatible with the DCGAN and ensures inputs remain in a stable range for both generator and discriminator training.

This stage is separate from the product-classifier training. The GAN training dataset is created specifically for synthetic augmentation and does not replace the existing product CNN pipeline.

## GAN architecture

The generator is a compact transposed-convolution model that starts from a latent vector and upscales it into a 64x64 RGB image. The discriminator is a CNN classifier that receives real and generated images and predicts whether each one looks real or synthetic.

The model is intentionally small and easy to reason about. It is designed to work as a demonstration of augmentation logic on product categories while remaining compatible with the rest of the RetailMind codebase.

## Synthetic generation and quality checks

After the generator is trained, the pipeline writes synthetic product images into a category-specific output directory. A dedicated evaluation helper then opens those files, confirms they decode correctly, and checks their basic image statistics. This is a simple but useful quality gate that catches broken output files without pretending to score realism with a complicated metric.

The augmentation manifest is then created as a CSV listing each synthetic sample with its pseudo-label and source. This is useful for future retraining or audit workflows.

## Comparison to the baseline classifier

The baseline catalog classifier is the existing product CNN trained on the real product dataset. If a retrained model using the synthetic augmentation pipeline is also available, the comparison helper evaluates both models on the same test split. It reports the before/after metrics without claiming improvement unless those actual measurements exist.

This keeps the logic rigorous and consistent with earlier project days: the pipeline may provide a method, but it does not invent evidence.

## What was implemented

The Day 11 code includes:

- category analysis for rare labels,
- GAN image preprocessing,
- generator and discriminator models,
- GAN training and metadata save logic,
- synthetic image generation,
- quality checks for generated images,
- augmentation manifest generation,
- baseline-vs-augmented classifier comparison,
- focused tests using a temporary synthetic product dataset.

## Verification status

The Day 11 workflow was validated with a temporary synthetic dataset in `tests/test_day11_vision.py`. The tests confirm the category analysis, dataset prep, GAN training/save flow, synthetic image generation, and augmentation manifest output.

The real Kaggle Fashion Product Images Small dataset is still not present in the repository, so no real category counts, real Rare-category selection, real augmentation gains, or real classifier comparison metrics are claimed here.

## Files added or updated

Key Day 11 files include:

- `src/vision/analyze_categories.py`
- `src/vision/preprocess_images.py`
- `src/vision/generator.py`
- `src/vision/discriminator.py`
- `src/vision/train_gan.py`
- `src/vision/generate_images.py`
- `src/vision/evaluate_generated_images.py`
- `src/vision/augment_dataset.py`
- `src/vision/evaluate_classifier.py`
- `tests/test_day11_vision.py`

The README and project-documentation files were updated to describe the workflow and the current limitations.
