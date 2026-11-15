# Day 15 — Diffusion-Based Marketing Imagery

## Objective

Day 15 adds the first creative-AI module to RetailMind: a Stable Diffusion marketing-image generator that turns product metadata into usable promotional prompts. The module is built to be modular and reusable, while keeping earlier forecasting, NLP, and support-assistant work intact.

## What was added

- `src/marketing/diffusion_pipeline.py`: loads the required Diffusers pipeline, resolves the runtime device, and handles model-access errors clearly.
- `src/marketing/product_prompt_builder.py`: builds a positive prompt from product metadata and user-selected creative settings.
- `src/marketing/prompt_templates.py`: loads and retrieves re-usable prompt templates.
- `src/marketing/generate_images.py`: validates parameters, generates the image, and saves outputs.
- `src/marketing/save_assets.py`: saves generated-image metadata and maintains the asset index.
- `src/marketing/marketing_image_generator.py`: creates a reusable wrapper for future image-to-image and video workflows.
- `data/marketing/prompt_library.json`: reusable prompt template library for different campaign styles.
- `outputs/day15/`: generated image folder, metadata folder, and asset index.
- `tests/test_day15_marketing.py`: verifies prompt creation, validation, and asset persistence without requiring repeated expensive generation.

## Core design

The module follows a simple, layered design:

1. Product metadata is loaded from the repository's existing catalog when available.
2. A prompt template is selected from the local JSON library.
3. The positive prompt and negative prompt are assembled from the product identity, category, background, lighting, and composition inputs.
4. The diffusers pipeline loads the Stable Diffusion model once and reuses it for generation.
5. Generated images are saved to `outputs/day15/generated_images/` and their metadata is stored in `outputs/day15/asset_metadata/`.

## Important limitations

- Diffusion model loading requires the Hugging Face `diffusers` package and a valid model download path.
- The exact requested model is `runwayml/stable-diffusion-v1-5` and may require internet access, licensing acceptance, or cache availability.
- GPU generation is not guaranteed. If the environment has no CUDA support, generation will fall back to CPU and the module will report that fact honestly.
- Real image generation is intentionally not claimed unless it was executed in this environment.

## Validation and execution

Validation for this increment focuses on the pure logic path: product lookup, template selection, metadata generation, prompt construction, and asset-file persistence. A full real diffusion run is only attempted when the model is actually available and the hardware is suitable.

Typical commands:

```powershell
python -m unittest tests.test_day15_marketing -v
python -m src.marketing.generate_images --product-id SKU-1001 --template premium_studio --seed 42
```

## Future extension

Day 15 creates the reusable image-generation foundation needed for Day 16, where image-to-image variations and short promotional videos can build on the same prompt, metadata, and asset conventions.
