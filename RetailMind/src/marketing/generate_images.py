"""Generate and save marketing images from machine-readable metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from .diffusion_pipeline import load_diffusion_pipeline
    from .product_prompt_builder import build_negative_prompt, build_product_prompt, find_product, load_product_catalog
    from .prompt_templates import get_prompt_template
    from .save_assets import ensure_output_directories, save_generation_metadata, update_asset_index
except ImportError:  # pragma: no cover - support direct script execution from the repository root
    import sys

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.marketing.diffusion_pipeline import load_diffusion_pipeline
    from src.marketing.product_prompt_builder import build_negative_prompt, build_product_prompt, find_product, load_product_catalog
    from src.marketing.prompt_templates import get_prompt_template
    from src.marketing.save_assets import ensure_output_directories, save_generation_metadata, update_asset_index


def _validate_generation_parameters(
    width: int,
    height: int,
    num_images: int,
    inference_steps: int,
    guidance_scale: float,
    seed: int,
) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers.")
    if num_images <= 0:
        raise ValueError("num_images must be greater than zero.")
    if inference_steps <= 0:
        raise ValueError("inference_steps must be positive.")
    if guidance_scale <= 0:
        raise ValueError("guidance_scale must be positive.")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer value.")


def generate_marketing_image(
    product_or_id: str | dict[str, Any] | None = None,
    template_name: str = "premium_studio",
    style: str | None = None,
    background: str | None = None,
    lighting: str | None = None,
    composition: str | None = None,
    prompt: str | None = None,
    negative_prompt: str | None = None,
    output_dir: str | Path | None = None,
    seed: int = 42,
    width: int = 512,
    height: int = 512,
    num_images: int = 1,
    inference_steps: int = 30,
    guidance_scale: float = 7.5,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    pipeline: Any | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Generate one or more marketing images from a product and a prompt template."""
    _validate_generation_parameters(width, height, num_images, inference_steps, guidance_scale, seed)

    if isinstance(product_or_id, str):
        product = find_product(product_or_id)
        if product is None:
            raise ValueError(f"Product {product_or_id!r} was not found in the product catalog.")
    elif isinstance(product_or_id, dict):
        product = product_or_id
    else:
        product = find_product(product_id=None, product_name=None)
        if product is None:
            product = load_product_catalog()["products"][0] if load_product_catalog().get("products") else {}

    if not product:
        raise ValueError("A valid product metadata dictionary or product identifier is required to generate marketing imagery.")

    prompt_template = get_prompt_template(template_name)
    positive_prompt = prompt or build_product_prompt(
        product,
        template_name=template_name,
        style=style,
        background=background,
        lighting=lighting,
        composition=composition,
    )
    negative_prompt = negative_prompt or build_negative_prompt(prompt_template.get("default_negative_prompt", ""))

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required to run the Day 15 diffusion pipeline.") from exc

    if pipeline is None:
        pipeline, actual_device = load_diffusion_pipeline(model_id=model_id, device=device)
    else:
        actual_device = device or ("cuda" if str(getattr(pipeline, "device", "cpu")).startswith("cuda") else "cpu")

    generator = torch.Generator(device="cuda" if actual_device == "cuda" else "cpu")
    generator.manual_seed(seed)

    base_dir, images_dir, metadata_dir = ensure_output_directories(output_dir)
    generated_paths: list[str] = []
    metadata_records: list[dict[str, Any]] = []

    for index in range(num_images):
        output_image = images_dir / f"{product.get('product_id', 'product')}_{template_name}_{seed}_{index}.png"
        result = pipeline(
            prompt=positive_prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=1,
            generator=generator,
            height=height,
            width=width,
        )
        image = result.images[0]
        image.save(output_image)
        metadata = save_generation_metadata(
            image_path=output_image,
            product_name=product.get("name"),
            product_id=product.get("product_id"),
            prompt_template=template_name,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            width=width,
            height=height,
            inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            model_id=model_id,
            device=actual_device,
            output_dir=base_dir,
        )
        metadata_records.append(metadata)
        generated_paths.append(str(output_image))
        update_asset_index(metadata, asset_index_path=base_dir / "asset_index.json")

    return {
        "product_id": product.get("product_id"),
        "product_name": product.get("name"),
        "prompt_template": template_name,
        "positive_prompt": positive_prompt,
        "negative_prompt": negative_prompt,
        "image_paths": generated_paths,
        "metadata_records": metadata_records,
        "device_used": actual_device,
        "model_id": model_id,
    }


def generate_product_campaign(
    product_id: str,
    output_dir: str | Path | None = None,
    template_names: list[str] | None = None,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a small campaign for a given product across a few prompt templates."""
    product = find_product(product_id=product_id)
    if product is None:
        raise ValueError(f"Product {product_id!r} was not found in the local catalog.")
    selected_templates = template_names or ["premium_studio", "minimalist_ecommerce", "lifestyle_promotion"]
    results = []
    for template_name in selected_templates:
        result = generate_marketing_image(
            product,
            template_name=template_name,
            output_dir=output_dir,
            seed=seed,
            model_id=model_id,
        )
        results.append(result)
    return {"product_id": product_id, "campaign": results}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate a Day 15 marketing image from a RetailMind product.")
    parser.add_argument("--product-id", default="SKU-1001", help="Product identifier to use for generation.")
    parser.add_argument("--template", default="premium_studio", help="Prompt template to use.")
    parser.add_argument("--seed", type=int, default=42, help="A fixed random seed for reproducible generation.")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--output-dir", default="outputs/day15", help="Folder to save the generated image and metadata.")
    args = parser.parse_args()

    try:
        result = generate_marketing_image(
            product_or_id=args.product_id,
            template_name=args.template,
            output_dir=args.output_dir,
            seed=args.seed,
            width=args.width,
            height=args.height,
            inference_steps=args.steps,
            guidance_scale=args.guidance,
        )
        print(json.dumps({"image_paths": result["image_paths"], "device_used": result["device_used"]}, indent=2))
    except Exception as exc:
        print(f"Day 15 generation failed: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
