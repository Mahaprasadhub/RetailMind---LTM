"""Day 16 img2img batches with bounded sweeps and reproducible per-image seeds."""
from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps, UnidentifiedImageError

from .diffusion_pipeline import load_variation_pipeline
from .save_assets import ensure_output_directories, update_asset_index

DEFAULT_VARIATION_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "day16"


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}.")


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and between {low} and {high}.")


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_image(path, size):
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            return ImageOps.pad(image, size, color="white", method=Image.Resampling.LANCZOS)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read catalog image: {path}") from exc


def generate_variations(source_image, prompt, *, negative_prompt="", strengths=(0.35,),
                        guidance_scales=(7.5,), num_images=1, inference_steps=30,
                        seed=42, width=512, height=512, model_id=DEFAULT_VARIATION_MODEL,
                        output_dir=None, pipeline=None, device=None, product_id=None):
    """Generate serially; reuse the same seed across sweep cells for fair comparison."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty marketing prompt is required.")
    if not isinstance(negative_prompt, str):
        raise ValueError("negative_prompt must be text.")
    integer(inference_steps, "inference_steps", 1, 100)
    integer(num_images, "num_images", 1, 8)
    integer(seed, "seed", 0, 2**32 - 8)
    for value, name in ((width, "width"), (height, "height")):
        integer(value, name, 64, 1024)
        if value % 8:
            raise ValueError(f"{name} must be divisible by 8.")
    strengths, guidance_scales = list(strengths), list(guidance_scales)
    if not strengths or not guidance_scales or len(strengths) * len(guidance_scales) * num_images > 16:
        raise ValueError("Sweep must contain between 1 and 16 total images.")
    for strength in strengths:
        number(strength, "strength", 0.01, 1.0)
        if int(inference_steps * strength) < 1:
            raise ValueError("strength * inference_steps must be at least 1.")
    for guidance in guidance_scales:
        number(guidance, "guidance_scale", 0, 30)
    source = Path(source_image).resolve()
    init_image = load_image(source, (width, height))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if pipeline is None:
        pipeline, device = load_variation_pipeline(model_id, device)
    device = str(device or getattr(pipeline, "device", "cpu"))
    import torch

    run_id = uuid4().hex
    root = Path(output_dir or DEFAULT_OUTPUT).resolve() / "runs" / run_id
    _, images_dir, metadata_dir = ensure_output_directories(root)
    init_image.save(root / "source.png")
    manifest = {
        "schema_version": 1, "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {"original_path": str(source), "sha256": source_hash, "prepared_image": "source.png",
                   "preprocessing": "EXIF transpose, RGB, aspect-preserving white letterbox"},
        "product_id": product_id, "model_id": model_id, "device": device,
        "pipeline_class": type(pipeline).__name__,
        "scheduler": dict(pipeline.scheduler.config) if hasattr(pipeline, "scheduler") else {},
        "torch_version": str(torch.__version__),
        "diffusers_version": version("diffusers"),
        "review_notice": "Review product identity, logos, colors and factual details before campaign use.",
        "status": "generating", "variations": [],
    }
    write_json(root / "manifest.json", manifest)
    try:
        for strength in strengths:
            for guidance in guidance_scales:
                for index in range(num_images):
                    variation_id = f"v{len(manifest['variations']) + 1:03d}"
                    image_seed = seed + index
                    generator = torch.Generator(device=device).manual_seed(image_seed)
                    with torch.inference_mode():
                        result = pipeline(prompt=prompt, negative_prompt=negative_prompt,
                                          image=init_image.copy(), strength=strength,
                                          guidance_scale=guidance, num_inference_steps=inference_steps,
                                          num_images_per_prompt=1, generator=generator,
                                          width=width, height=height)
                    flags = getattr(result, "nsfw_content_detected", None)
                    if flags is not None and any(flags):
                        raise RuntimeError("A variation was flagged by the model safety checker; revise the prompt.")
                    result.images[0].save(images_dir / f"{variation_id}.png")
                    record = {"id": variation_id, "image": f"generated_images/{variation_id}.png",
                              "prompt": prompt, "negative_prompt": negative_prompt,
                              "strength": strength, "guidance_scale": guidance,
                              "inference_steps": inference_steps, "seed": image_seed,
                              "width": width, "height": height, "model_id": model_id,
                              "source_sha256": source_hash}
                    write_json(metadata_dir / f"{variation_id}_metadata.json", record)
                    manifest["variations"].append(record)
                    write_json(root / "manifest.json", manifest)
                    update_asset_index(record, root / "asset_index.json")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        write_json(root / "manifest.json", manifest)
        raise RuntimeError(f"Variation generation failed. Partial run: {root}. Check model compatibility and memory.") from exc
    write_json(root / "manifest.json", manifest)
    from .campaign_assets import write_review
    write_review(root)
    return {"run_dir": str(root), "manifest": manifest}
