"""Save generated marketing assets and keep a reproducible asset index."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "day15"
DEFAULT_IMAGES_DIR = DEFAULT_OUTPUT_DIR / "generated_images"
DEFAULT_METADATA_DIR = DEFAULT_OUTPUT_DIR / "asset_metadata"
DEFAULT_INDEX_PATH = DEFAULT_OUTPUT_DIR / "asset_index.json"


def ensure_output_directories(output_dir: str | Path | None = None) -> tuple[Path, Path, Path]:
    base_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    images_dir = base_dir / "generated_images"
    metadata_dir = base_dir / "asset_metadata"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    return base_dir, images_dir, metadata_dir


def save_generation_metadata(
    image_path: str | Path,
    product_name: str | None,
    product_id: str | None,
    prompt_template: str,
    positive_prompt: str,
    negative_prompt: str,
    seed: int,
    width: int,
    height: int,
    inference_steps: int,
    guidance_scale: float,
    model_id: str,
    device: str,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    image_path = Path(image_path)
    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    _, _, metadata_dir = ensure_output_directories(output_dir)
    metadata = {
        "image_filename": image_path.name,
        "product_name": product_name,
        "product_id": product_id,
        "prompt_template": prompt_template,
        "positive_prompt": positive_prompt,
        "negative_prompt": negative_prompt,
        "random_seed": seed,
        "image_width": width,
        "image_height": height,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "model_id": model_id,
        "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_used": device,
    }
    metadata_path = metadata_dir / f"{image_path.stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def update_asset_index(asset_metadata: dict[str, Any], asset_index_path: str | Path | None = None) -> dict[str, Any]:
    index_path = Path(asset_index_path) if asset_index_path is not None else DEFAULT_INDEX_PATH
    if index_path.parent.exists() is False:
        index_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with index_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        payload = {"generated_images": []}
    if not isinstance(payload, dict):
        payload = {"generated_images": []}
    payload.setdefault("generated_images", [])
    payload["generated_images"].append(asset_metadata)
    with index_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload
