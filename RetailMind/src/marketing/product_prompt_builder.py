"""Build product marketing prompts from RetailMind metadata and prompt templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCT_CATALOG_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "product_information.json"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data" / "marketing" / "product_catalog.json"


def _default_catalog() -> dict[str, Any]:
    return {
        "products": [
            {
                "product_id": "SKU-1001",
                "name": "RetailMind Smart Speaker",
                "category": "Electronics",
                "description": "Compact speaker with voice assistant support and stereo pairing.",
                "brand_style": "premium",
                "background": "soft neutral studio backdrop",
                "lighting": "studio lighting",
                "composition": "centered product hero shot",
            },
            {
                "product_id": "SKU-1002",
                "name": "RetailMind Fitness Tracker",
                "category": "Wearables",
                "description": "Tracker with heart-rate monitoring, sleep insights, and activity goals.",
                "brand_style": "minimalist",
                "background": "clean retail display",
                "lighting": "soft daylight",
                "composition": "front-facing product portrait",
            },
        ]
    }


def load_product_catalog(path: str | Path | None = None) -> dict[str, Any]:
    """Load product metadata from the repository's existing knowledge-base or a safe sample catalog."""
    target = Path(path) if path is not None else PRODUCT_CATALOG_PATH
    if target.exists():
        with target.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict) and "products" in data:
            return data

    fallback = DEFAULT_CATALOG_PATH
    if not fallback.exists():
        fallback.parent.mkdir(parents=True, exist_ok=True)
        fallback.write_text(json.dumps(_default_catalog(), indent=2), encoding="utf-8")
    with fallback.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "products" in data:
        return data
    return {"products": []}


def find_product(product_id: str | None = None, product_name: str | None = None, catalog: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Find a product by ID or name. Raises when the product cannot be found."""
    catalog = catalog or load_product_catalog()
    products = catalog.get("products", [])
    if product_id:
        for product in products:
            if str(product.get("product_id", "")).lower() == str(product_id).lower():
                return product
    if product_name:
        for product in products:
            if str(product.get("name", "")).lower() == str(product_name).lower():
                return product
    return None


def _get_value(product: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = product.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def build_product_prompt(
    product: dict[str, Any] | None = None,
    product_id: str | None = None,
    product_name: str | None = None,
    template_name: str = "premium_studio",
    style: str | None = None,
    background: str | None = None,
    lighting: str | None = None,
    composition: str | None = None,
    brand_style: str | None = None,
) -> str:
    """Build the positive prompt text from product metadata and user-selected marketing options."""
    if product is None:
        product = find_product(product_id=product_id, product_name=product_name)
    if product is None:
        raise ValueError(f"Could not find the requested product metadata for product_id={product_id!r} or product_name={product_name!r}.")

    product_name_value = _get_value(product, "name") or product_name or "product"
    category = _get_value(product, "category") or "consumer product"
    description = _get_value(product, "description") or "premium consumer product"
    style_value = style or brand_style or _get_value(product, "brand_style") or "premium"
    background_value = background or _get_value(product, "background") or "soft neutral studio backdrop"
    lighting_value = lighting or _get_value(product, "lighting") or "studio lighting"
    composition_value = composition or _get_value(product, "composition") or "centered hero composition"

    prompt = (
        f"Professional premium product advertisement featuring {product_name_value}, "
        f"a {category}, {style_value} visual style, {background_value}, {lighting_value}, "
        f"{composition_value}, realistic product photography, clean presentation, high detail, "
        f"sharp focus, premium commercial finish. Product description: {description}."
    )
    return prompt.strip()


def build_negative_prompt(base_negative_prompt: str | None = None, extra_terms: list[str] | None = None) -> str:
    """Create a clean negative prompt for diffusion generation."""
    defaults = [
        "blurry",
        "low resolution",
        "distorted object",
        "duplicate products",
        "text overlay",
        "watermark",
        "poor composition",
        "unnatural proportions",
        "bad lighting",
        "noisy image",
    ]
    combined = list(defaults)
    if base_negative_prompt:
        combined.extend(part.strip() for part in base_negative_prompt.split(",") if part.strip())
    if extra_terms:
        combined.extend(extra_terms)
    return ", ".join(dict.fromkeys(combined))
