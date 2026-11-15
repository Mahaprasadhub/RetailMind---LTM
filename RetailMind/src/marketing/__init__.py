"""RetailMind Day 15 marketing image generation module."""

from .diffusion_pipeline import load_diffusion_pipeline, resolve_device
from .generate_images import generate_marketing_image, generate_product_campaign
from .marketing_image_generator import MarketingImageGenerator
from .product_prompt_builder import (
    build_negative_prompt,
    build_product_prompt,
    find_product,
    load_product_catalog,
)
from .prompt_templates import get_prompt_template, load_prompt_library
from .save_assets import save_generation_metadata, update_asset_index

__all__ = [
    "MarketingImageGenerator",
    "build_negative_prompt",
    "build_product_prompt",
    "find_product",
    "generate_marketing_image",
    "generate_product_campaign",
    "get_prompt_template",
    "load_diffusion_pipeline",
    "load_product_catalog",
    "load_prompt_library",
    "resolve_device",
    "save_generation_metadata",
    "update_asset_index",
]
