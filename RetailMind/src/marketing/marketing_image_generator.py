"""Reusable marketing image generator wrapper for Day 15 and future Day 16 work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .diffusion_pipeline import load_diffusion_pipeline
from .generate_images import generate_marketing_image


class MarketingImageGenerator:
    """High-level generator that loads the Stable Diffusion pipeline once and reuses it."""

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        device: str | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.output_dir = Path(output_dir) if output_dir is not None else Path("outputs") / "day15"
        self.variation_output_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "outputs" / "day16"
        self.pipeline = None
        self.device_used = self.device or "cpu"
        self.variation_pipeline = None
        self.variation_device = None

    def generate_variations(self, source_image, prompt, **kwargs):
        """Extend Day 15 with img2img and reuse loaded components when available."""
        from .diffusion_pipeline import load_variation_pipeline
        from .variations import generate_variations

        if self.variation_pipeline is None:
            self.variation_pipeline, self.variation_device = load_variation_pipeline(
                self.model_id, self.device, text_pipeline=self.pipeline,
            )
        kwargs.setdefault("output_dir", self.variation_output_dir)
        return generate_variations(source_image, prompt, pipeline=self.variation_pipeline,
                                   device=self.variation_device, model_id=self.model_id, **kwargs)

    def create_campaign(self, run_dir, variation_ids=None, **kwargs):
        from .campaign_assets import curate_campaign
        return curate_campaign(run_dir, variation_ids, **kwargs)

    def load_pipeline(self) -> Any:
        if self.pipeline is None:
            self.pipeline, self.device_used = load_diffusion_pipeline(model_id=self.model_id, device=self.device)
        return self.pipeline

    def generate(self, product, **kwargs) -> dict[str, Any]:
        pipeline = self.load_pipeline()
        payload = {
            "product_or_id": product,
            "output_dir": self.output_dir,
            "pipeline": pipeline,
            "device": self.device_used,
        }
        payload.update(kwargs)
        return generate_marketing_image(**payload)
