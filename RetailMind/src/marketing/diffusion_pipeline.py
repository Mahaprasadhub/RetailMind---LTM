"""Diffusers-based Stable Diffusion pipeline loader for Day 15 marketing imagery."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - runtime fallback for missing torch
    torch = None

try:
    from diffusers import AutoPipelineForText2Image
except ModuleNotFoundError:  # pragma: no cover - import guard for optional dependency
    AutoPipelineForText2Image = None

DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_device() -> str:
    if torch is None:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _configure_hf_auth() -> None:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        return
    try:
        from huggingface_hub import login
        login(token=token)
    except Exception:  # pragma: no cover - authentication is optional and environment-dependent
        pass


def load_diffusion_pipeline(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | None = None,
    torch_dtype: Any | None = None,
    use_memory_optimizations: bool = True,
) -> tuple[Any, str]:
    """Load the required Diffusers pipeline once and return the pipeline and actual runtime device."""
    if AutoPipelineForText2Image is None:
        raise ModuleNotFoundError(
            "The diffusers package is required for Day 15. Install it with 'pip install diffusers' and keep the project dependency list current."
        )

    _configure_hf_auth()
    actual_device = device or resolve_device()
    if actual_device == "cuda" and (torch is None or not torch.cuda.is_available()):
        actual_device = "cpu"

    if torch is None:
        raise ModuleNotFoundError("PyTorch is required to run the Day 15 Stable Diffusion pipeline.")

    dtype = torch_dtype
    if dtype is None:
        dtype = torch.float16 if actual_device == "cuda" else torch.float32

    try:
        pipeline = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
    except Exception as exc:  # pragma: no cover - runtime access to model may fail for external reasons.
        raise RuntimeError(
            f"Could not load the pretrained model '{model_id}'. Check the model access, internet availability, and Hugging Face authentication."
        ) from exc

    pipeline = pipeline.to(actual_device)
    if actual_device == "cuda" and use_memory_optimizations:
        try:
            pipeline.enable_attention_slicing()
        except Exception:
            pass
    return pipeline, actual_device
