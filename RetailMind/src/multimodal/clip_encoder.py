"""Lazy, reusable Hugging Face CLIP model and processor."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageOps

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def normalize(vectors):
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError("Embeddings must be a nonempty finite 2-D array.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("CLIP returned zero or invalid embeddings.")
    return array / norms


def resolve_device(device=None):
    import torch
    if device not in (None, "cpu", "cuda"):
        raise ValueError("device must be cpu or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu.")
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class CLIPEncoder:
    def __init__(self, model_id=DEFAULT_CLIP_MODEL, *, revision="main", device=None, local_files_only=False):
        self.model_id, self.revision = model_id, revision
        self.device = device
        self.local_files_only = local_files_only
        self.model = self.processor = None

    def load(self):
        if self.model is not None:
            return
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
            device = resolve_device(self.device)
            options = dict(revision=self.revision, local_files_only=self.local_files_only,
                           token=os.getenv("HF_TOKEN") or None)
            processor = CLIPProcessor.from_pretrained(self.model_id, use_fast=False, **options)
            model = CLIPModel.from_pretrained(self.model_id, **options)
            # Float32 on both devices keeps scoring stable and is supported by CPU.
            model = model.to(device=device, dtype=torch.float32).eval()
            self.model, self.processor, self.device = model, processor, device
        except Exception as exc:
            raise RuntimeError(f"Cannot load CLIP '{self.model_id}'. Check Transformers, model/cache access and memory.") from exc

    def settings(self):
        self.load()
        return {"model_id": self.model_id, "revision": self.revision,
                "resolved_revision": getattr(self.model.config, "_commit_hash", None),
                "processor": self.processor.image_processor.to_dict(),
                "text_max_length": int(self.model.config.text_config.max_position_embeddings),
                "dtype": "float32", "normalization": "L2", "device": self.device}

    def encode_text(self, texts):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Supply nonempty text for CLIP.")
        self.load()
        import torch
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.model.config.text_config.max_position_embeddings)
        with torch.inference_mode():
            features = self.model.get_text_features(**inputs.to(self.device))
        return normalize(features.detach().float().cpu().numpy())

    def encode_images(self, paths):
        if not paths:
            raise ValueError("Supply at least one query/catalog image.")
        images = []
        try:
            for path in paths:
                with Image.open(path) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            self.load()
            import torch
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                features = self.model.get_image_features(**inputs.to(self.device))
            return normalize(features.detach().float().cpu().numpy())
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("A query/catalog image is missing or unreadable.") from exc
        finally:
            for image in images:
                image.close()
