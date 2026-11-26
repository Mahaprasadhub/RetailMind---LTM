"""Persistent normalized CLIP matrices and exact local cosine ranking."""
from __future__ import annotations

import json
import math
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from .catalog import file_hash, validate_catalog, write_json
from .clip_encoder import CLIPEncoder, normalize


def build_index(catalog, index_dir, *, encoder=None, batch_size=8):
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("batch_size must be an integer between 1 and 64.")
    products = validate_catalog(catalog)
    encoder = encoder or CLIPEncoder()
    image_batches, text_batches = [], []
    for start in range(0, len(products), batch_size):
        batch = products[start:start + batch_size]
        images = normalize(encoder.encode_images([p["image_path"] for p in batch]))
        texts = normalize(encoder.encode_text([p["description"] for p in batch]))
        if images.shape != texts.shape or images.shape[0] != len(batch):
            raise ValueError("CLIP output shape does not match the product batch/shared embedding space.")
        image_batches.append(images)
        text_batches.append(texts)
    images, texts = np.concatenate(image_batches), np.concatenate(text_batches)
    # Detect changes during an expensive build before publishing the index.
    validate_catalog(catalog)
    root = Path(index_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    arrays_path = root / f"embeddings_{uuid4().hex}.npz"
    np.savez_compressed(arrays_path, image_embeddings=images, text_embeddings=texts,
                        product_ids=np.asarray([p["product_id"] for p in products], dtype=str))
    metadata = {"schema_version": 1, "catalog": catalog, "embedding_settings": encoder.settings(),
                "transformers_version": version("transformers"), "numpy_version": np.__version__,
                "embedding_dimension": images.shape[1], "product_count": len(products),
                "batch_size": batch_size, "arrays_file": arrays_path.name,
                "arrays_sha256": file_hash(arrays_path),
                "scoring": "L2-normalized cosine; separate image and description matrices"}
    write_json(root / "index.json", metadata)
    return metadata


class ProductSearch:
    def __init__(self, index_dir, *, encoder=None, device=None, local_files_only=False):
        self.root = Path(index_dir).resolve()
        try:
            self.metadata = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
            meta = self.metadata
            if meta["schema_version"] != 1:
                raise ValueError("Unsupported index version.")
            self.products = validate_catalog(meta["catalog"])
            arrays_path = (self.root / meta["arrays_file"]).resolve()
            if not arrays_path.is_relative_to(self.root) or file_hash(arrays_path) != meta["arrays_sha256"]:
                raise ValueError("Index arrays are missing or changed.")
            with np.load(arrays_path, allow_pickle=False) as arrays:
                self.images = arrays["image_embeddings"].copy()
                self.texts = arrays["text_embeddings"].copy()
                ids = arrays["product_ids"].tolist()
            if ids != [p["product_id"] for p in self.products]:
                raise ValueError("Index row/product mapping differs from the catalog.")
            shape = (len(ids), meta["embedding_dimension"])
            if meta["product_count"] != len(ids) or self.images.shape != shape or self.texts.shape != shape:
                raise ValueError("Incompatible index dimensions.")
            for array in (self.images, self.texts):
                if array.dtype != np.float32 or not np.allclose(array, normalize(array), atol=1e-5):
                    raise ValueError("Index embeddings must be normalized float32 arrays.")
            settings = meta["embedding_settings"]
            self.encoder = encoder or CLIPEncoder(settings["model_id"],
                revision=settings.get("resolved_revision") or settings["revision"],
                device=device, local_files_only=local_files_only)
            self._model_checked = False
        except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile) as exc:
            raise ValueError(f"Cannot load index; rerun prepare and build. {exc}") from exc

    def _check_model(self):
        if self._model_checked:
            return
        expected, actual = self.metadata["embedding_settings"], self.encoder.settings()
        for field in ("model_id", "resolved_revision", "processor", "text_max_length", "normalization", "dtype"):
            if expected.get(field) != actual.get(field):
                raise ValueError(f"Query encoder differs from index ({field}); rebuild with this model/processor.")
        self._model_checked = True

    def search(self, *, text=None, image=None, top_k=5, image_weight=1.0):
        if (text is None) == (image is None):
            raise ValueError("Provide exactly one text or image query.")
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100.")
        if isinstance(image_weight, bool) or not isinstance(image_weight, (int, float)) or not math.isfinite(image_weight) or not 0 <= image_weight <= 1:
            raise ValueError("image_weight must be finite and between 0 and 1.")
        if text is not None and (not isinstance(text, str) or not text.strip() or len(text) > 1000):
            raise ValueError("Text queries must contain 1–1000 characters.")
        if image is not None and image_weight != 1:
            raise ValueError("Image queries search catalog images; image_weight must be 1.")
        self._check_model()
        query = normalize(self.encoder.encode_text([text]) if text is not None else self.encoder.encode_images([image]))
        if query.shape != (1, self.images.shape[1]):
            raise ValueError("Query embedding dimensions differ from the index; rebuild with this model.")
        scores = (self.images @ query[0])
        if text is not None:
            scores = image_weight * scores + (1 - image_weight) * (self.texts @ query[0])
        scores = np.clip(scores, -1, 1)
        order = np.lexsort((np.asarray([p["product_id"] for p in self.products]), -scores))[:top_k]
        return [{**self.products[int(row)], "rank": rank, "similarity": float(scores[row])}
                for rank, row in enumerate(order, 1)]
