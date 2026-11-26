"""LangChain Embeddings adapter with explicit sentence-transformers token limits."""
from __future__ import annotations

import os

import numpy as np
from langchain_core.embeddings import Embeddings

from src.multimodal.clip_encoder import normalize, resolve_device

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceEmbeddings(Embeddings):
    def __init__(self, model_id=DEFAULT_MODEL, *, revision="main", device=None, local_files_only=False, batch_size=16):
        from .corpus import bounded_int
        bounded_int(batch_size, "batch_size", 1, 64)
        self.model_id, self.revision = model_id, revision
        self.device, self.local_files_only, self.batch_size = device, local_files_only, batch_size
        self.model = None

    def load(self):
        if self.model is not None:
            return
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            device = resolve_device(self.device)
            model = SentenceTransformer(self.model_id, revision=self.revision, device=device,
                local_files_only=self.local_files_only, trust_remote_code=False,
                token=os.getenv("HF_TOKEN") or None)
            model.float().eval()
            self.model, self.device = model, device
        except Exception as exc:
            raise RuntimeError(f"Cannot load sentence embeddings '{self.model_id}'. Check dependencies, model/cache access and memory.") from exc

    def settings(self):
        self.load()
        special = self.model.tokenizer.num_special_tokens_to_add(pair=False)
        return {"model_id": self.model_id, "revision": self.revision,
                "resolved_revision": getattr(self.model[0].auto_model.config, "_commit_hash", None),
                "dimension": (self.model.get_embedding_dimension() if hasattr(self.model, "get_embedding_dimension")
                              else self.model.get_sentence_embedding_dimension()),
                "max_sequence_tokens": self.model.max_seq_length,
                "max_content_tokens": self.model.max_seq_length - special,
                "normalization": "L2", "preprocessing": "strip surrounding whitespace; no prompt prefix",
                "dtype": "float32"}

    def token_length(self, text):
        self.load()
        return len(self.model.tokenizer.encode(text, add_special_tokens=False, truncation=False))

    def validate_texts(self, texts):
        self.load()
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Embedding inputs must contain nonempty text.")
            count = len(self.model.tokenizer.encode(text.strip(), add_special_tokens=True, truncation=False))
            if count > self.model.max_seq_length:
                raise ValueError(f"Input has {count} tokens, exceeding model limit {self.model.max_seq_length}; reduce chunk size or shorten query.")

    def embed_documents(self, texts):
        self.validate_texts(texts)
        import torch
        with torch.inference_mode():
            vectors = self.model.encode([text.strip() for text in texts], batch_size=self.batch_size,
                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, prompt="")
        return normalize(np.asarray(vectors, dtype=np.float32)).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]
