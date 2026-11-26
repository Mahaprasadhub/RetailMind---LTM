"""Day 20 BM25/vector RRF fusion and bounded cross-encoder reranking."""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from langchain_core.documents import Document

from .corpus import bounded_int, check_sources
from src.multimodal.clip_encoder import resolve_device

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RetrievalConfig:
    strategy: str = "vector"
    vector_candidates: int = 10
    lexical_candidates: int = 10
    max_candidates: int = 30
    rrf_k: int = 60
    vector_weight: float = 0.5
    allow_degraded: bool = False
    reranker_model: str = DEFAULT_RERANKER
    reranker_revision: str = "main"
    batch_size: int = 8
    pair_max_length: int = 512

    def __post_init__(self):
        if self.strategy not in ("vector", "hybrid", "reranked"):
            raise ValueError("strategy must be vector, hybrid or reranked.")
        for name in ("vector_candidates", "lexical_candidates"):
            bounded_int(getattr(self, name), name, 1, 100)
        bounded_int(self.max_candidates, "max_candidates", 1, 100)
        bounded_int(self.rrf_k, "rrf_k", 0, 1000)
        bounded_int(self.batch_size, "batch_size", 1, 32)
        bounded_int(self.pair_max_length, "pair_max_length", 32, 512)
        if isinstance(self.vector_weight, bool) or not isinstance(self.vector_weight, (int, float)) or not math.isfinite(self.vector_weight) or not 0 <= self.vector_weight <= 1:
            raise ValueError("vector_weight must be finite and between 0 and 1.")
        if type(self.allow_degraded) is not bool:
            raise ValueError("allow_degraded must be boolean.")
        if not self.reranker_model or not self.reranker_revision:
            raise ValueError("Reranker model and revision are required.")


class RetrievalFailure(RuntimeError):
    def __init__(self, message, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(message)


class CrossEncoderReranker:
    def __init__(self, config=None, *, device=None, local_files_only=False):
        self.config = config or RetrievalConfig(strategy="reranked")
        self.device, self.local_files_only = device, local_files_only
        self.model = None

    def load(self):
        if self.model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            self.device = resolve_device(self.device)
            model = CrossEncoder(self.config.reranker_model, revision=self.config.reranker_revision,
                max_length=self.config.pair_max_length, device=self.device, local_files_only=self.local_files_only,
                trust_remote_code=False, token=os.getenv("HF_TOKEN") or None)
            if model.config.num_labels != 1:
                raise ValueError("Reranker must return one score per pair.")
            model.model.float().eval()
            self.model = model
        except Exception:
            raise RuntimeError("Cross-encoder could not load. Check model/cache access, dependencies, device and memory.") from None

    def settings(self):
        self.load()
        return {"model_id": self.config.reranker_model, "revision": self.config.reranker_revision,
                "resolved_revision": getattr(self.model.config, "_commit_hash", None),
                "pair_max_length": self.config.pair_max_length, "score": "raw cross-encoder logit; higher is better",
                "truncation": "reject overlong query+passage pairs; no silent truncation", "dtype": "float32", "device": self.device}

    def score(self, query, candidates):
        self.load()
        pairs = [(query, row["text"]) for row in candidates]
        for question, text in pairs:
            size = len(self.model.tokenizer.encode(question, text, add_special_tokens=True, truncation=False))
            capacity = min(self.config.pair_max_length, self.model.tokenizer.model_max_length)
            if size > capacity:
                raise ValueError(f"Cross-encoder pair has {size} tokens; limit {capacity}. Reduce chunks/query; pair was not truncated.")
        if not pairs:
            return []
        import torch
        import inspect
        activation = "activation_fn" if "activation_fn" in inspect.signature(self.model.predict).parameters else "activation_fct"
        with torch.inference_mode():
            scores = self.model.predict(pairs, batch_size=self.config.batch_size, show_progress_bar=False,
                convert_to_numpy=True, **{activation: torch.nn.Identity()})
        scores = np.asarray(scores).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Cross-encoder returned invalid score count or values.")
        return scores.astype(float).tolist()


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class AdvancedRetriever:
    def __init__(self, config=None, *, reranker=None, device=None, local_files_only=False):
        self.config = config or RetrievalConfig()
        self.reranker = reranker or CrossEncoderReranker(self.config, device=device, local_files_only=local_files_only)
        self._lexical_key = None

    def lexical_search(self, kb, query, count, filters):
        key = tuple(row["metadata"]["chunk_id"] for row in kb.chunks)
        if key != self._lexical_key:
            self._term_counts = [Counter(terms(row["text"])) for row in kb.chunks]
            self._lengths = [sum(counts.values()) for counts in self._term_counts]
            self._avg_length = sum(self._lengths) / max(1, len(self._lengths)) or 1
            self._df = Counter(term for counts in self._term_counts for term in counts)
            self._lexical_key = key
        query_terms = set(terms(query))
        ranked = []
        for index, (chunk, counts) in enumerate(zip(kb.chunks, self._term_counts)):
            if any(chunk["metadata"].get(key) != value for key, value in filters.items()):
                continue
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if frequency:
                    idf = math.log(1 + (len(kb.chunks) - self._df[term] + 0.5) / (self._df[term] + 0.5))
                    score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * self._lengths[index] / self._avg_length))
            if score > 0:
                ranked.append({"text": chunk["text"], "metadata": dict(chunk["metadata"]),
                               "chunk_id": chunk["metadata"]["chunk_id"], "score": score})
        ranked.sort(key=lambda row: (-row["score"], row["chunk_id"]))
        return ranked[:count]

    def retrieve(self, kb, query, *, top_k=3, filters=None):
        bounded_int(top_k, "top_k", 1, 20)
        filters = kb._validate_search(top_k, filters)
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("Query must contain 1–4000 characters.")
        if hasattr(kb, "manifest"):
            check_sources(kb.manifest["corpus"]["sources"])
        config = self.config
        if top_k > config.max_candidates or (config.strategy == "vector" and top_k > config.vector_candidates):
            raise ValueError("Final top-k exceeds the configured candidate limit.")
        diagnostic = {"config": asdict(config), "branches": {}, "degraded": False, "timings_seconds": {}}
        branches = {}
        for branch in (["vector"] if config.strategy == "vector" else ["vector", "lexical"]):
            started = perf_counter()
            try:
                if branch == "vector":
                    rows = kb.search(query, top_k=config.vector_candidates, filters=filters)
                else:
                    rows = self.lexical_search(kb, query, config.lexical_candidates, filters)
                branches[branch] = rows
                diagnostic["branches"][branch] = {"status": "ok", "matches": len(rows)}
            except Exception:
                diagnostic["branches"][branch] = {"status": "failed", "matches": 0}
                diagnostic["degraded"] = True
            diagnostic["timings_seconds"][branch] = perf_counter() - started
        if diagnostic["degraded"] and (not config.allow_degraded or not branches):
            raise RetrievalFailure("Retrieval branch failed; strict mode refuses a partial result.", diagnostic)
        candidates = {}
        for branch, rows in branches.items():
            for rank, row in enumerate(rows, 1):
                chunk_id = row["chunk_id"]
                entry = candidates.setdefault(chunk_id, {"chunk_id": chunk_id, "text": row["text"],
                    "metadata": dict(row["metadata"]), "vector_rank": None, "vector_score": None,
                    "lexical_rank": None, "lexical_score": None, "fusion_score": 0.0})
                if entry[f"{branch}_rank"] is not None:
                    continue
                entry[f"{branch}_rank"] = rank
                entry[f"{branch}_score"] = float(row["score"])
                weight = config.vector_weight if branch == "vector" else 1 - config.vector_weight
                entry["fusion_score"] += weight / (config.rrf_k + rank)
        fused = list(candidates.values())
        if config.strategy == "vector":
            fused.sort(key=lambda row: (row["vector_rank"], row["chunk_id"]))
        else:
            fused = [row for row in fused if row["fusion_score"] > 0]
            fused.sort(key=lambda row: (-row["fusion_score"], row["chunk_id"]))
        fused = fused[:config.max_candidates]
        for rank, row in enumerate(fused, 1):
            row["fusion_rank"] = rank
        ranking = list(fused)
        diagnostic["timings_seconds"]["reranking"] = 0.0
        if config.strategy == "reranked" and fused:
            started = perf_counter()
            try:
                scores = self.reranker.score(query, fused)
                if len(scores) != len(fused) or not all(math.isfinite(s) for s in scores):
                    raise ValueError("Invalid reranker scores.")
                ranking = [{**row, "reranker_score": float(score)} for row, score in zip(fused, scores)]
                ranking.sort(key=lambda row: (-row["reranker_score"], row["chunk_id"]))
                for rank, row in enumerate(ranking, 1):
                    row["reranker_rank"] = rank
                diagnostic["reranker"] = self.reranker.settings()
                diagnostic["reranking_status"] = "ok"
            except Exception as exc:
                diagnostic["reranking_status"] = "failed"
                diagnostic["reranking_error"] = "pair_length" if isinstance(exc, ValueError) else "model_or_inference"
                diagnostic["timings_seconds"]["reranking"] = perf_counter() - started
                raise RetrievalFailure("Reranking failed; no successful rerank is claimed.", diagnostic) from None
            diagnostic["timings_seconds"]["reranking"] = perf_counter() - started
        documents = []
        for rank, row in enumerate(ranking[:top_k], 1):
            score_type = "cross_encoder_logit" if config.strategy == "reranked" else "rrf" if config.strategy == "hybrid" else "cosine"
            score = row["reranker_score"] if score_type == "cross_encoder_logit" else row["fusion_score"] if score_type == "rrf" else row["vector_score"]
            metadata = {**row["metadata"], "score": score, "rank": rank, "score_type": score_type,
                        "retrieval": {key: value for key, value in row.items() if key not in ("text", "metadata")}}
            documents.append(Document(page_content=row["text"], metadata=metadata))
        return {"documents": documents, "candidates": fused, "ranked_candidates": ranking, "diagnostics": diagnostic}
