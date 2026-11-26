"""Native FAISS + JSON persistence, atomic full rebuilds and LangChain retrieval."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.multimodal.catalog import file_hash, write_json
from src.multimodal.clip_encoder import normalize
from .corpus import bounded_int, check_sources, chunk_documents, collect_corpus, digest
from .embeddings import SentenceEmbeddings


def build_knowledge_base(index_dir, *, product_sources=None, document_sources=None,
                         product_limit=100, chunk_size=180, overlap=30, batch_size=16, embedder=None):
    bounded_int(batch_size, "batch_size", 1, 64)
    documents, report = collect_corpus(product_sources, document_sources, product_limit=product_limit)
    if report["failed_sources"]:
        raise ValueError(f"Requested sources failed; refusing a partial rebuild. Skipped inputs: {json.dumps(report['skipped'])}")
    if not documents:
        raise ValueError(f"No usable documents. Skipped inputs: {json.dumps(report['skipped'])}")
    embedder = embedder or SentenceEmbeddings(batch_size=batch_size)
    chunks = chunk_documents(documents, embedder, chunk_size=chunk_size, overlap=overlap)
    batches = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = normalize(embedder.embed_documents([part.page_content for part in batch]))
        if vectors.shape != (len(batch), embedder.settings()["dimension"]):
            raise ValueError("Embedding dimensions/rows do not match the corpus.")
        batches.append(vectors)
    vectors = np.ascontiguousarray(np.concatenate(batches), dtype=np.float32)
    check_sources(report["sources"])
    import faiss
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    root = Path(index_dir).resolve()
    build_id = uuid4().hex
    target = root / "builds" / build_id
    target.mkdir(parents=True)
    faiss.write_index(index, str(target / "vectors.faiss"))
    records = [{"text": part.page_content, "metadata": part.metadata} for part in chunks]
    write_json(target / "chunks.json", records)
    manifest = {"schema_version": 1, "status": "complete", "build_id": build_id,
        "created_at": datetime.now(timezone.utc).isoformat(), "backend": "faiss.IndexFlatIP",
        "metric": "cosine (inner product of L2-normalized vectors); higher is better",
        "embedding": embedder.settings(), "corpus": report,
        "chunking": {"size": chunk_size, "overlap": overlap, "units": "model tokenizer tokens without special tokens",
                     "splitter": "RecursiveCharacterTextSplitter", "separators": ["\n\n", "\n", ". ", " ", ""]},
        "statistics": {"documents": len(documents), "chunks": len(chunks), "dimension": vectors.shape[1],
                       "sources": len(report["sources"]), "skipped_records": len(report["skipped"]), "batch_size": batch_size},
        "files": {name: file_hash(target / name) for name in ("vectors.faiss", "chunks.json")},
        "versions": {name: version(name) for name in ("sentence-transformers", "faiss-cpu", "langchain-core", "langchain-text-splitters")}}
    write_json(target / "manifest.json", manifest)
    # Verify the completed native store before making it current. Failed builds never switch the pointer.
    KnowledgeBase._open_build(target, embedder=embedder)
    write_json(root / "current.json", {"build_id": build_id, "manifest_sha256": file_hash(target / "manifest.json")})
    return manifest


class KnowledgeBase:
    def __init__(self, index_dir, *, embedder=None, device=None, local_files_only=False):
        root = Path(index_dir).resolve()
        try:
            pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
            build_id = pointer["build_id"]
            if not isinstance(build_id, str) or len(build_id) != 32 or any(c not in "0123456789abcdef" for c in build_id):
                raise ValueError("Invalid build pointer.")
            target = root / "builds" / build_id
            if file_hash(target / "manifest.json") != pointer["manifest_sha256"]:
                raise ValueError("Manifest checksum mismatch.")
            loaded = self._open_build(target, embedder=embedder, device=device, local_files_only=local_files_only)
            self.__dict__.update(loaded.__dict__)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"Cannot load knowledge base; inspect sources and rebuild. {exc}") from exc

    @classmethod
    def _open_build(cls, target, *, embedder=None, device=None, local_files_only=False):
        import faiss
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema_version"] != 1 or manifest["status"] != "complete" or manifest["backend"] != "faiss.IndexFlatIP":
            raise ValueError("Unsupported or incomplete knowledge-base manifest.")
        check_sources(manifest["corpus"]["sources"])
        for name in ("vectors.faiss", "chunks.json"):
            if file_hash(target / name) != manifest["files"][name]:
                raise ValueError(f"Corrupt store file: {name}")
        chunks = json.loads((target / "chunks.json").read_text(encoding="utf-8"))
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("Empty or corrupt chunks.")
        ids = []
        for chunk in chunks:
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str) or not isinstance(chunk.get("metadata"), dict):
                raise ValueError("Malformed chunk record.")
            text, metadata = chunk["text"], chunk["metadata"]
            expected_id = digest(f"{metadata['document_id']}|{metadata['chunk_order']}|{text}")
            if not text.strip() or digest(text) != metadata["chunk_sha256"] or expected_id != metadata["chunk_id"]:
                raise ValueError("Chunk text/identity mismatch.")
            ids.append(metadata["chunk_id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs.")
        index = faiss.read_index(str(target / "vectors.faiss"))
        if not isinstance(index, faiss.IndexFlatIP) or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Unexpected FAISS index type/metric.")
        settings = manifest["embedding"]
        stats = manifest["statistics"]
        if index.ntotal != len(chunks) or index.ntotal != stats["chunks"] or index.d != settings["dimension"] or index.d != stats["dimension"]:
            raise ValueError("FAISS dimension/count differs from manifest/chunks.")
        # Validate unit vectors in bounded batches without importing/loading a model.
        for start in range(0, index.ntotal, 256):
            matrix = index.reconstruct_n(start, min(256, index.ntotal - start))
            if not np.allclose(matrix, normalize(matrix), atol=1e-5):
                raise ValueError("Stored vectors are not L2-normalized.")
        instance = object.__new__(cls)
        instance.manifest, instance.chunks, instance.index = manifest, chunks, index
        instance.build_dir = target
        instance.embedder = embedder or SentenceEmbeddings(settings["model_id"],
            revision=settings.get("resolved_revision") or settings["revision"], device=device,
            local_files_only=local_files_only, batch_size=stats["batch_size"])
        instance._checked_embedder = False
        return instance

    def _validate_search(self, top_k, filters):
        bounded_int(top_k, "top_k", 1, 100)
        if filters is None:
            return {}
        if not isinstance(filters, dict) or set(filters) - {"source_type", "product_id"}:
            raise ValueError("Filters must be a dict containing source_type and/or product_id.")
        if any(not isinstance(value, str) or not value.strip() for value in filters.values()):
            raise ValueError("Filter values must be nonempty strings.")
        if "source_type" in filters and filters["source_type"] not in ("product", "policy", "faq"):
            raise ValueError("source_type must be product, policy or faq.")
        return filters

    def search(self, query, *, top_k=5, filters=None):
        filters = self._validate_search(top_k, filters)
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("Query must contain 1–4000 characters and fit the embedding token limit.")
        candidates = [row for row, chunk in enumerate(self.chunks)
                      if all(chunk["metadata"].get(key) == value for key, value in filters.items())]
        if not candidates:
            return []
        if not self._checked_embedder:
            actual = self.embedder.settings()
            expected = self.manifest["embedding"]
            for field in ("model_id", "resolved_revision", "dimension", "normalization", "max_sequence_tokens", "preprocessing", "dtype"):
                if actual.get(field) != expected.get(field):
                    raise ValueError(f"Query embedding settings differ ({field}); rebuild with this model.")
            self._checked_embedder = True
        query_vector = normalize([self.embedder.embed_query(query.strip())])
        if query_vector.shape != (1, self.index.d):
            raise ValueError("Query embedding dimensions differ from the knowledge base.")
        # Exact search over all rows makes metadata filtering and equal-score ordering complete.
        # Workload is capped at 50,000 chunks during build; no approximate-search recall claim.
        scores, rows = self.index.search(np.ascontiguousarray(query_vector), self.index.ntotal)
        allowed = set(candidates)
        ranked = [(float(np.clip(score, -1, 1)), int(row)) for score, row in zip(scores[0], rows[0]) if int(row) in allowed]
        ranked.sort(key=lambda item: (-item[0], self.chunks[item[1]]["metadata"]["chunk_id"]))
        return [{"rank": rank, "score": score, "text": self.chunks[row]["text"],
                 "chunk_id": self.chunks[row]["metadata"]["chunk_id"], "metadata": self.chunks[row]["metadata"]}
                for rank, (score, row) in enumerate(ranked[:top_k], 1)]

    def as_retriever(self, *, top_k=5, filters=None):
        self._validate_search(top_k, filters)
        return KnowledgeBaseRetriever(knowledge_base=self, top_k=top_k, filters=filters)


class KnowledgeBaseRetriever(BaseRetriever):
    """LangChain retrieval adapter for later RAG chains; returns passages only."""
    knowledge_base: Any
    top_k: int = 5
    filters: dict | None = None

    def _get_relevant_documents(self, query: str, *, run_manager):
        results = self.knowledge_base.search(query, top_k=self.top_k, filters=self.filters)
        return [Document(page_content=row["text"], metadata={**row["metadata"], "score": row["score"], "rank": row["rank"]})
                for row in results]
