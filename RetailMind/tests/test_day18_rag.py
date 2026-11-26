"""Deterministic mock embeddings with real LangChain splitting and native FAISS I/O."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document

from src.multimodal.catalog import file_hash, write_json
from src.rag.corpus import chunk_documents, collect_corpus, digest
from src.rag.day18 import main
from src.rag.embeddings import SentenceEmbeddings
from src.rag.evaluation import evaluate
from src.rag.review import render_results
from src.rag.store import KnowledgeBase, build_knowledge_base
from src.assistant.knowledge_retriever import KnowledgeRetriever


class FakeEmbeddings:
    def __init__(self):
        self.batches = []

    def settings(self):
        return {"model_id": "fake", "revision": "fixed", "resolved_revision": "fixed",
                "dimension": 4, "max_sequence_tokens": 256, "max_content_tokens": 254,
                "normalization": "L2", "preprocessing": "strip surrounding whitespace; no prompt prefix", "dtype": "float32"}

    def token_length(self, text):
        return len(text.split())

    def validate_texts(self, texts):
        if any(not text.strip() or self.token_length(text) > 254 for text in texts):
            raise ValueError("Invalid/overlong text.")

    def embed_query(self, text):
        self.validate_texts([text])
        text = text.lower()
        if "speaker" in text or "stereo" in text:
            return [1, 0, 0, 0]
        if "tracker" in text or "sleep" in text:
            return [0, 1, 0, 0]
        if "return" in text or "refund" in text:
            return [0, 0, 1, 0]
        if "shipping" in text:
            return [0, 0, 0, 1]
        return [0.5, 0.5, 0.5, 0.5]

    def embed_documents(self, texts):
        self.batches.append(len(texts))
        return [self.embed_query(text) for text in texts]


class Day18Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.products = self.root / "products.json"
        self.policy = self.root / "policies.txt"
        self.rows = [{"product_id": "A", "name": "Smart Speaker", "description": "Supports stereo pairing"},
                     {"product_id": "B", "name": "Fitness Tracker", "description": "Tracks sleep"}]
        write_json(self.products, {"products": self.rows})
        self.policy.write_text("Return policy: unopened goods can be returned within 30 days.", encoding="utf-8")
        self.embedder = FakeEmbeddings()
        self.index_dir = self.root / "knowledge_base"

    def corpus(self):
        return collect_corpus([self.products], [self.policy])

    def build(self, **kwargs):
        return build_knowledge_base(self.index_dir, product_sources=[self.products],
            document_sources=[self.policy], embedder=self.embedder, **kwargs)

    def load(self):
        return KnowledgeBase(self.index_dir, embedder=self.embedder)

    def test_corpus_provenance_and_stable_ids(self):
        first, report = self.corpus()
        second, _ = self.corpus()
        self.assertEqual(len(first), 3)
        self.assertEqual([d.metadata["document_id"] for d in first], [d.metadata["document_id"] for d in second])
        self.assertEqual(first[0].metadata["product_id"], "A")
        self.assertTrue(all(isinstance(d, Document) for d in first))
        self.assertEqual(report["skipped"], [])
        self.assertEqual(report["sources"][0]["sha256"], file_hash(self.products))

    def test_skipped_records_duplicates_missing_and_subset(self):
        write_json(self.products, {"products": self.rows + [self.rows[0], {"name": "No ID"}, {"product_id": "empty"}, 7]})
        docs, report = collect_corpus([self.products, self.products], [self.root / "missing.txt"])
        self.assertEqual(len(docs), 2)
        self.assertEqual(len(report["skipped"]), 6)
        self.assertEqual(len(report["failed_sources"]), 1)
        docs, report = collect_corpus([self.products], [], product_limit=1)
        self.assertEqual(len(docs), 1)
        self.assertTrue(any("subset limit" in row["reason"] for row in report["skipped"]))

    def test_csv_without_images_and_faq_markdown(self):
        csv = self.root / "styles.csv"
        csv.write_text("id,productDisplayName,articleType,baseColour\n1,Red shirt,Tshirts,Red\n", encoding="utf-8")
        faq = self.root / "faq.json"
        write_json(faq, {"faqs": [{"id": "return", "question": "Can I return it?", "answer": "Within 30 days", "page": 2}]})
        md = self.root / "policies.md"
        md.write_text("# Shipping\nStandard delivery.\n# Warranty\nHardware coverage.", encoding="utf-8")
        docs, _ = collect_corpus([csv], [faq, md])
        self.assertEqual(len(docs), 4)
        self.assertEqual(docs[0].metadata["product_id"], "fashion:1")
        self.assertEqual(docs[1].metadata["source_type"], "faq")
        self.assertEqual(docs[1].metadata["page"], 2)
        self.assertEqual(docs[2].metadata["section"], "Shipping")

    def test_empty_and_malformed_sources(self):
        self.policy.write_text("")
        self.products.write_text("{")
        docs, report = self.corpus()
        self.assertFalse(docs)
        self.assertEqual(len(report["failed_sources"]), 2)
        with self.assertRaisesRegex(ValueError, "partial rebuild"):
            self.build()

    def test_chunks_overlap_ids_and_provenance(self):
        text = " ".join(f"word{i}" for i in range(30))
        doc = Document(page_content=text, metadata={"document_id": "id", "source_path": "source.md", "section": "Returns"})
        first = chunk_documents([doc], self.embedder, chunk_size=8, overlap=2)
        second = chunk_documents([doc], self.embedder, chunk_size=8, overlap=2)
        self.assertGreater(len(first), 1)
        self.assertEqual(first[0].page_content.split()[-2:], first[1].page_content.split()[:2])
        self.assertEqual([c.metadata["chunk_id"] for c in first], [c.metadata["chunk_id"] for c in second])
        self.assertEqual(first[0].metadata["section"], "Returns")
        self.assertEqual(first[1].metadata["chunk_order"], 1)
        self.assertTrue(all(len(c.page_content.split()) <= 8 for c in first))
        short = chunk_documents([Document(page_content="Short product", metadata={"document_id": "short"})], self.embedder)
        self.assertEqual(len(short), 1)

    def test_chunk_parameters_and_token_limit(self):
        docs, _ = self.corpus()
        for kwargs in ({"chunk_size": 0}, {"overlap": -1}, {"overlap": 180}, {"chunk_size": 255}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                chunk_documents(docs, self.embedder, **kwargs)
        with patch.object(self.embedder, "validate_texts", side_effect=ValueError("Too many tokens")):
            with self.assertRaises(ValueError):
                chunk_documents(docs, self.embedder)

    def test_real_faiss_persistence_ranking_and_langchain_adapter(self):
        manifest = self.build(batch_size=2)
        kb = self.load()
        first = kb.search("speaker", top_k=2)
        second = self.load().search("speaker", top_k=2)
        self.assertEqual(first, second)
        self.assertEqual(first[0]["metadata"]["product_id"], "A")
        self.assertAlmostEqual(first[0]["score"], 1.0)
        self.assertEqual(manifest["statistics"]["chunks"], 3)
        self.assertEqual(self.embedder.batches, [2, 1])
        docs = kb.as_retriever(top_k=1).invoke("speaker")
        self.assertEqual(docs[0].metadata["product_id"], "A")
        self.assertIsInstance(docs[0], Document)

    def test_filters_ties_and_small_corpus(self):
        self.build()
        kb = self.load()
        result = kb.search("return", top_k=100, filters={"source_type": "policy"})
        self.assertEqual(len(result), 1)
        result = kb.search("speaker", filters={"product_id": "B"})
        self.assertEqual(result[0]["metadata"]["product_id"], "B")
        self.assertEqual(kb.search("speaker", filters={"product_id": "missing"}), [])
        tied = kb.search("unknown", top_k=100)
        self.assertEqual([r["chunk_id"] for r in tied], sorted(r["chunk_id"] for r in tied))

    def test_invalid_queries_and_filters(self):
        self.build()
        kb = self.load()
        for query, kwargs in (("", {}), (" ", {}), ("x" * 4001, {}), (None, {}),
                              ("return", {"top_k": 0}), ("return", {"top_k": True}),
                              ("return", {"filters": {"arbitrary": "x"}}),
                              ("return", {"filters": {"source_type": "image"}}),
                              ("return", {"filters": {"product_id": ""}})):
            with self.subTest(query=query, kwargs=kwargs), self.assertRaises(ValueError):
                kb.search(query, **kwargs)

    def test_model_mismatch_and_dimension_validation(self):
        self.build()
        kb = self.load()
        with patch.object(self.embedder, "settings", return_value={"model_id": "different"}):
            with self.assertRaisesRegex(ValueError, "settings differ"):
                kb.search("speaker")
        with patch.object(self.embedder, "embed_query", return_value=[1, 0]):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                kb.search("speaker")

    def test_rebuild_is_idempotent_and_removes_deleted_records(self):
        first = self.build()
        initial_ids = [r["metadata"]["chunk_id"] for r in self.load().chunks]
        second = self.build()
        self.assertNotEqual(first["build_id"], second["build_id"])
        self.assertEqual(initial_ids, [r["metadata"]["chunk_id"] for r in self.load().chunks])
        write_json(self.products, {"products": self.rows[:1]})
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.load()
        self.build()
        self.assertEqual(self.load().index.ntotal, 2)
        self.assertEqual(self.load().search("tracker", filters={"product_id": "B"}), [])

    def test_failed_rebuild_keeps_active_pointer(self):
        self.build()
        pointer = (self.index_dir / "current.json").read_bytes()
        with patch("faiss.write_index", side_effect=RuntimeError("disk failure")):
            with self.assertRaises(RuntimeError):
                self.build()
        self.assertEqual((self.index_dir / "current.json").read_bytes(), pointer)

        self.assertTrue(self.load().search("speaker"))
        with self.assertRaises(ValueError):
            build_knowledge_base(self.index_dir, product_sources=[self.products],
                document_sources=[self.root / "missing.txt"], embedder=self.embedder)
        self.assertEqual((self.index_dir / "current.json").read_bytes(), pointer)

    def test_source_with_only_invalid_records_blocks_publication(self):
        bad = self.root / "invalid_faq.json"
        write_json(bad, {"faqs": [{"question": "Missing answer"}]})
        docs, report = collect_corpus([self.products], [bad])
        self.assertEqual(len(docs), 2)
        self.assertEqual(report["failed_sources"], [str(bad)])
        with self.assertRaisesRegex(ValueError, "partial rebuild"):
            build_knowledge_base(self.index_dir, product_sources=[self.products], document_sources=[bad], embedder=self.embedder)
        self.assertFalse((self.index_dir / "current.json").exists())

    def test_corrupt_store_unsupported_manifest_and_deleted_source(self):
        self.build()
        kb = self.load()
        path = kb.build_dir / "vectors.faiss"
        original = path.read_bytes()
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Corrupt store"):
            self.load()
        path.write_bytes(original)
        manifest = kb.manifest
        manifest["schema_version"] = 999
        write_json(kb.build_dir / "manifest.json", manifest)
        write_json(self.index_dir / "current.json", {"build_id": manifest["build_id"],
            "manifest_sha256": file_hash(kb.build_dir / "manifest.json")})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.load()
        manifest["schema_version"] = 1
        write_json(kb.build_dir / "manifest.json", manifest)
        write_json(self.index_dir / "current.json", {"build_id": manifest["build_id"],
            "manifest_sha256": file_hash(kb.build_dir / "manifest.json")})
        self.policy.unlink()
        with self.assertRaisesRegex(ValueError, "Source changed"):
            self.load()

    def test_inspection_does_not_load_embedding_model(self):
        self.build()
        with patch.object(SentenceEmbeddings, "load", side_effect=AssertionError("No model loads")):
            kb = KnowledgeBase(self.index_dir)
            self.assertEqual(kb.manifest["statistics"]["chunks"], 3)

    def test_existing_retriever_semantic_mode_is_explicit(self):
        self.build()
        retriever = KnowledgeRetriever()
        lexical = retriever.retrieve_knowledge("return window")
        self.assertIn("policy_matches", lexical)
        results = retriever.retrieve_semantic_passages("speaker", limit=1, knowledge_base=self.load())
        self.assertEqual(results[0]["metadata"]["product_id"], "A")

    def test_evaluation_labels_ooc_and_report(self):
        self.build()
        kb = self.load()
        cases = [{"query": "speaker", "expected": {"product_id": "A"}},
                 {"query": "return", "expected": {"source_type": "policy", "contains": "30 days"}},
                 {"query": "unknown", "out_of_corpus": True},
                 {"query": "absent", "expected": {"product_id": "absent"}}]
        result = evaluate(kb, cases, top_k=1)
        self.assertEqual((result["hits"], result["labeled_queries"], result["out_of_corpus_queries"], result["unresolved_queries"]), (2, 2, 1, 1))
        self.assertEqual(result["hit_at_k"], 1.0)
        self.assertIsNone(result["queries"][2]["hit"])
        self.assertTrue(result["queries"][0]["expected_document_ids"])
        page = Path(render_results(result, self.root / "reports"))
        self.assertIn("speaker", page.read_text())
        payload = {"query": "<script>", "results": []}
        page = Path(render_results(payload, self.root / "reports"))
        self.assertIn("&lt;script&gt;", page.read_text())

    def test_sentence_adapter_no_silent_truncation(self):
        adapter = SentenceEmbeddings()
        adapter.model = Mock()
        adapter.model.max_seq_length = 4
        adapter.model.tokenizer.encode.side_effect = lambda text, **kwargs: list(range(len(text.split()) + (2 if kwargs.get("add_special_tokens") else 0)))
        with self.assertRaisesRegex(ValueError, "exceeding model limit"):
            adapter.embed_query("one two three")
        adapter.model.encode.assert_not_called()
        self.assertEqual(adapter.token_length("one two"), 2)
        adapter.model.encode.return_value = np.asarray([[3, 4]], dtype=np.float32)
        self.assertTrue(np.allclose(adapter.embed_query("hello"), [0.6, 0.8]))

    def test_cli_missing_store_is_clear(self):
        with self.assertRaises(SystemExit) as result:
            main(["inspect", "--index-dir", str(self.index_dir)])
        self.assertEqual(result.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
