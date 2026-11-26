"""Day 20 tests: deterministic retrieval/reranker/judge mocks; no paid API calls."""
import asyncio
import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from src.rag.advanced_retrieval import AdvancedRetriever, CrossEncoderReranker, RetrievalConfig, RetrievalFailure
from src.rag.day20 import heldout
from src.rag.experiments import compare, load_selection, retrieval_metrics, select_configuration, validate_cases
from src.rag.grounded_qa import GroundedQA
from src.rag.ragas_judge import RagasJudge, judge_input, make_adapters
from src.rag.store import KnowledgeBase
from src.multimodal.catalog import write_json


def chunk(key, text, source_type="product"):
    return {"text": text, "metadata": {"chunk_id": key, "document_id": "doc-" + key,
        "source_path": "fixture.txt", "source_type": source_type, "product_id": key}}


class FakeKB:
    def __init__(self):
        self.chunks = [chunk("A", "Speaker with stereo pairing"), chunk("B", "Tracker monitors sleep"),
                       chunk("P", "Unopened item return policy is 30 days", "policy")]
        self.manifest = {"build_id": "fixture-build", "embedding": {"model_id": "fake-embedding"}, "corpus": {"sources": []}}
        self.embedder = Mock()
        self.embedder.settings.return_value = {"model_id": "fake-embedding"}
        self.search = Mock(side_effect=self._search)

    def _validate_search(self, top_k, filters):
        return KnowledgeBase._validate_search(self, top_k, filters)

    def _search(self, query, top_k=10, filters=None):
        rows = [dict(text=c["text"], metadata=dict(c["metadata"]), chunk_id=c["metadata"]["chunk_id"], score=score)
                for c, score in zip(self.chunks, [0.9, 0.5, 0.1])
                if all(c["metadata"].get(k) == v for k, v in (filters or {}).items())]
        return [{**row, "rank": rank} for rank, row in enumerate(rows[:top_k], 1)]


class FakeReranker:
    def __init__(self):
        self.calls = 0

    def score(self, query, candidates):
        self.calls += 1
        return [10 if row["chunk_id"] == "B" else -2 for row in candidates]

    def settings(self):
        return {"model_id": "fake-reranker", "resolved_revision": "fixed"}


def cases():
    return [
        {"id": "dev-a", "split": "dev", "question": "Speaker stereo", "answerability": "answerable", "reference": "Stereo pairing", "expected_sources": [{"product_id": "A"}]},
        {"id": "dev-gap", "split": "dev", "question": "Customs duty", "answerability": "insufficient_evidence", "reference": "Not covered", "expected_sources": []},
        {"id": "test-b", "split": "test", "question": "Tracker sleep", "answerability": "answerable", "reference": "Tracks sleep", "expected_sources": [{"product_id": "B"}]},
        {"id": "test-gap", "split": "test", "question": "Live stock counts", "answerability": "insufficient_evidence", "reference": "Not covered", "expected_sources": []}]


class Day20Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.kb = FakeKB()
        self.reranker = FakeReranker()
        self.dataset = self.root / "dataset.json"
        write_json(self.dataset, cases())
        self.client = Mock(model="test-generation")
        self.client.is_configured.return_value = True
        self.client.generate_messages.return_value = json.dumps({"status": "answered", "answer": "It monitors sleep [S1]."})

    def strategy(self, name="hybrid", **kwargs):
        return AdvancedRetriever(RetrievalConfig(strategy=name, **kwargs), reranker=self.reranker)

    def report(self, execution_kind="mocked"):
        return compare(self.kb, cases(), [RetrievalConfig()], dataset_path=self.dataset,
                       execution_kind=execution_kind, client=self.client)

    def test_rrf_uses_ranks_not_score_averaging(self):
        result = self.strategy().retrieve(self.kb, "Tracker sleep", top_k=3)
        b = next(row for row in result["candidates"] if row["chunk_id"] == "B")
        self.assertEqual(b["vector_rank"], 2)
        self.assertEqual(b["lexical_rank"], 1)
        self.assertAlmostEqual(b["fusion_score"], 0.5 / 62 + 0.5 / 61)
        self.assertNotEqual(b["fusion_score"], (b["vector_score"] + b["lexical_score"]) / 2)

    def test_filters_apply_to_both_branches(self):
        result = self.strategy().retrieve(self.kb, "Tracker sleep", top_k=3, filters={"product_id": "B"})
        self.assertEqual([d.metadata["product_id"] for d in result["documents"]], ["B"])
        self.kb.search.assert_called_once_with("Tracker sleep", top_k=10, filters={"product_id": "B"})
        empty = self.strategy().retrieve(self.kb, "anything", filters={"product_id": "missing"})
        self.assertEqual(empty["documents"], [])

    def test_no_keyword_match_still_uses_vector_branch(self):
        result = self.strategy().retrieve(self.kb, "zzzzzz", top_k=2)
        self.assertEqual(result["diagnostics"]["branches"]["lexical"]["matches"], 0)
        self.assertEqual(len(result["documents"]), 2)
        self.assertFalse(result["diagnostics"]["degraded"])

    def test_duplicate_candidates_keep_best_branch_rank(self):
        rows = self.kb._search("speaker")
        self.kb.search.side_effect = None
        self.kb.search.return_value = [rows[0], rows[0], rows[1]]
        result = self.strategy().retrieve(self.kb, "speaker", top_k=3)
        self.assertEqual(len({row["chunk_id"] for row in result["candidates"]}), len(result["candidates"]))
        a = next(row for row in result["candidates"] if row["chunk_id"] == "A")
        self.assertEqual(a["vector_rank"], 1)
        self.assertAlmostEqual(a["fusion_score"], 1 / 61)

    def test_failure_policy_and_degraded_diagnostics(self):
        self.kb.search.side_effect = RuntimeError("embedding unavailable")
        with self.assertRaises(RetrievalFailure) as error:
            self.strategy().retrieve(self.kb, "tracker")
        self.assertEqual(error.exception.diagnostics["branches"]["vector"]["status"], "failed")
        result = self.strategy(allow_degraded=True).retrieve(self.kb, "tracker")
        self.assertTrue(result["diagnostics"]["degraded"])
        self.assertEqual(result["documents"][0].metadata["product_id"], "B")

    def test_candidate_limits_and_invalid_config(self):
        result = self.strategy(max_candidates=1).retrieve(self.kb, "speaker", top_k=1)
        self.assertEqual(len(result["candidates"]), 1)
        for kwargs in ({"vector_candidates": 0}, {"rrf_k": -1}, {"vector_weight": float("nan")}, {"batch_size": 100}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RetrievalConfig(**kwargs)
        with self.assertRaises(ValueError):
            self.strategy(max_candidates=1).retrieve(self.kb, "speaker", top_k=2)

    def test_reranking_preserves_ids_scores_and_is_deterministic(self):
        strategy = self.strategy("reranked")
        first = strategy.retrieve(self.kb, "tracker", top_k=3)
        second = strategy.retrieve(self.kb, "tracker", top_k=3)
        self.assertEqual([d.metadata["chunk_id"] for d in first["documents"]], [d.metadata["chunk_id"] for d in second["documents"]])
        self.assertEqual(first["documents"][0].metadata["product_id"], "B")
        self.assertEqual(first["documents"][0].metadata["score_type"], "cross_encoder_logit")
        self.assertEqual(first["documents"][0].metadata["retrieval"]["vector_rank"], 2)
        self.assertEqual(first["documents"][0].metadata["retrieval"]["reranker_rank"], 1)
        self.assertEqual(self.reranker.calls, 2)

    def test_reranker_failure_is_not_silent_fallback(self):
        self.reranker.score = Mock(side_effect=ValueError("pair too long"))
        with self.assertRaises(RetrievalFailure) as error:
            self.strategy("reranked").retrieve(self.kb, "tracker")
        self.assertEqual(error.exception.diagnostics["reranking_error"], "pair_length")
        qa = GroundedQA(knowledge_base=self.kb, llm_client=self.client, retrieval_strategy=self.strategy("reranked"))
        result = qa.answer("tracker")
        self.assertEqual(result["status"], "retrieval_error")
        self.assertIn("retrieval_diagnostics", result)
        self.client.generate_messages.assert_not_called()

    def test_citations_follow_final_reranked_context(self):
        qa = GroundedQA(knowledge_base=self.kb, llm_client=self.client, retrieval_strategy=self.strategy("reranked"))
        result = qa.answer("Tracker sleep", top_k=1)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citations"][0]["metadata"]["product_id"], "B")
        self.assertEqual(result["citations"][0]["label"], "[S1]")
        self.assertGreater(len(result["retrieval_candidates"]), len(result["context_passages"]))
        self.assertGreaterEqual(result["generation_seconds"], 0)

    def test_cross_encoder_pair_limit_and_output_shape(self):
        runner = CrossEncoderReranker(RetrievalConfig(strategy="reranked", pair_max_length=32))
        model = Mock()
        runner.model = model
        model.tokenizer.model_max_length = 512
        model.tokenizer.encode.return_value = list(range(33))
        with self.assertRaisesRegex(ValueError, "not truncated"):
            runner.score("q", [{"text": "passage"}])
        model.predict.assert_not_called()
        model.tokenizer.encode.return_value = [1, 2]
        model.predict.return_value = np.asarray([float("nan")])
        with self.assertRaises(ValueError):
            runner.score("q", [{"text": "passage"}])

    def test_cross_encoder_model_load_is_reused(self):
        import torch  # Load before patch.dict restores sys.modules; PyTorch cannot be reinitialized.
        model = Mock()
        model.config.num_labels = 1
        model.tokenizer.model_max_length = 512
        model.tokenizer.encode.return_value = [1, 2]
        model.predict.return_value = np.asarray([0.3])
        factory = Mock(return_value=model)
        with patch.dict("sys.modules", {"sentence_transformers": SimpleNamespace(CrossEncoder=factory)}):
            runner = CrossEncoderReranker(device="cpu")
            runner.score("q", [{"text": "passage"}])
            runner.score("q", [{"text": "passage"}])
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(model.predict.call_count, 2)

    def test_metric_definitions(self):
        result = retrieval_metrics(["X", "A", "B"], [["A"], ["B", "C"]])
        self.assertEqual(result["hit"], 1)
        self.assertEqual(result["source_coverage"], 1)
        self.assertEqual(result["reciprocal_rank"], 0.5)
        self.assertEqual(retrieval_metrics(["A"], [["A"], ["B"]])["source_coverage"], 0.5)
        self.assertIsNone(retrieval_metrics(["A"], [[]]))

    def test_split_discipline_and_reference_resolution(self):
        malformed = cases()
        malformed[0] = 7
        with self.assertRaises(ValueError):
            validate_cases(malformed)
        bad = cases()
        bad[2]["question"] = bad[0]["question"]
        with self.assertRaises(ValueError):
            validate_cases(bad)
        report = self.report()
        self.assertTrue(all(row["split"] == "dev" for row in report["runs"][0]["rows"]))
        self.assertEqual(report["runs"][0]["rows"][0]["expected_chunk_groups"], [["A"]])

    def test_mocked_or_incomplete_measurements_keep_selection_pending(self):
        selected = select_configuration(self.report(), self.root / "selection.json")
        self.assertEqual(selected["status"], "pending")
        with self.assertRaises(ValueError):
            load_selection(self.root / "selection.json", self.kb)
        report = self.report(execution_kind="real_models")
        report["runs"][0]["unresolved_labels"] = 1
        self.assertEqual(select_configuration(report, self.root / "selection.json")["status"], "pending")

    def test_selection_rule_persistence_and_stale_dataset(self):
        report = self.report(execution_kind="real_models")  # Synthetic fixture for selection mechanics, not evidence of real inference.
        alternative = copy.deepcopy(report["runs"][0])
        alternative["config"]["strategy"] = "reranked"
        alternative["reranker_settings"] = {"resolved_revision": "fixed"}
        report["runs"].append(alternative)
        path = self.root / "selection.json"
        payload = select_configuration(report, path)
        self.assertEqual(payload["config"]["strategy"], "vector")  # Exact tie prefers simplicity.
        config, loaded = load_selection(path, self.kb)
        self.assertEqual(config.strategy, "vector")
        self.dataset.write_text(self.dataset.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "dataset changed"):
            load_selection(path, self.kb)
        report["split"] = "test"
        with self.assertRaises(ValueError):
            select_configuration(report, path)

    def test_heldout_admitted_only_once(self):
        path = self.root / "selection.json"
        select_configuration(self.report(execution_kind="real_models"), path)
        report, _ = heldout(path, self.kb, cases(), self.dataset, self.root / "reports", client=self.client)
        self.assertEqual(report["split"], "test")
        with self.assertRaisesRegex(ValueError, "already admitted"):
            heldout(path, self.kb, cases(), self.dataset, self.root / "reports", client=self.client)


class Day20JudgeTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(model="mock-judge")
        self.client.is_configured.return_value = True
        self.embedder = Mock()
        self.embedder.settings.return_value = {"model_id": "mock-embeddings"}
        self.result = {"status": "answered", "answer": "Final answer [S1].", "supplied_passages": [{"text": "Actually supplied evidence"}],
                       "context_passages": [{"text": "Do not use this alternative"}]}

    def test_judge_uses_exact_final_answer_and_supplied_context(self):
        data = judge_input("q", self.result, "reference")
        self.assertEqual(data["response"], self.result["answer"])
        self.assertEqual(data["retrieved_contexts"], ["Actually supplied evidence"])
        self.assertIsNone(judge_input("q", {"status": "insufficient_evidence"}, "reference"))

    def test_actual_ragas_adapter_interfaces_without_api_calls(self):
        from langchain_core.prompt_values import StringPromptValue
        self.client.generate.return_value = "{}"
        self.embedder.embed_query.return_value = [1.0, 0.0]
        with patch("requests.post", side_effect=AssertionError("No real API calls")):
            judge = RagasJudge(self.client, self.embedder)
            judge.load()
            self.assertEqual([metric.name for metric in judge.metrics], ["faithfulness", "answer_relevancy"])
            llm, embeddings = make_adapters(self.client, self.embedder)
            output = llm.generate_text(StringPromptValue(text="judge prompt"), n=2)
            self.assertEqual(len(output.generations[0]), 2)
            self.assertTrue(llm.is_finished(output))
            self.assertEqual(asyncio.run(embeddings.aembed_query("q")), [1, 0])
            self.assertEqual(len(asyncio.run(llm.agenerate_text(StringPromptValue(text="prompt"))).generations), 1)

    def test_metric_success_failure_and_sample_cap(self):
        judge = RagasJudge(self.client, self.embedder, max_samples=1)
        judge.metrics = [SimpleNamespace(name="faithfulness", single_turn_ascore=AsyncMock(return_value=0.8)),
                         SimpleNamespace(name="answer_relevancy", single_turn_ascore=AsyncMock(side_effect=ValueError("judge failure")))]
        result = judge.score("q", self.result, "ref")
        self.assertEqual(result["status"], "partial_failure")
        self.assertEqual(result["metrics"]["faithfulness"]["score"], 0.8)
        self.assertIsNone(result["metrics"]["answer_relevancy"]["score"])
        self.assertEqual(judge.score("q", self.result, "ref")["status"], "skipped")

    def test_missing_config_and_abstentions_are_not_judge_scores(self):
        self.client.is_configured.return_value = False
        judge = RagasJudge(self.client, self.embedder)
        self.assertEqual(judge.score("q", self.result, "ref")["status"], "configuration_error")
        self.assertEqual(judge.score("q", {"status": "generation_error"}, "ref")["status"], "skipped")
        self.client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
