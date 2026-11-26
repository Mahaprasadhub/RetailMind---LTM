"""Fixed-split retrieval experiments and evidence-backed configuration selection."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from statistics import mean
from collections import Counter
from time import perf_counter
from pathlib import Path

from src.multimodal.catalog import file_hash, write_json
from src.assistant.llm_client import LLMClient
from .advanced_retrieval import AdvancedRetriever, RetrievalConfig
from .grounded_qa import GroundedQA, SYSTEM_PROMPT
from .qa_evaluation import source_matches

SELECTION_RULE = "Maximize dev mean source coverage, then MRR; exact ties prefer vector, hybrid, reranked, then canonical parameter JSON. No test/judge scores used."


def validate_cases(cases):
    if not isinstance(cases, list) or not 2 <= len(cases) <= 50:
        raise ValueError("Dataset must contain 2–50 dev/test cases.")
    ids, questions = set(), set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each evaluation case must be an object.")
        if case.get("split") not in ("dev", "test") or case.get("answerability") not in ("answerable", "insufficient_evidence", "conflicting"):
            raise ValueError("Each case requires a valid split/answerability label.")
        if not all(isinstance(case.get(key), str) and case[key].strip() for key in ("id", "question", "reference")):
            raise ValueError("Each case requires id, question and reference text.")
        if len(case["question"]) > 4000 or len(case["reference"]) > 6000:
            raise ValueError("Evaluation question/reference exceeds the supported text limit.")
        normalized = " ".join(case["question"].lower().split())
        if case["id"] in ids or normalized in questions:
            raise ValueError("Duplicate IDs/questions across evaluation splits.")
        ids.add(case["id"])
        questions.add(normalized)
        selectors = case.get("expected_sources")
        if not isinstance(selectors, list) or (case["answerability"] != "insufficient_evidence" and not selectors):
            raise ValueError("Answerable/conflicting cases need source selectors.")
        for selector in selectors:
            if not isinstance(selector, dict) or not selector or set(selector) - {"product_id", "source_type", "contains"} or any(not isinstance(v, str) or not v for v in selector.values()):
                raise ValueError("Invalid expected-source selector.")
    if {case["split"] for case in cases} != {"dev", "test"}:
        raise ValueError("Both dev and held-out test splits are required.")


def retrieval_metrics(ranked_ids, expected_groups):
    if not expected_groups or not all(expected_groups):
        return None
    groups = [set(group) for group in expected_groups]
    relevant = set().union(*groups)
    return {"hit": float(any(key in relevant for key in ranked_ids)),
            "source_coverage": sum(bool(set(ranked_ids) & group) for group in groups) / len(groups),
            "reciprocal_rank": next((1 / rank for rank, key in enumerate(ranked_ids, 1) if key in relevant), 0.0)}


def run_configuration(kb, cases, config, *, top_k=1, generate=False, client=None, judge=None, reranker=None):
    strategy = AdvancedRetriever(config, reranker=reranker)
    qa = GroundedQA(knowledge_base=kb, llm_client=client or LLMClient(), retrieval_strategy=strategy,
                    context_bytes=8000, input_budget=8192, max_output_tokens=512, history_bytes=0)
    rows = []
    for case in cases:
        expected = [[chunk["metadata"]["chunk_id"] for chunk in kb.chunks if source_matches(chunk, selector)]
                    for selector in case["expected_sources"]]
        started = perf_counter()
        result = qa.answer(case["question"], top_k=top_k, filters=case.get("filters"), retrieval_only=not generate)
        final_ids = [row["chunk_id"] for row in result["retrieved_passages"]]
        candidates = result.get("retrieval_candidates", result["retrieved_passages"])
        context_ids = [row["chunk_id"] for row in result["context_passages"]]
        metrics = retrieval_metrics(final_ids, expected)
        row = {"id": case["id"], "split": case["split"], "question": case["question"], "reference": case["reference"],
               "answerability": case["answerability"], "expected_chunk_groups": expected,
               "reference_sources": [chunk for chunk in kb.chunks if any(chunk["metadata"]["chunk_id"] in group for group in expected)],
               "label_status": "resolved" if expected and all(expected) else "unresolved" if expected else "coverage_gap",
               "retrieval_metrics": metrics,
               "candidate_metrics": retrieval_metrics([p["chunk_id"] for p in candidates], expected),
               "context_metrics": retrieval_metrics(context_ids, expected), "result": result,
               "total_seconds": perf_counter() - started,
               "judge": {"status": "not_requested", "metrics": {}}}
        if judge is not None:
            row["judge"] = judge.score(case["question"], result, case["reference"])
        rows.append(row)
    scored = [row for row in rows if row["retrieval_metrics"] is not None]
    errors = sum(row["result"]["status"] == "retrieval_error" or row["result"].get("retrieval_diagnostics", {}).get("degraded", False) for row in rows)
    diagnostics = [row["result"].get("retrieval_diagnostics", {}) for row in rows]
    judge_summary = {}
    for name in ("faithfulness", "answer_relevancy"):
        entries = [row["judge"].get("metrics", {}).get(name, {}) for row in rows]
        values = [entry["score"] for entry in entries if entry.get("status") == "complete"]
        judge_summary[name] = {"mean": mean(values) if values else None, "scored_samples": len(values),
                               "failed_samples": sum(entry.get("status") == "failed" for entry in entries)}
    generation_times = [row["result"]["generation_seconds"] for row in rows if "generation_seconds" in row["result"]]
    return {"config": asdict(config), "top_k": top_k, "rows": rows, "scored_cases": len(scored),
            "unresolved_labels": sum(row["label_status"] == "unresolved" for row in rows), "retrieval_errors_or_degraded": errors,
            "hit_at_k": mean(row["retrieval_metrics"]["hit"] for row in scored) if scored else None,
            "source_coverage": mean(row["retrieval_metrics"]["source_coverage"] for row in scored) if scored else None,
            "mrr": mean(row["retrieval_metrics"]["reciprocal_rank"] for row in scored) if scored else None,
            "candidate_coverage": mean(row["candidate_metrics"]["source_coverage"] for row in scored) if scored else None,
            "final_context_coverage": mean(row["context_metrics"]["source_coverage"] for row in scored) if scored else None,
            "mean_branch_seconds": {branch: mean(d.get("timings_seconds", {}).get(branch, 0) for d in diagnostics) for branch in ("vector", "lexical", "reranking")},
            "mean_generation_seconds": mean(generation_times) if generation_times else None,
            "generation_status_counts": dict(Counter(row["result"]["status"] for row in rows)),
            "judge_summary": judge_summary,
            "judge_status_counts": dict(Counter(row["judge"]["status"] for row in rows)),
            "judge_seconds": sum(metric.get("seconds", 0) for row in rows for metric in row["judge"].get("metrics", {}).values()),
            "reranker_settings": next((d["reranker"] for d in diagnostics if "reranker" in d), None)}


def compare(kb, cases, configs, *, split="dev", top_k=1, dataset_path=None, generate=False, client=None, judge=None,
            execution_kind="unverified", reranker=None):
    validate_cases(cases)
    if split not in ("dev", "test") or not 1 <= len(configs) <= 6:
        raise ValueError("Invalid split or comparison size.")
    selected_cases = [row for row in cases if row["split"] == split]
    # Cold loading remains measured and explicitly affects first-query latency; ties use complexity, not timing.
    runs = [run_configuration(kb, selected_cases, config, top_k=top_k, generate=generate, client=client, judge=judge, reranker=reranker)
            for config in configs]
    return {"schema_version": 1, "split": split, "selection_rule": SELECTION_RULE, "execution_kind": execution_kind,
            "dataset_path": str(Path(dataset_path).resolve()) if dataset_path else None,
            "dataset_sha256": file_hash(dataset_path) if dataset_path else hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
            "build_id": kb.manifest["build_id"], "embedding": kb.manifest["embedding"], "top_k": top_k,
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "generation": {"enabled": generate, "model": (client or LLMClient()).model,
                           "temperature": 0.0, "max_output_tokens": 512, "context_bytes": 8000, "input_budget": 8192, "history_bytes": 0},
            "runs": runs}


def select_configuration(report, output_path):
    if report.get("split") != "dev":
        raise ValueError("Configuration selection is restricted to the development split.")
    runs = report["runs"]
    complete = report.get("execution_kind") == "real_models" and runs and all(
        row["source_coverage"] is not None and not row["unresolved_labels"] and not row["retrieval_errors_or_degraded"] for row in runs)
    payload = {key: value for key, value in report.items() if key != "runs"}
    payload["status"] = "selected" if complete else "pending"
    payload["selection_basis"] = "dev retrieval metrics only; not answer quality or RAGAS"
    payload["evidence"] = [{key: value for key, value in run.items() if key != "rows"} for run in runs]
    if complete:
        priority = {"vector": 0, "hybrid": 1, "reranked": 2}
        winner = min(runs, key=lambda row: (-row["source_coverage"], -row["mrr"], priority[row["config"]["strategy"]], json.dumps(row["config"], sort_keys=True)))
        config = dict(winner["config"])
        if config["strategy"] == "reranked" and (winner.get("reranker_settings") or {}).get("resolved_revision"):
            config["reranker_revision"] = winner["reranker_settings"]["resolved_revision"]
        payload["config"] = config
        payload["reranker_settings"] = winner.get("reranker_settings")
    else:
        payload["config"] = asdict(RetrievalConfig())
        payload["reason"] = "Incomplete, degraded, unresolved or unverified measurements; baseline retained pending real comparison."
    payload["heldout_evaluation"] = None
    write_json(output_path, payload)
    return payload


def load_selection(path, kb, *, dataset_path=None):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("status") != "selected":
        raise ValueError("Selected retrieval configuration is unavailable or pending.")
    if payload["build_id"] != kb.manifest["build_id"] or payload["embedding"] != kb.manifest["embedding"]:
        raise ValueError("Selection belongs to another store/model; rerun development comparison.")
    dataset = dataset_path or payload.get("dataset_path")
    if not dataset or file_hash(dataset) != payload["dataset_sha256"]:
        raise ValueError("Evaluation dataset changed; rerun development comparison.")
    if payload["prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest():
        raise ValueError("Generation prompt changed since selection.")
    if payload.get("comparison_report") and file_hash(payload["comparison_report"]) != payload["comparison_sha256"]:
        raise ValueError("Development comparison evidence changed.")
    return RetrievalConfig(**payload["config"]), payload
