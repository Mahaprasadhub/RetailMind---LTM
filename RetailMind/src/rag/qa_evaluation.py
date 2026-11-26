"""Separate retrieval, structural completion checks and abstention; no semantic grading claim."""
from collections import Counter


def source_matches(passage, selector):
    return all(value.lower() in passage["text"].lower() if key == "contains" else passage["metadata"].get(key) == value
               for key, value in selector.items())


def evaluate_qa(assistant, cases, *, retrieval_only=False, top_k=3):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 50:
        raise ValueError("Q&A evaluation requires 1–50 cases.")
    rows, labeled, covered, resolved = [], 0, 0, 0
    for case in cases:
        if not isinstance(case, dict) or case.get("expected_answerability") not in ("answerable", "insufficient_evidence", "conflicting"):
            raise ValueError("Invalid Q&A answerability label.")
        selectors = case.get("expected_sources", [])
        if not isinstance(selectors, list) or any(not isinstance(s, dict) or not s or set(s) - {"product_id", "source_type", "contains"}
            or any(not isinstance(v, str) or not v for v in s.values()) for s in selectors):
            raise ValueError("Invalid expected-source selectors.")
        result = assistant.answer(case["question"], top_k=top_k, filters=case.get("filters"), retrieval_only=retrieval_only)
        expected_ids = []
        kb = assistant.knowledge_base
        chunks = getattr(kb, "chunks", []) if kb is not None else []
        for selector in selectors:
            expected_ids.append([chunk["metadata"]["chunk_id"] for chunk in chunks if source_matches(chunk, selector)])
        coverage = None
        if selectors:
            labeled += 1
            if all(expected_ids):
                resolved += 1
                actual_ids = {p["chunk_id"] for p in result["retrieved_passages"]}
                coverage = all(bool(actual_ids.intersection(ids)) for ids in expected_ids)
                covered += int(coverage)
        rows.append({"id": case.get("id"), "question": case["question"],
                     "expected_answerability": case["expected_answerability"], "expected_sources": selectors,
                     "expected_chunk_ids_by_selector": expected_ids, "all_expected_sources_retrieved": coverage,
                     "semantic_answer_support": "manual_review_required", "result": result})
    received = [r for r in rows if r["result"].get("completion_received")]
    valid = [r for r in received if r["result"].get("citation_validation") == "label_validity_only"]
    abstention_cases = [r for r in rows if not retrieval_only and r["expected_answerability"] == "insufficient_evidence"
                        and r["result"]["status"] in ("answered", "insufficient_evidence")]
    return {"mode": "retrieval_only" if retrieval_only else "rag", "cases": rows,
            "statuses": dict(Counter(r["result"]["status"] for r in rows)),
            "retrieval_source_coverage": covered / resolved if resolved else None,
            "retrieval_metric_definition": "Fraction of resolved source-labeled cases retrieving every expected source selector at top-k.",
            "source_labeled_cases": labeled, "resolved_source_labels": resolved,
            "structured_completion_validation_rate": len(valid) / len(received) if received else None,
            "structured_metric_definition": "Schema and citation-label checks passing among received completions; not factual groundedness.",
            "abstention_rate_on_labeled_gaps": sum(r["result"]["status"] == "insufficient_evidence" for r in abstention_cases) / len(abstention_cases) if abstention_cases else None,
            "abstention_evaluable_cases": len(abstention_cases), "semantic_answer_support": "not_automatically_measured",
            "notice": "Configuration/API/retrieval failures are not successful abstentions. Conflict handling and factual support require manual review."}
