"""Small transparent retrieval evaluation; out-of-corpus queries are never hit labels."""
from pathlib import Path

from .corpus import bounded_int


def evaluate(knowledge_base, cases, *, top_k=1):
    bounded_int(top_k, "top_k", 1, 100)
    if not isinstance(cases, list) or not 1 <= len(cases) <= 100:
        raise ValueError("Evaluation requires 1–100 query cases.")
    results, hits, labeled, unresolved, outside = [], 0, 0, 0, 0
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("query"), str):
            raise ValueError("Each evaluation case must contain a query string.")
        expected = case.get("expected", {})
        if not isinstance(expected, dict) or set(expected) - {"source_name", "source_type", "product_id", "contains"}:
            raise ValueError("Invalid evaluation expected-source selector.")
        if any(not isinstance(value, str) or not value for value in expected.values()):
            raise ValueError("Evaluation selector values must be nonempty strings.")
        is_outside = case.get("out_of_corpus", False)
        if type(is_outside) is not bool or (not is_outside and not expected) or (is_outside and expected):
            raise ValueError("Use expected selectors for labeled queries, or out_of_corpus=true without selectors.")
        relevant = []
        for chunk in knowledge_base.chunks:
            metadata = chunk["metadata"]
            if expected and all(
                (Path(metadata["source_path"]).name == value if key == "source_name" else
                 value.lower() in chunk["text"].lower() if key == "contains" else metadata.get(key) == value)
                for key, value in expected.items()
            ):
                relevant.append(chunk)
        retrieved = knowledge_base.search(case["query"], top_k=top_k)
        relevant_ids = {chunk["metadata"]["chunk_id"] for chunk in relevant}
        hit = None
        if is_outside:
            outside += 1
            status = "out_of_corpus: neighbors do not establish answerability"
        elif not relevant:
            unresolved += 1
            status = "unresolved labels: expected content not present; excluded from metric"
        else:
            labeled += 1
            hit = any(row["chunk_id"] in relevant_ids for row in retrieved)
            hits += int(hit)
            status = "labeled"
        results.append({"query": case["query"], "expected": expected, "status": status, "hit": hit,
                        "expected_chunk_ids": sorted(relevant_ids),
                        "expected_document_ids": sorted({chunk["metadata"]["document_id"] for chunk in relevant}),
                        "results": retrieved})
    return {"build_id": knowledge_base.manifest["build_id"], "top_k": top_k,
            "metric": f"hit@{top_k}: fraction of resolved labeled queries retrieving at least one labeled relevant chunk",
            "hit_at_k": hits / labeled if labeled else None, "hits": hits, "labeled_queries": labeled,
            "unresolved_queries": unresolved, "out_of_corpus_queries": outside, "queries": results,
            "notice": "Tiny source-grounded diagnostic set; not production accuracy. No universal rejection threshold is inferred."}
