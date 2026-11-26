"""Human-readable passage inspection without generating assistant answers."""
import html
from pathlib import Path
from uuid import uuid4

from src.multimodal.catalog import write_json
from .corpus import DEFAULT_OUTPUT


def render_results(payload, output_dir=None):
    root = Path(output_dir or DEFAULT_OUTPUT / "reports").resolve() / uuid4().hex
    root.mkdir(parents=True)
    write_json(root / "results.json", payload)
    escape = lambda value: html.escape(str(value), quote=True)
    cases = payload.get("queries", [{"query": payload.get("query"), "results": payload.get("results", [])}])
    sections = []
    for case in cases:
        cards = []
        for result in case["results"]:
            metadata = result["metadata"]
            cards.append(f'<article><h3>Rank {result["rank"]} · cosine {result["score"]:.4f}</h3>'
                         f'<p>{escape(metadata["source_type"])} · {escape(metadata["source_path"])}</p>'
                         f'<p>Product: {escape(metadata.get("product_id", "—"))} · Section: {escape(metadata.get("section", "—"))}</p>'
                         f'<pre>{escape(result["text"])}</pre><small>Chunk: {escape(result["chunk_id"])}</small></article>')
        sections.append(f'<section><h2>{escape(case["query"])}</h2><p>{escape(case.get("status", ""))}</p>'
                        + ("".join(cards) or "<p>No matching chunks for this filter.</p>") + "</section>")
    metric = f'<p>{escape(payload["metric"])}: {escape(payload["hit_at_k"])}</p>' if "metric" in payload else ""
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RetailMind semantic knowledge search</title><style>body{font:16px system-ui;margin:32px;background:#f5f7fb;color:#17233b}article{background:white;border-radius:12px;padding:20px;margin:16px 0}pre{white-space:pre-wrap;font:inherit}small{overflow-wrap:anywhere}a{color:#174cad}</style>
<h1>RetailMind · Knowledge-base passages</h1><p>Retrieval only. Higher cosine similarity ranks first; scores are not probabilities or proof that a query is answerable.</p>'''
    page += metric + "".join(sections) + '<p><a href="results.json" download>Download retrieval JSON</a></p></html>'
    (root / "review.html").write_text(page, encoding="utf-8")
    return str(root / "review.html")
