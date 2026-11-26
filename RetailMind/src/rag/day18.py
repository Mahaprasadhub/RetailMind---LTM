"""Run with python -m src.rag.day18 --help."""
import argparse
import json
from pathlib import Path

from .corpus import DEFAULT_OUTPUT, PROJECT_ROOT, collect_corpus
from .embeddings import DEFAULT_MODEL, SentenceEmbeddings
from .evaluation import evaluate
from .review import render_results
from .store import KnowledgeBase, build_knowledge_base


def main(argv=None):
    parser = argparse.ArgumentParser(description="Day 18: persistent semantic product/policy knowledge base")
    commands = parser.add_subparsers(dest="command", required=True)
    corpus = commands.add_parser("corpus", help="Inspect source documents/skips without loading an embedding model")
    build = commands.add_parser("build", help="Full rebuild into a new immutable FAISS + JSON generation")
    for command in (corpus, build):
        command.add_argument("--products", nargs="*", help="JSON/CSV products; pass with no values to exclude products")
        command.add_argument("--documents", nargs="*", help="Text/Markdown/FAQ JSON; no values excludes policies")
        command.add_argument("--product-limit", type=int, default=100)
    build.add_argument("--chunk-size", type=int, default=180, help="Content tokens according to the model tokenizer")
    build.add_argument("--overlap", type=int, default=30, help="Target overlap in tokenizer tokens")
    build.add_argument("--batch-size", type=int, default=16)
    build.add_argument("--model-id", default=DEFAULT_MODEL)
    build.add_argument("--revision", default="main")
    inspect = commands.add_parser("inspect", help="Verify store/source checksums without loading a model")
    query = commands.add_parser("query", help="Retrieve passages with provenance; no answer generation")
    query.add_argument("--text", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--source-type", choices=["product", "policy", "faq"])
    query.add_argument("--product-id")
    evaluation = commands.add_parser("evaluate", help="Run the small source-grounded diagnostic query set")
    evaluation.add_argument("--queries", default=str(PROJECT_ROOT / "data/knowledge_base/day18_queries.json"))
    evaluation.add_argument("--top-k", type=int, default=1)
    for command in (build, inspect, query, evaluation):
        command.add_argument("--index-dir", default=str(DEFAULT_OUTPUT / "knowledge_base"))
    for command in (build, query, evaluation):
        command.add_argument("--device", choices=["cpu", "cuda"])
        command.add_argument("--local-files-only", action="store_true")
    for command in (query, evaluation):
        command.add_argument("--output-dir", default=str(DEFAULT_OUTPUT / "reports"))
    args = parser.parse_args(argv)
    try:
        if args.command == "corpus":
            docs, report = collect_corpus(args.products, args.documents, product_limit=args.product_limit)
            print(json.dumps({"report": report, "documents": [{"text": d.page_content, "metadata": d.metadata} for d in docs]}, indent=2))
            if report["failed_sources"] or not docs:
                parser.exit(1, "No complete usable corpus; inspect the skipped-source report.\n")
        elif args.command == "build":
            embedder = SentenceEmbeddings(args.model_id, revision=args.revision, device=args.device,
                local_files_only=args.local_files_only, batch_size=args.batch_size)
            manifest = build_knowledge_base(args.index_dir, product_sources=args.products,
                document_sources=args.documents, product_limit=args.product_limit,
                chunk_size=args.chunk_size, overlap=args.overlap, batch_size=args.batch_size, embedder=embedder)
            print(json.dumps({"build_id": manifest["build_id"], "index_dir": str(Path(args.index_dir).resolve()),
                              "statistics": manifest["statistics"], "skipped": manifest["corpus"]["skipped"]}, indent=2))
        else:
            kb = KnowledgeBase(args.index_dir, device=getattr(args, "device", None),
                               local_files_only=getattr(args, "local_files_only", False))
            if args.command == "inspect":
                print(json.dumps(kb.manifest, indent=2))
            else:
                if args.command == "query":
                    filters = {key: value for key, value in (("source_type", args.source_type), ("product_id", args.product_id)) if value is not None}
                    results = kb.search(args.text, top_k=args.top_k, filters=filters)
                    payload = {"query": args.text, "build_id": kb.manifest["build_id"], "requested_top_k": args.top_k,
                               "returned_count": len(results), "filters": filters, "results": results,
                               "score_notice": kb.manifest["metric"] + "; not calibrated confidence"}
                else:
                    cases = json.loads(Path(args.queries).read_text(encoding="utf-8"))
                    payload = evaluate(kb, cases, top_k=args.top_k)
                page = render_results(payload, args.output_dir)
                print(json.dumps({**payload, "review_page": page}, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f"Day 18 {args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
