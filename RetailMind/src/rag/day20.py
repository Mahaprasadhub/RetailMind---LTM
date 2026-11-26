"""Day 20 CLI: inspect strategies, compare dev, freeze config, then test it once."""
from __future__ import annotations

import argparse
import html
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from src.assistant.conversation_manager import ConversationManager
from src.assistant.llm_client import LLMClient
from src.assistant.support_chatbot import SupportChatbot
from src.multimodal.catalog import write_json, file_hash
from src.multimodal.review import render_response
from .advanced_retrieval import AdvancedRetriever, RetrievalConfig
from .corpus import PROJECT_ROOT
from .experiments import compare, load_selection, select_configuration
from .grounded_qa import GroundedQA
from .store import KnowledgeBase

OUTPUT = PROJECT_ROOT / "outputs/day20"
DATASET = PROJECT_ROOT / "data/knowledge_base/day20_qa.json"


def save_report(report, output_dir):
    root = Path(output_dir).resolve() / uuid4().hex
    root.mkdir(parents=True)
    write_json(root / "comparison.json", report)
    summaries, links = [], []
    for run in report["runs"]:
        strategy = run["config"]["strategy"]
        summaries.append({key: value for key, value in run.items() if key != "rows"})
        for row in run["rows"]:
            page = Path(render_response(row["result"], root))
            links.append(f'<li>{html.escape(strategy)} · <a href="{page.relative_to(root).as_posix()}">{html.escape(row["id"])}</a> · {html.escape(row["result"]["status"])}</li>')
    (root / "review.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 20 comparison</title><style>body{font:16px system-ui;margin:32px}pre{white-space:pre-wrap}</style><h1>Day 20 retrieval comparison</h1><p>Retrieval scores do not establish answer quality or production readiness. RAGAS metrics require explicit judge execution.</p><pre>' + html.escape(json.dumps(summaries, indent=2)) + '</pre><ul>' + ''.join(links) + '</ul><a href="comparison.json" download>Download full evidence JSON</a></html>', encoding="utf-8")
    return root


def heldout(config_path, kb, cases, dataset_path, output_dir, *, generate=False, client=None, judge=None, reranker=None):
    config, payload = load_selection(config_path, kb, dataset_path=dataset_path)
    if payload.get("heldout_evaluation") is not None:
        raise ValueError("This frozen selection already admitted a held-out evaluation. Do not retune on test results.")
    if generate != payload["generation"]["enabled"]:
        raise ValueError("Held-out generation mode must match the frozen development experiment.")
    if generate and (client or LLMClient()).model != payload["generation"]["model"]:
        raise ValueError("Held-out generation model must match the frozen development model.")
    # Mark admission before execution so a crash does not silently admit repeated test peeking.
    payload["heldout_evaluation"] = {"status": "running"}
    write_json(config_path, payload)
    try:
        report = compare(kb, cases, [config], split="test", top_k=payload["top_k"], dataset_path=dataset_path,
                         generate=generate, client=client, judge=judge, execution_kind="real_models", reranker=reranker)
        root = save_report(report, output_dir)
        payload["heldout_evaluation"] = {"status": "complete", "report": str(root / "comparison.json"),
                                          "sha256": file_hash(root / "comparison.json")}
        write_json(config_path, payload)
        return report, root
    except Exception:
        payload["heldout_evaluation"] = {"status": "failed", "reason": "Evaluation failed after admission; no automatic repeat."}
        write_json(config_path, payload)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="Day 20: hybrid retrieval, cross-encoder reranking and measured evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("--question", required=True)
    ask.add_argument("--strategy", choices=["vector", "hybrid", "reranked"], default="vector")
    ask.add_argument("--config", help="Frozen selected configuration, validated against its store/dataset")
    ask.add_argument("--generate", action="store_true", help="Explicitly call the configured generation API; default is retrieval-only")
    ask.add_argument("--speak", action="store_true")
    ask.add_argument("--session", default="day20")
    ask.add_argument("--source-type", choices=["product", "policy", "faq"])
    ask.add_argument("--product-id")
    comparison = commands.add_parser("compare", help="Compare three fixed strategies on dev and persist selection")
    comparison.add_argument("--selection", default=str(OUTPUT / "selected_config.json"))
    test = commands.add_parser("heldout", help="Evaluate a frozen configuration once on the test split")
    test.add_argument("--config", default=str(OUTPUT / "selected_config.json"))
    for command in (comparison, test):
        command.add_argument("--dataset", default=str(DATASET))
        command.add_argument("--generate", action="store_true")
        command.add_argument("--judge", action="store_true", help="Explicitly enable real RAGAS judge calls, which may incur API cost")
        command.add_argument("--judge-model")
        command.add_argument("--judge-limit", type=int, default=5)
    for command in (ask, comparison, test):
        command.add_argument("--index-dir", default=str(PROJECT_ROOT / "outputs/day18/knowledge_base"))
        command.add_argument("--output-dir", default=str(OUTPUT / "reports"))
        command.add_argument("--local-files-only", action="store_true")
        command.add_argument("--device", choices=["cpu", "cuda"])
    for command in (ask, comparison):
        command.add_argument("--top-k", type=int, help="Defaults to 3 for ask, 1 for dev comparison; frozen config retains its evaluated value")
        command.add_argument("--vector-candidates", type=int, default=10)
        command.add_argument("--lexical-candidates", type=int, default=10)
        command.add_argument("--max-candidates", type=int, default=30)
        command.add_argument("--rrf-k", type=int, default=60)
        command.add_argument("--vector-weight", type=float, default=0.5)
        command.add_argument("--allow-degraded", action="store_true")
        command.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args(argv)
    try:
        kb = KnowledgeBase(args.index_dir, device=args.device, local_files_only=args.local_files_only)
        client = LLMClient()
        judge = None
        if getattr(args, "judge", False):
            if not args.generate:
                raise ValueError("--judge requires explicit --generate; retrieval-only output cannot be judged as answers.")
            from .ragas_judge import RagasJudge
            judge = RagasJudge(LLMClient(model=args.judge_model or client.model), kb.embedder, max_samples=args.judge_limit)
        if args.command in ("ask", "compare"):
            config = RetrievalConfig(strategy=getattr(args, "strategy", "vector"), vector_candidates=args.vector_candidates,
                lexical_candidates=args.lexical_candidates, max_candidates=args.max_candidates, rrf_k=args.rrf_k,
                vector_weight=args.vector_weight, allow_degraded=args.allow_degraded, reranker_model=args.reranker_model)
        if args.command == "ask":
            top_k = args.top_k if args.top_k is not None else 3
            if args.config:
                config, selection = load_selection(args.config, kb)
                top_k = args.top_k if args.top_k is not None else selection["top_k"]
            strategy = AdvancedRetriever(config, device=args.device, local_files_only=args.local_files_only)
            qa = GroundedQA(knowledge_base=kb, llm_client=client, retrieval_strategy=strategy)
            tts = None
            if args.speak:
                from src.assistant.tts import TTSService
                tts = TTSService(device=args.device, local_files_only=args.local_files_only)
            bot = SupportChatbot(rag_assistant=qa, llm_client=client, tts_service=tts,
                                 conversation_manager=ConversationManager(session_id=args.session))
            filters = {key: value for key, value in (("source_type", args.source_type), ("product_id", args.product_id)) if value is not None}
            result = bot.answer_question(args.question, mode="rag" if args.generate else "retrieval_only", top_k=top_k,
                                         filters=filters, speak=args.speak, audio_output_dir=OUTPUT / "audio")
            print(json.dumps({"status": result["status"], "answer": result["answer"],
                "strategy": config.strategy, "diagnostics": result.get("retrieval_diagnostics"),
                "review_page": render_response(result, args.output_dir)}, indent=2))
            return 1 if result["status"].endswith("error") else 0
        cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        # Explicit runtime arguments shared by each real reranker, without serializing device/cache into tuning params.
        from .advanced_retrieval import CrossEncoderReranker
        if args.command == "compare":
            configs = [replace(config, strategy=strategy) for strategy in ("vector", "hybrid", "reranked")]
            reranker = CrossEncoderReranker(configs[-1], device=args.device, local_files_only=args.local_files_only)
            report = compare(kb, cases, configs, top_k=args.top_k if args.top_k is not None else 1, dataset_path=args.dataset,
                generate=args.generate, client=client, judge=judge, execution_kind="real_models", reranker=reranker)
            root = save_report(report, args.output_dir)
            selection = select_configuration(report, args.selection)
            selection["comparison_report"] = str(root / "comparison.json")
            selection["comparison_sha256"] = file_hash(root / "comparison.json")
            write_json(args.selection, selection)
            summary = [{key: value for key, value in run.items() if key not in ("rows", "reranker_settings")} for run in report["runs"]]
            print(json.dumps({"selection_status": selection["status"], "selected_strategy": selection["config"]["strategy"],
                              "selection_file": str(Path(args.selection).resolve()), "runs": summary, "review_page": str(root / "review.html")}, indent=2))
            return 0 if selection["status"] == "selected" else 1
        config, _ = load_selection(args.config, kb, dataset_path=args.dataset)
        reranker = CrossEncoderReranker(config, device=args.device, local_files_only=args.local_files_only)
        report, root = heldout(args.config, kb, cases, args.dataset, args.output_dir, generate=args.generate,
                              client=client, judge=judge, reranker=reranker)
        print(json.dumps({"runs": [{key: value for key, value in run.items() if key != "rows"} for run in report["runs"]],
                          "review_page": str(root / "review.html")}, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f"Day 20 failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
