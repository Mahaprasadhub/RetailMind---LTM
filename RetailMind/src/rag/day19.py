"""Grounded Q&A CLI; python -m src.rag.day19 --help."""
import argparse
import html
import json
from pathlib import Path
from uuid import uuid4

from src.assistant.conversation_manager import ConversationManager
from src.assistant.llm_client import LLMClient
from src.assistant.support_chatbot import SupportChatbot
from src.multimodal.catalog import write_json
from src.multimodal.review import render_response
from .corpus import PROJECT_ROOT
from .grounded_qa import GroundedQA
from .qa_evaluation import evaluate_qa

OUTPUT = PROJECT_ROOT / "outputs/day19"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Day 19: cited RAG support answers over the Day 18 store")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("--question", required=True)
    ask.add_argument("--mode", choices=["rag", "retrieval_only", "legacy"], default="rag")
    ask.add_argument("--source-type", choices=["product", "policy", "faq"])
    ask.add_argument("--product-id")
    ask.add_argument("--session", default="day19")
    ask.add_argument("--speak", action="store_true")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--questions", default=str(PROJECT_ROOT / "data/knowledge_base/day19_questions.json"))
    evaluation.add_argument("--retrieval-only", action="store_true")
    for command in (ask, evaluation):
        command.add_argument("--index-dir", default=str(PROJECT_ROOT / "outputs/day18/knowledge_base"))
        command.add_argument("--top-k", type=int, default=3)
        command.add_argument("--local-files-only", action="store_true")
        command.add_argument("--device", choices=["cpu", "cuda"])
        command.add_argument("--context-bytes", type=int, default=8000)
        command.add_argument("--input-budget", type=int, default=8192)
        command.add_argument("--max-output-tokens", type=int, default=512)
        command.add_argument("--timeout", type=float, default=30)
        command.add_argument("--retrieval-strategy", choices=["vector", "hybrid", "reranked"],
                             help="Optional Day 20 retrieval; omission preserves the original Day 19 baseline")
        command.add_argument("--output-dir", default=str(OUTPUT / "reports"))
    args = parser.parse_args(argv)
    try:
        client = LLMClient(timeout=args.timeout)
        retrieval_strategy = None
        if args.retrieval_strategy:
            from .advanced_retrieval import AdvancedRetriever, RetrievalConfig
            retrieval_strategy = AdvancedRetriever(RetrievalConfig(strategy=args.retrieval_strategy,
                vector_candidates=max(10, args.top_k)), device=args.device, local_files_only=args.local_files_only)
        assistant = GroundedQA(index_dir=args.index_dir, llm_client=client, device=args.device,
            local_files_only=args.local_files_only, context_bytes=args.context_bytes,
            input_budget=args.input_budget, max_output_tokens=args.max_output_tokens, retrieval_strategy=retrieval_strategy)
        if args.command == "ask":
            tts = None
            if args.speak:
                from src.assistant.tts import TTSService
                tts = TTSService(device=args.device, local_files_only=args.local_files_only)
            bot = SupportChatbot(rag_assistant=assistant, llm_client=client, tts_service=tts,
                conversation_manager=ConversationManager(session_id=args.session))
            filters = {key: value for key, value in (("source_type", args.source_type), ("product_id", args.product_id)) if value is not None}
            result = bot.answer_question(args.question, mode=args.mode, top_k=args.top_k, filters=filters,
                speak=args.speak, audio_output_dir=OUTPUT / "audio")
            print(json.dumps({**result, "review_page": render_response(result, args.output_dir)}, indent=2))
            if result["status"] in ("retrieval_error", "generation_error", "configuration_error"):
                return 1
        else:
            cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
            result = evaluate_qa(assistant, cases, retrieval_only=args.retrieval_only, top_k=args.top_k)
            root = Path(args.output_dir).resolve() / uuid4().hex
            root.mkdir(parents=True)
            write_json(root / "evaluation.json", result)
            links = []
            for row in result["cases"]:
                page = Path(render_response(row["result"], root))
                links.append(f'<li><a href="{page.relative_to(root).as_posix()}">{html.escape(row["question"])}</a> · {html.escape(row["result"]["status"])}</li>')
            summary = {key: value for key, value in result.items() if key != "cases"}
            (root / "review.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 19 evaluation</title><h1>Grounded Q&A evaluation</h1><p>Semantic answer support requires manual review.</p><pre>' + html.escape(json.dumps(summary, indent=2)) + '</pre><ul>' + ''.join(links) + '</ul><a href="evaluation.json" download>Download evaluation JSON</a></html>', encoding="utf-8")
            print(json.dumps({**summary, "review_page": str(root / "review.html")}, indent=2))
            if any(status in result["statuses"] for status in ("retrieval_error", "generation_error", "configuration_error")):
                return 1
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Day 19 failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
