"""python -m src.multimodal.day17 --help"""
import argparse
import json
from pathlib import Path

from .catalog import DEFAULT_OUTPUT, PROJECT_ROOT, prepare_catalog
from .clip_encoder import CLIPEncoder, DEFAULT_CLIP_MODEL
from .review import render_response
from .search import ProductSearch, build_index


def main(argv=None):
    parser = argparse.ArgumentParser(description="Day 17: optional voice support and local CLIP product search")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Validate catalog images/text; report every skipped row")
    prepare.add_argument("--metadata", default=str(PROJECT_ROOT / "data/fashion-product-images-small/styles.csv"))
    prepare.add_argument("--image-dir")
    prepare.add_argument("--limit", type=int, default=100)
    prepare.add_argument("--output", default=str(DEFAULT_OUTPUT / "catalog.json"))
    build = commands.add_parser("build", help="Embed prepared products and persist a local NumPy index")
    build.add_argument("--catalog", default=str(DEFAULT_OUTPUT / "catalog.json"))
    build.add_argument("--index-dir", default=str(DEFAULT_OUTPUT / "index"))
    build.add_argument("--model-id", default=DEFAULT_CLIP_MODEL)
    build.add_argument("--revision", default="main")
    build.add_argument("--batch-size", type=int, default=8)
    inspect = commands.add_parser("inspect", help="Validate index and source freshness without loading CLIP")
    inspect.add_argument("--index-dir", default=str(DEFAULT_OUTPUT / "index"))
    search = commands.add_parser("search", help="Find catalog matches and optionally speak their names")
    search.add_argument("--index-dir", default=str(DEFAULT_OUTPUT / "index"))
    query = search.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--image-weight", type=float, default=1.0,
                        help="For text queries: image cosine weight; remaining weight uses description cosine")
    support = commands.add_parser("support", help="Ask the existing grounded support assistant")
    support.add_argument("--question", required=True)
    support.add_argument("--use-llm", action="store_true", help="Use the existing optional LLM configuration")
    support.add_argument("--mode", choices=["rag", "retrieval_only", "legacy"], default="rag")
    for command in (build, search, support):
        command.add_argument("--device", choices=["cpu", "cuda"])
        command.add_argument("--local-files-only", action="store_true", help="Use cached models only")
    for command in (search, support):
        command.add_argument("--speak", action="store_true")
        command.add_argument("--tts-model", default="facebook/mms-tts-eng")
        command.add_argument("--tts-revision", default="main")
        command.add_argument("--session", default="day17")
        command.add_argument("--output-dir", default=str(DEFAULT_OUTPUT / "reports"))
        command.add_argument("--audio-dir", default=str(DEFAULT_OUTPUT / "audio"))
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_catalog(args.metadata, image_dir=args.image_dir, limit=args.limit, output_path=args.output)
            print(json.dumps({"catalog": str(Path(args.output).resolve()), "valid": len(result["products"]),
                              "scanned": result["scanned"], "skipped": result["skipped"],
                              "subset_limit_reached": result["subset_limit_reached"]}, indent=2))
            if not result["products"]:
                parser.exit(1, "No usable catalog products. Review skipped records in the prepared catalog.\n")
        elif args.command == "build":
            catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
            encoder = CLIPEncoder(args.model_id, revision=args.revision, device=args.device,
                                   local_files_only=args.local_files_only)
            result = build_index(catalog, args.index_dir, encoder=encoder, batch_size=args.batch_size)
            print(json.dumps({"index_dir": str(Path(args.index_dir).resolve()),
                              "products": result["product_count"], "dimension": result["embedding_dimension"]}, indent=2))
        elif args.command == "inspect":
            index = ProductSearch(args.index_dir)
            print(json.dumps({"products": len(index.products), "dimension": index.metadata["embedding_dimension"],
                              "embedding_settings": index.metadata["embedding_settings"], "status": "valid"}, indent=2))
        else:
            from src.assistant.conversation_manager import ConversationManager
            from src.assistant.support_chatbot import SupportChatbot
            from src.assistant.tts import TTSService
            tts = TTSService(args.tts_model, revision=args.tts_revision, device=args.device,
                              local_files_only=args.local_files_only) if args.speak else None
            index = ProductSearch(args.index_dir, device=args.device, local_files_only=args.local_files_only) if args.command == "search" else None
            rag = None
            if args.command == "support" and args.mode != "legacy":
                from src.rag.grounded_qa import GroundedQA
                rag = GroundedQA(device=args.device, local_files_only=args.local_files_only)
            bot = SupportChatbot(conversation_manager=ConversationManager(session_id=args.session),
                                  tts_service=tts, product_search=index, rag_assistant=rag)
            if args.command == "support":
                result = bot.answer_question(args.question, use_llm=args.use_llm, speak=args.speak,
                                               audio_output_dir=args.audio_dir, mode=args.mode)
            else:
                result = bot.search_products(text=args.text, image=args.image, top_k=args.top_k,
                                              image_weight=args.image_weight, speak=args.speak,
                                              audio_output_dir=args.audio_dir)
            page = render_response(result, args.output_dir)
            print(json.dumps({**result, "review_page": page}, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(1, f"Day 17 {args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
