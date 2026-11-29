"""CLI for explicit data preparation, offline lookups and real function-calling support."""
import argparse
import json
from pathlib import Path

from src.assistant.conversation_manager import ConversationManager
from src.assistant.llm_client import LLMClient
from src.assistant.support_chatbot import SupportChatbot
from src.multimodal.catalog import write_json
from src.rag.corpus import PROJECT_ROOT
from src.rag.grounded_qa import GroundedQA
from .transactions import prepare_transactions, load_prepared
from .lookups import LookupService
from .support_agent import SupportToolAgent, AgentLimits
from .tools import build_tools
from .review import render_agent_response

OUTPUT = PROJECT_ROOT / "outputs/day21"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Day 21: one bounded read-only support agent")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--source", required=True)
        command.add_argument("--sheets", nargs="+")
        command.add_argument("--limit", type=int, default=10000 if name == "prepare" else 10)
        command.add_argument("--currency")
        command.add_argument("--label", default="user_supplied")
        if name == "prepare":
            command.add_argument("--output", default=str(OUTPUT / "transactions.json"))
    tools = commands.add_parser("tools")
    order = commands.add_parser("order")
    order.add_argument("--invoice-id", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--stock-code", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("--question", required=True)
    ask.add_argument("--mode", choices=["agent", "rag", "retrieval_only"], default="agent")
    ask.add_argument("--session", default="day21")
    ask.add_argument("--rounds", type=int, default=4)
    ask.add_argument("--tool-calls", type=int, default=6)
    ask.add_argument("--speak", action="store_true")
    for command in (tools, order, inventory, ask):
        command.add_argument("--prepared", default=str(OUTPUT / "transactions.json"))
        command.add_argument("--inventory-snapshot")
        command.add_argument("--order-snapshot")
        command.add_argument("--customer-scope", help="Host-provided filtering for local testing; not customer authentication")
        command.add_argument("--max-lines", type=int, default=20)
        command.add_argument("--output-dir", default=str(OUTPUT / "reports"))
    ask.add_argument("--index-dir", default=str(PROJECT_ROOT / "outputs/day18/knowledge_base"))
    ask.add_argument("--local-files-only", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Mocked fixture scenarios; never live tool-selection accuracy")
    evaluate.add_argument("--scenarios", default=str(PROJECT_ROOT / "data/agents/day21_scenarios.json"))
    evaluate.add_argument("--output-dir", default=str(OUTPUT / "evaluation"))
    demo = commands.add_parser("demo", help="Clearly labeled synthetic data and scripted function-call demonstration")
    demo.add_argument("--output-dir", default=str(OUTPUT / "demo"))
    args = parser.parse_args(argv)
    try:
        if args.command in ("inspect", "prepare"):
            prepared = prepare_transactions(args.source, sheets=args.sheets, limit=args.limit, currency=args.currency,
                label=args.label, output=args.output if args.command == "prepare" else None)
            print(json.dumps({"source": prepared["source"], "scope": prepared["scope"], "report": prepared["report"],
                              "prepared_file": getattr(args, "output", None)}, indent=2))
            return 0 if prepared["transactions"] else 1
        if args.command in ("demo", "evaluate"):
            from .scenarios import ScriptedClient, FixtureRag, create_fixture, evaluate_scenarios
            if args.command == "evaluate":
                cases = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
                result = evaluate_scenarios(cases, Path(args.output_dir) / "fixtures")
                destination = Path(args.output_dir) / "evaluation.json"
                write_json(destination, result)
                print(json.dumps({"execution": result["execution"], "passed": result["passed"], "scenario_count": result["scenario_count"], "report": str(destination.resolve())}, indent=2))
                return 0 if result["passed"] == result["scenario_count"] else 1
            prepared = create_fixture(args.output_dir)
            turns = [{"tool_calls": [{"id": "demo-order", "name": "lookup_order", "arguments": {"invoice_id": "D1001"}},
                                      {"id": "demo-stock", "name": "lookup_inventory", "arguments": {"stock_code": "SYN-A"}}]},
                     {"content": json.dumps({"status": "answered", "answer": "Recorded results [T1] [T2]."})}]
            agent = SupportToolAgent(LookupService(prepared), FixtureRag(), llm_client=ScriptedClient(turns), execution_label="mocked_demo")
            result = agent.answer("Look up invoice D1001 and inventory for SYN-A.")
        else:
            prepared = load_prepared(args.prepared) if Path(args.prepared).is_file() else None
            if prepared is None and args.prepared != str(OUTPUT / "transactions.json"):
                raise FileNotFoundError("Explicit prepared data path does not exist; run prepare first.")
            lookups = LookupService(prepared, inventory_path=args.inventory_snapshot, order_status_path=args.order_snapshot,
                                    customer_scope=args.customer_scope, max_lines=args.max_lines)
            client = LLMClient()
            rag = GroundedQA(index_dir=getattr(args, "index_dir", None), llm_client=client,
                             local_files_only=getattr(args, "local_files_only", False))
            if args.command == "tools":
                _, schemas = build_tools(lookups, rag)
                print(json.dumps({"execution": "tool_schema_inspection_only", "tools": schemas}, indent=2))
                return 0
            if args.command in ("order", "inventory"):
                name = "lookup_order" if args.command == "order" else "lookup_inventory"
                arguments = {"invoice_id": args.invoice_id} if args.command == "order" else {"stock_code": args.stock_code}
                observation = getattr(lookups, name)(**arguments)
                result = {"question": f"Direct {name} inspection", "status": observation["status"], "mode": "offline_lookup",
                          "execution": "direct_lookup_service_not_llm_tool_calling", "answer": "Recorded lookup result; inspect the evidence trace.",
                          "tool_trace": [{"label": "[T1]", "tool": name, "arguments": arguments, "result": observation}]}
            else:
                agent = SupportToolAgent(lookups, rag, llm_client=client, limits=AgentLimits(rounds=args.rounds, tool_calls=args.tool_calls))
                tts = None
                if args.speak:
                    from src.assistant.tts import TTSService
                    tts = TTSService(local_files_only=args.local_files_only)
                bot = SupportChatbot(llm_client=client, rag_assistant=rag, tool_agent=agent, lookup_service=lookups,
                    tts_service=tts, conversation_manager=ConversationManager(session_id=args.session))
                result = bot.answer_question(args.question, mode=args.mode, speak=args.speak, audio_output_dir=OUTPUT / "audio")
        page = render_agent_response(result, args.output_dir)
        print(json.dumps({**result, "review_page": page}, indent=2))
        return 1 if result["status"] in ("configuration_error", "model_error", "tool_error", "invalid_response", "invalid_tool_call", "data_unavailable", "access_denied", "limit_reached") else 0
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f"Day 21 failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
