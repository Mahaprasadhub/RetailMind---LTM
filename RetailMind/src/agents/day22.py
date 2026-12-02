"""Day 22 graph inspection, live requests and explicitly scripted demonstrations."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict

from src.assistant.llm_client import LLMClient
from src.assistant.support_chatbot import SupportChatbot
from src.assistant.conversation_manager import ConversationManager
from src.rag.grounded_qa import GroundedQA
from src.rag.corpus import PROJECT_ROOT
from src.multimodal.catalog import write_json
from .lookups import LookupService
from .transactions import load_prepared
from .orchestrator import SupportWorkflow
from .workflow_state import SPECIALIST_TOOLS, WorkflowLimits
from .review import render_agent_response
from .workflow_scenarios import evaluate, run_case
from .scenarios import create_fixture

OUTPUT = PROJECT_ROOT / 'outputs/day22'
SCENARIOS = PROJECT_ROOT / 'data/agents/day22_scenarios.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description='Day 22 read-only LangGraph staff/demo workflow')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('graph', help='Offline graph, permissions and budget inspection')
    for name in ('demo', 'evaluate'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--output-dir', default=str(OUTPUT / name))
        cmd.add_argument('--scenarios', default=str(SCENARIOS))
    ask = sub.add_parser('ask')
    ask.add_argument('--question', required=True)
    ask.add_argument('--session', default='day22')
    ask.add_argument('--prepared', default=str(PROJECT_ROOT / 'outputs/day21/transactions.json'))
    ask.add_argument('--inventory-snapshot')
    ask.add_argument('--order-snapshot')
    ask.add_argument('--customer-scope', help='Host scope for local testing, not authentication')
    ask.add_argument('--index-dir', default=str(PROJECT_ROOT / 'outputs/day18/knowledge_base'))
    ask.add_argument('--local-files-only', action='store_true')
    ask.add_argument('--speak', action='store_true')
    ask.add_argument('--output-dir', default=str(OUTPUT / 'reports'))
    for field in ('graph_steps', 'supervisor_decisions', 'specialist_visits', 'visits_per_specialist',
                  'tool_calls', 'model_calls', 'context_bytes', 'output_chars'):
        ask.add_argument('--' + field.replace('_', '-'), type=int, default=getattr(WorkflowLimits(), field))
    args = parser.parse_args(argv)
    try:
        if args.command == 'graph':
            flow = SupportWorkflow(LookupService(), GroundedQA())
            print(json.dumps({'execution': 'offline_graph_inspection_no_inference', 'permissions': SPECIALIST_TOOLS,
                              'limits': asdict(flow.limits), 'mermaid': flow.graph.get_graph().draw_mermaid(),
                              'checkpointing': 'none; fresh graph state per request, existing session history'}, indent=2))
            return 0
        if args.command in ('demo', 'evaluate'):
            cases = json.loads(Path(args.scenarios).read_text(encoding='utf-8'))
            if args.command == 'evaluate':
                report = evaluate(cases, args.output_dir)
                destination = Path(args.output_dir) / 'evaluation.json'
                write_json(destination, report)
                print(json.dumps({k: report[k] for k in ('execution', 'passed', 'scenario_count')}, indent=2))
                print(str(destination.resolve()))
                return 0 if report['passed'] == report['scenario_count'] else 1
            case = next(c for c in cases if c['id'] == 'all_three_derived')
            result = run_case(case, create_fixture(args.output_dir))
        else:
            prepared = load_prepared(args.prepared) if Path(args.prepared).is_file() else None
            if prepared is None and args.prepared != str(PROJECT_ROOT / 'outputs/day21/transactions.json'):
                raise ValueError('Explicit prepared path is missing; use Day 21 prepare.')
            lookups = LookupService(prepared, inventory_path=args.inventory_snapshot,
                order_status_path=args.order_snapshot, customer_scope=args.customer_scope)
            client = LLMClient()
            rag = GroundedQA(index_dir=args.index_dir, llm_client=client, local_files_only=args.local_files_only)
            limits = WorkflowLimits(**{key: getattr(args, key) for key in asdict(WorkflowLimits())})
            flow = SupportWorkflow(lookups, rag, llm_client=client, limits=limits)
            tts = None
            if args.speak:
                from src.assistant.tts import TTSService
                tts = TTSService(local_files_only=args.local_files_only)
            bot = SupportChatbot(llm_client=client, rag_assistant=rag, orchestrator=flow, tts_service=tts,
                conversation_manager=ConversationManager(session_id=args.session))
            result = bot.answer_question(args.question, mode='orchestration', speak=args.speak,
                                         audio_output_dir=OUTPUT / 'audio')
        page = render_agent_response(result, args.output_dir)
        print(json.dumps({**result, 'review_page': page}, indent=2))
        return 0 if result['status'] in ('completed', 'completed_with_unavailable', 'clarification_required') else 1
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f'Day 22 failed: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
