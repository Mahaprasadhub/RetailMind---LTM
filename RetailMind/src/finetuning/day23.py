"""Explicit Day 23 data/training/adapter/evaluation commands; no automatic corpus harvest."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.rag.corpus import PROJECT_ROOT
from .data import prepare, load_prepared, read_json, write_json
from .training import TrainConfig, DEFAULT_MODEL, train, load_base, attach_lora, encode_example, inspect_adapter

OUTPUT = PROJECT_ROOT / 'outputs/day23'


def main(argv=None):
    parser = argparse.ArgumentParser(description='Experimental retail LoRA training, not operational model replacement')
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', nargs='*', default=[])
    prep.add_argument('--output', required=True)
    prep.add_argument('--limit', type=int, default=1000)
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--amazon-limit', type=int, default=0, help='Explicit opt-in bounded streaming review subset')
    prep.add_argument('--amazon-revision')
    prep.add_argument('--exclude-eval', nargs='*', default=[])
    for name in ('inspect-data', 'masks', 'train'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--data', required=True)
    sub.add_parser('inspect-model')
    for name in ('masks', 'train', 'inspect-model'):
        cmd = sub.choices[name]
        for field in ('model_id', 'revision', 'max_length', 'batch_size', 'accumulation', 'learning_rate', 'max_steps',
                      'seed', 'rank', 'alpha', 'dropout', 'eval_every', 'save_every', 'device', 'precision'):
            default = getattr(TrainConfig(), field)
            cmd.add_argument('--' + field.replace('_', '-'), type=type(default), default=default)
        cmd.add_argument('--targets', nargs='+', default=['q_proj', 'v_proj'])
        cmd.add_argument('--allow-model-download', action='store_true', help='Otherwise use only locally cached weights/tokenizer')
        if name == 'train':
            cmd.add_argument('--output', required=True)
    inspect = sub.add_parser('inspect-adapter')
    inspect.add_argument('--adapter', required=True)
    generate = sub.add_parser('generate')
    generate.add_argument('--adapter', required=True)
    generate.add_argument('--question', required=True)
    generate.add_argument('--max-tokens', type=int, default=64)
    compare = sub.add_parser('compare')
    compare.add_argument('--adapter', required=True)
    compare.add_argument('--data', required=True)
    compare.add_argument('--output', required=True)
    compare.add_argument('--split', choices=['validation', 'test'], default='validation')
    compare.add_argument('--cases')
    compare.add_argument('--limit', type=int, default=8)
    compare.add_argument('--max-tokens', type=int, default=128)
    compare.add_argument('--api', action='store_true')
    ask = sub.add_parser('ask')
    ask.add_argument('--adapter', required=True)
    ask.add_argument('--question', required=True)
    ask.add_argument('--session', default='day23')
    ask.add_argument('--index-dir', default=str(PROJECT_ROOT / 'outputs/day18/knowledge_base'))
    ask.add_argument('--speak', action='store_true')
    ask.add_argument('--output', default=str(OUTPUT / 'reports'))
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            result = prepare(args.source, args.output, seed=args.seed, limit=args.limit,
                amazon_limit=args.amazon_limit, amazon_revision=args.amazon_revision, exclude_paths=args.exclude_eval)
        elif args.command == 'inspect-data':
            result, _ = load_prepared(args.data)
        elif args.command in ('masks', 'train', 'inspect-model'):
            config = TrainConfig(**{key: getattr(args, key) for key in asdict(TrainConfig()) if key != 'targets'}, targets=tuple(args.targets))
            if args.command == 'train':
                result = train(args.data, args.output, config, local_files_only=not args.allow_model_download)
            elif args.command == 'inspect-model':
                model, tokenizer = load_base(config, local_files_only=not args.allow_model_download)
                _, stats = attach_lora(model, config)
                result = {'parameters': stats, 'config': asdict(config), 'chat_template_available': bool(tokenizer.chat_template)}
            else:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.revision,
                    local_files_only=not args.allow_model_download, trust_remote_code=False)
                _, splits = load_prepared(args.data)
                result = {'execution': 'token_mask_inspection_no_training', 'examples': []}
                for row in splits['train'][:10]:
                    try:
                        encoded = encode_example(tokenizer, row, config.max_length)
                        result['examples'].append({'id': row['id'], 'prompt_tokens': encoded['prompt_tokens'],
                            'target_tokens': encoded['target_tokens'], 'prompt_fully_masked': all(x == -100 for x in encoded['labels'][:encoded['prompt_tokens']])})
                    except ValueError as exc:
                        result['examples'].append({'id': row['id'], 'skipped': str(exc)})
        elif args.command == 'inspect-adapter':
            result = inspect_adapter(args.adapter)
        elif args.command == 'compare':
            from .evaluation import compare
            result = compare(args.data, args.adapter, args.output, split=args.split, cases_path=args.cases,
                             limit=args.limit, max_tokens=args.max_tokens, include_api=args.api)
        else:
            from .local_client import LocalLoRAClient
            client = LocalLoRAClient(args.adapter)
            if args.command == 'generate':
                text = client.generate_messages([{'role': 'user', 'content': args.question}], max_tokens=args.max_tokens)
                result = {'execution': 'experimental_local_adapter_raw_generation_not_grounded_answer', 'text': text, 'usage': client.last_usage}
            else:
                from src.assistant.support_chatbot import SupportChatbot
                from src.rag.grounded_qa import GroundedQA
                from src.assistant.conversation_manager import ConversationManager
                from src.agents.review import render_agent_response
                rag = GroundedQA(index_dir=args.index_dir, local_files_only=True)
                bot = SupportChatbot(rag_assistant=rag, local_lora_client=client,
                    conversation_manager=ConversationManager(session_id=args.session))
                result = bot.answer_question(args.question, mode='local_lora', speak=args.speak,
                                             audio_output_dir=OUTPUT / 'audio')
                result['review_page'] = render_agent_response(result, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.command == 'ask' and result['status'] not in ('answered', 'insufficient_evidence'):
            return 1
        return 0
    except Exception as exc:
        # Model/network errors may contain tokens or URLs. Details remain in chained debug exceptions,
        # never echoed automatically from a user-facing CLI.
        if isinstance(exc, ValueError):
            parser.exit(1, 'Day 23 validation failed: ' + str(exc) + '\n')
        parser.exit(1, 'Day 23 failed. Check input paths, dependencies, cache, compatibility and memory; no success claimed.\n')


if __name__ == '__main__':
    raise SystemExit(main())
