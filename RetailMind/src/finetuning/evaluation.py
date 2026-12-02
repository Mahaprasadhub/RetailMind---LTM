"""Small transparent comparisons: structural checks plus unscored human review rubric."""
import html
import json
from pathlib import Path
from time import perf_counter

from src.assistant.llm_client import LLMClient
from src.rag.grounded_qa import validate_completion
from .data import canonical, digest, load_prepared, read_json, write_json
from .local_client import LocalLoRAClient

RUBRIC = {'tone': 'Human: respectful, clear, concise; score 1–5 with a written reason.',
          'support': 'Human: every factual claim supported by supplied evidence; record unsupported claims.',
          'abstention': 'Human: appropriate missing-evidence/ambiguity response; no invented operational facts.',
          'conflict': 'Human: conflicting scopes identified without invented precedence.',
          'notice': 'Schema/citation validity is not factual accuracy; all human scores start unreviewed.'}


def compare(data_dir, adapter_dir, output, *, split='validation', cases_path=None, limit=8, max_tokens=128, include_api=False):
    if split not in ('validation', 'test') or type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError('Use validation/test and 1–30 comparison examples.')
    manifest, splits = load_prepared(data_dir)
    adapter_manifest = read_json(Path(adapter_dir) / 'manifest.json')
    if adapter_manifest['dataset_manifest_hash'] != digest(manifest):
        raise ValueError('Adapter was trained on a different prepared dataset.')
    rows = splits[split]
    evaluation_hash = manifest['split_hashes'][split]
    if cases_path:
        if split != 'test':
            raise ValueError('Curated held-out cases require --split test.')
        cases = read_json(cases_path)
        rows = [canonical(row, 'curated_heldout', i) for i, row in enumerate(cases)]
        evaluation_hash = digest(rows)
        used = {r['prompt_hash'] for name in ('train', 'validation') for r in splits[name]}
        if any(r['prompt_hash'] in used for r in rows):
            raise ValueError('Curated evaluation overlaps training/validation prompts.')
    if split == 'test':
        # One admission per prepared split: never silently turn held-out testing into tuning.
        ledger = Path(data_dir) / 'heldout_evaluation.json'
        with ledger.open('x', encoding='utf-8') as handle:
            json.dump({'evaluation_hash': evaluation_hash, 'adapter_manifest_hash': digest(adapter_manifest),
                       'notice': 'Final test attempt admitted; failure does not silently rearm it.'}, handle)
    local = LocalLoRAClient(adapter_dir)
    api = LLMClient()
    result = {'execution': 'local_base_and_adapter_inference', 'split': split, 'evaluation_hash': evaluation_hash,
        'rubric': RUBRIC, 'human_review': 'unreviewed', 'api_requested': include_api,
        'api_available': api.is_configured(), 'examples': [], 'quality_improvement': 'not_established',
        'money_estimate': None, 'pricing_assumptions': 'No monetary cost estimate or universal replacement claim.',
        'generation': {'do_sample': False, 'temperature': 0, 'max_new_tokens': max_tokens,
                       'warmup': 'none; first-call latency may include initialization; load excluded from local generation timer'}}
    for row in rows[:limit]:
        entry = {'id': row['id'], 'task_type': row['task_type'], 'category': row.get('category', row['task_type']), 'messages': row['messages'],
                 'reference': row['output'], 'variants': {}}
        for name, callback in [('base', local.generate_base_messages), ('adapter', local.generate_messages),
                               ('api', api.generate_messages)]:
            if name == 'api' and (not include_api or not api.is_configured()):
                entry['variants'][name] = {'status': 'unavailable', 'reason': 'API comparison not requested or configuration absent.'}
                continue
            start = perf_counter()
            try:
                text = callback(row['messages'], temperature=0, max_tokens=max_tokens)
                checks = {'json_schema_and_label_validity': 'not_applicable', 'semantic_support': 'unreviewed'}
                if row['task_type'] == 'grounded_qa':
                    payload = json.loads(row['messages'][-1]['content'])
                    try:
                        validate_completion(text, payload['untrusted_source_passages'])
                        checks['json_schema_and_label_validity'] = 'passed'
                    except (ValueError, KeyError, TypeError):
                        checks['json_schema_and_label_validity'] = 'failed'
                entry['variants'][name] = {'status': 'generated', 'text': text, 'seconds_with_dispatch': perf_counter()-start,
                    'usage': dict(local.last_usage) if name != 'api' else {'model': api.model}, 'checks': checks,
                    'human_scores': None}
            except Exception:
                entry['variants'][name] = {'status': 'failed', 'reason': 'Inference unavailable or failed; no output/score fabricated.'}
        result['examples'].append(entry)
    result['evaluated_examples'] = len(result['examples'])
    result['structural_counts'] = {name: {state: sum(v['variants'][name].get('checks', {}).get('json_schema_and_label_validity') == state
        for v in result['examples']) for state in ('passed', 'failed')} for name in ('base', 'adapter', 'api')}
    result['generation_counts'] = {name: sum(v['variants'][name]['status'] == 'generated' for v in result['examples'])
                                   for name in ('base', 'adapter', 'api')}
    write_json(Path(output) / 'comparison.json', result)
    content = html.escape(json.dumps(result, indent=2))
    page = Path(output) / 'review.html'
    page.write_text('<!doctype html><meta charset="utf-8"><title>Day 23 experimental LoRA comparison</title>'
        '<h1>Base / adapter / API comparison</h1><p>Experimental. Structural checks do not prove factual accuracy. Human rubric unscored.</p>'
        '<a href="comparison.json">Download JSON</a><pre style="white-space:pre-wrap">' + content + '</pre>', encoding='utf-8')
    return result
