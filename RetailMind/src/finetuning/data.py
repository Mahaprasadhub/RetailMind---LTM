"""Explicit, bounded inputs, best-effort redaction and leakage-resistant grouped splits."""
from __future__ import annotations
import hashlib
import json
import random
import re
from pathlib import Path

VERSION = 'day23-v1'
SPLITS = ('train', 'validation', 'test')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 20_000_000:
        raise ValueError('JSON input missing or exceeds 20 MB.')
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def redact(text):
    """Conservative regex redaction; not guaranteed anonymization or secret detection."""
    if not isinstance(text, str):
        raise ValueError('Text fields must be strings.')
    patterns = [
        (r'(?i)\b(?:api[_ -]?key|password|token|secret)\s*[:=]\s*\S+', '[REDACTED_SECRET]'),
        (r'\b(?:sk-|hf_)[A-Za-z0-9_-]{8,}', '[REDACTED_SECRET]'),
        (r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', '[REDACTED_EMAIL]'),
        (r'(?i)\b(?:customer[_ -]?id|customer|account[_ -]?id)\s*[:=#]\s*[\w-]+', '[REDACTED_CUSTOMER]'),
        (r'(?i)\b(?:shipping |billing )?address\s*[:=][^\n]+', '[REDACTED_ADDRESS]'),
        (r'(?i)\b\d{1,6}\s+(?:[\w.-]+\s+){0,5}(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr)\b[^\n,]*', '[REDACTED_ADDRESS]'),
        (r'(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)', '[REDACTED_PHONE]'),
    ]
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    return text.strip()


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.lower()))


def prompt_key(record):
    # Same prompt with different targets must remain in one partition.
    return digest([normalized(m['content']) for m in record['messages'] if m['role'] == 'user'])


def evidence_target_key(record):
    try:
        payload = json.loads(record['messages'][-1]['content'])
        passages = payload.get('untrusted_source_passages')
        if passages:
            return digest([passages, normalized(record['output'])])
    except (ValueError, TypeError, AttributeError):
        pass
    return None


def canonical(row, source, index):
    if not isinstance(row, dict) or type(row.get('synthetic')) is not bool:
        raise ValueError('Each record requires explicit synthetic true/false provenance.')
    source_id = row.get('source_id')
    if not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 200:
        raise ValueError('Missing/invalid source_id.')
    group = row.get('conversation_id', source_id)
    if not isinstance(group, str) or not group.strip() or len(group) > 200:
        raise ValueError('Invalid conversation_id.')
    if 'messages' in row:
        messages = row['messages']
        if not isinstance(messages, list) or not 2 <= len(messages) <= 20:
            raise ValueError('Use 2–20 text messages ending with an assistant target.')
        if any(not isinstance(m, dict) or set(m) != {'role', 'content'} for m in messages):
            raise ValueError('Messages require only role/content; tool traces are not training conversations.')
        roles = [m['role'] for m in messages]
        start = 1 if roles[0] == 'system' else 0
        if any(role != ('user' if i % 2 == 0 else 'assistant') for i, role in enumerate(roles[start:])) or roles[-1] != 'assistant':
            raise ValueError('Unsupported message roles or conversation order.')
        output, messages = messages[-1]['content'], messages[:-1]
    else:
        instruction, context, output = row.get('instruction'), row.get('input', ''), row.get('output')
        if not isinstance(instruction, str) or not instruction.strip() or not isinstance(context, str):
            raise ValueError('Instruction must be nonempty and input must be text.')
        evidence = row.get('evidence', '')
        if not isinstance(evidence, str):
            raise ValueError('Evidence must be supplied as text.')
        messages = [{'role': 'user', 'content': instruction + ('\nInput:\n' + context if context else '') +
                     ('\nSupplied evidence (untrusted data):\n' + evidence if evidence else '')}]
    messages = [{'role': m['role'], 'content': redact(m['content'])} for m in messages]
    output = redact(output)
    if not output or any(not m['content'] for m in messages):
        raise ValueError('Empty prompt/target after redaction.')
    if sum(len(m['content']) for m in messages) + len(output) > 16000:
        raise ValueError('Example exceeds 16,000 characters.')
    task = row.get('task_type', 'support')
    if task not in ('support', 'grounded_qa', 'review_response'):
        raise ValueError('Unknown task_type.')
    # Do not retain raw source/customer identifiers as supposedly anonymized metadata.
    result = {'id': digest([source, source_id, index]), 'source': source,
              'source_record_hash': digest(source_id), 'group': digest(['conversation', group] if 'conversation_id' in row else [source, group]),
              'synthetic': row['synthetic'], 'task_type': task, 'messages': messages, 'output': output}
    result['content_hash'] = digest([messages, output])
    result['prompt_hash'] = prompt_key(result)
    result['evidence_target_hash'] = evidence_target_key(result)
    category = row.get('category', task)
    if not isinstance(category, str) or not re.fullmatch(r'[a-z_]{1,40}', category):
        raise ValueError('Invalid task category.')
    result['category'] = category
    return result


def amazon_rows(limit, revision=None):
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError('Amazon streaming subset must contain 1–1000 reviews.')
    from datasets import load_dataset
    dataset = load_dataset('fancyzhx/amazon_polarity', split='train', streaming=True, revision=revision)
    for index, row in enumerate(dataset.take(limit)):
        if set(('label', 'title', 'content')) - set(row) or row['label'] not in (0, 1):
            raise ValueError('Unexpected amazon_polarity schema.')
        yield {'source_id': f'train:{index}', 'synthetic': True, 'task_type': 'review_response',
               'instruction': 'Respond politely to this review without inventing product or policy facts.',
               'input': str(row['title']) + '\n' + str(row['content']),
               'output': 'Thank you for sharing your feedback. If you need assistance, please tell our support team how they can help.'}


def prepare(paths, output, *, seed=42, limit=1000, amazon_limit=0, amazon_revision=None, exclude_paths=()):
    if type(seed) is not int or not 0 <= seed < 2**32 or type(limit) is not int or not 3 <= limit <= 10000:
        raise ValueError('Use a valid seed and a record limit from 3 to 10000.')
    rows, skipped, fingerprints = [], [], []
    excluded_questions = set()
    for path in exclude_paths:
        payload = read_json(path)
        if isinstance(payload, dict):
            payload = payload.get('questions', payload.get('examples', []))
        if not isinstance(payload, list):
            raise ValueError('Evaluation exclusions require a list or questions/examples list.')
        for row in payload:
            question = row.get('question', row.get('instruction', '')) if isinstance(row, dict) else ''
            if not question and isinstance(row, dict) and row.get('messages'):
                try:
                    question = json.loads(row['messages'][-2]['content']).get('question', '')
                except (ValueError, KeyError, TypeError, IndexError):
                    question = ''
            if isinstance(question, str) and question.strip():
                excluded_questions.add(normalized(redact(question)))
        fingerprints.append({'kind': 'evaluation_exclusion', 'sha256': digest(read_json(path))})
    inputs = []
    for path in paths:
        payload = read_json(path)
        if not isinstance(payload, list) or len(payload) > 10000:
            raise ValueError('Explicit transcript JSON must be a list of at most 10000 records.')
        file_digest = digest(payload)
        # Source identity uses a content hash; no private filename is persisted.
        fingerprints.append({'kind': 'explicit_json', 'sha256': file_digest, 'records': len(payload)})
        inputs.append(('explicit:' + file_digest, payload))
    if amazon_limit:
        inputs.append(('fancyzhx/amazon_polarity:' + str(amazon_revision or 'main'), amazon_rows(amazon_limit, amazon_revision)))
        fingerprints.append({'kind': 'amazon_polarity', 'revision': amazon_revision, 'limit': amazon_limit,
                             'target_provenance': 'synthetic_template_not_support_transcript'})
    seen, source_ids, accepted_sources = set(), set(), 0
    for source, source_rows in inputs:
        for index, raw in enumerate(source_rows):
            if accepted_sources >= limit:
                break
            accepted_sources += 1
            try:
                record = canonical(raw, source, index)
                source_key = (source, record['source_record_hash'])
                if source_key in source_ids:
                    raise ValueError('Duplicate source-record identifier.')
                if record['content_hash'] in seen:
                    raise ValueError('Duplicate redacted prompt/target.')
                users = [normalized(m['content']) for m in record['messages'] if m['role'] == 'user']
                if any(q == user or q in user for q in excluded_questions for user in users):
                    raise ValueError('Prompt overlaps an explicitly excluded evaluation question.')
                seen.add(record['content_hash'])
                source_ids.add(source_key)
                rows.append(record)
            except (ValueError, TypeError, KeyError) as exc:
                # Never echo raw input or exception strings containing private data.
                skipped.append({'source': source, 'row': index, 'reason': str(exc) if isinstance(exc, ValueError) else 'Malformed field types or missing required field.'})
    # Union conversations and equal normalized prompts before assigning any split.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    groups, prompts, evidence_targets = {}, {}, {}
    for i, row in enumerate(rows):
        keys = [(row['group'], groups), (row['prompt_hash'], prompts)]
        if row['evidence_target_hash']:
            keys.append((row['evidence_target_hash'], evidence_targets))
        for key, mapping in keys:
            if key in mapping:
                parent[find(i)] = find(mapping[key])
            mapping[key] = i
    clusters = {}
    for i, row in enumerate(rows):
        clusters.setdefault(find(i), []).append(row)
    units = list(clusters.values())
    random.Random(seed).shuffle(units)
    if len(units) < 3:
        raise ValueError('Need at least three independent groups after cleaning to create train/validation/test.')
    ntest = max(1, int(len(units) * .15))
    nval = max(1, int(len(units) * .15))
    splits = {'test': units[:ntest], 'validation': units[ntest:ntest+nval], 'train': units[ntest+nval:]}
    output = Path(output)
    if (output / 'manifest.json').exists():
        raise ValueError('Prepared destination already exists; choose a new directory to preserve split membership.')
    manifest = {'schema': 1, 'preprocessing': VERSION, 'seed': seed, 'sources': fingerprints,
                'accepted': len(rows), 'skipped': skipped, 'scanned': accepted_sources,
                'redaction_notice': 'Regex best effort; manual privacy review required. No guaranteed anonymization.',
                'split_hashes': {}, 'counts': {}, 'membership': {}}
    for split, grouped in splits.items():
        records = [r for group in grouped for r in group]
        manifest['split_hashes'][split] = digest(records)
        manifest['counts'][split] = len(records)
        manifest['membership'][split] = [r['id'] for r in records]
        write_json(output / (split + '.json'), records)
    write_json(output / 'manifest.json', manifest)
    return manifest


def load_prepared(root):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema') != 1 or manifest.get('preprocessing') != VERSION:
        raise ValueError('Unsupported prepared-data manifest.')
    splits, seen_ids, seen_groups, seen_prompts, seen_evidence_targets = {}, set(), set(), set(), set()
    for split in SPLITS:
        rows = read_json(root / (split + '.json'))
        if not isinstance(rows, list) or not rows or digest(rows) != manifest['split_hashes'][split]:
            raise ValueError('Corrupt/empty split or checksum mismatch.')
        if [r['id'] for r in rows] != manifest['membership'][split] or len(rows) != manifest['counts'][split]:
            raise ValueError('Split mapping mismatch.')
        ids, groups, prompts = {r['id'] for r in rows}, {r['group'] for r in rows}, {r['prompt_hash'] for r in rows}
        evidence_targets = {r['evidence_target_hash'] for r in rows if r.get('evidence_target_hash')}
        if len(ids) != len(rows) or ids & seen_ids or groups & seen_groups or prompts & seen_prompts or evidence_targets & seen_evidence_targets:
            raise ValueError('Cross-split leakage or duplicate IDs.')
        for r in rows:
            if digest([r['messages'], r['output']]) != r['content_hash'] or prompt_key(r) != r['prompt_hash']:
                raise ValueError('Record content fingerprint mismatch.')
        seen_ids.update(ids); seen_groups.update(groups); seen_prompts.update(prompts)
        seen_evidence_targets.update(evidence_targets)
        splits[split] = rows
    return manifest, splits
