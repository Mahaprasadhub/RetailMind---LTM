"""Small bounded PyTorch LoRA loop. No optional model imports at module import."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import importlib.metadata
import math
import random
import time

from .data import digest, load_prepared, read_json, write_json

DEFAULT_MODEL = 'HuggingFaceTB/SmolLM2-135M-Instruct'


@dataclass(frozen=True)
class TrainConfig:
    model_id: str = DEFAULT_MODEL
    revision: str = 'main'
    max_length: int = 512
    batch_size: int = 1
    accumulation: int = 4
    learning_rate: float = 0.0002
    max_steps: int = 20
    seed: int = 42
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: tuple = ('q_proj', 'v_proj')
    eval_every: int = 10
    save_every: int = 10
    device: str = 'cpu'
    precision: str = 'float32'

    def __post_init__(self):
        for key, low, high in [('max_length', 32, 2048), ('batch_size', 1, 8), ('accumulation', 1, 32),
            ('max_steps', 1, 10000), ('seed', 0, 2**32-1), ('rank', 1, 64), ('alpha', 1, 128),
            ('eval_every', 1, 1000), ('save_every', 1, 1000)]:
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError('Invalid bounded training setting: ' + key)
        if isinstance(self.learning_rate, bool) or not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= .01:
            raise ValueError('Invalid learning rate.')
        if isinstance(self.dropout, bool) or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError('Invalid dropout.')
        if self.device not in ('cpu', 'cuda') or self.precision not in ('float32', 'bfloat16'):
            raise ValueError('Use cpu/cuda and float32/bfloat16; no automatic device fallback.')
        if self.device == 'cpu' and self.precision != 'float32':
            raise ValueError('CPU training uses float32.')
        if not self.model_id or not self.revision or not self.targets or any(not isinstance(t, str) or not t for t in self.targets):
            raise ValueError('Model/revision and target module names are required.')


def prompt_tokens(tokenizer, messages):
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    # Explicit fallback shared by training and inference; recorded by template fingerprint.
    text = ''.join('### ' + m['role'].capitalize() + '\n' + m['content'] + '\n' for m in messages) + '### Assistant\n'
    return tokenizer.encode(text, add_special_tokens=True)


def encode_example(tokenizer, record, max_length):
    prompt = prompt_tokens(tokenizer, record['messages'])
    target = tokenizer.encode(record['output'], add_special_tokens=False)
    if not target or tokenizer.eos_token_id is None:
        raise ValueError('Zero target tokens or tokenizer has no EOS token.')
    target = target + [tokenizer.eos_token_id]
    if not prompt or len(prompt) + len(target) > max_length:
        # Reject whole examples rather than breaking evidence, JSON targets or citations.
        raise ValueError('Example exceeds token bound; no context/answer was silently truncated.')
    return {'input_ids': prompt + target, 'attention_mask': [1] * (len(prompt) + len(target)),
            'labels': [-100] * len(prompt) + target, 'prompt_tokens': len(prompt), 'target_tokens': len(target)}


def collate(rows, pad_id, device='cpu'):
    import torch
    length = max(len(r['input_ids']) for r in rows)
    return {key: torch.tensor([r[key] + [pad] * (length - len(r[key])) for r in rows], device=device)
            for key, pad in [('input_ids', pad_id), ('attention_mask', 0), ('labels', -100)]}


def device_dtype(config):
    import torch
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; explicitly choose CPU.')
    if config.precision == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA bfloat16 is unsupported.')
    return torch.bfloat16 if config.precision == 'bfloat16' else torch.float32


def load_base(config, *, local_files_only=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = device_dtype(config)
    options = {'revision': config.revision, 'local_files_only': local_files_only, 'trust_remote_code': False}
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, **options)
    if tokenizer.eos_token_id is None:
        raise ValueError('Base tokenizer requires an EOS token.')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.model_id, torch_dtype=dtype, use_safetensors=True, **options)
    if config.max_length > model.config.max_position_embeddings:
        raise ValueError('Configured sequence length exceeds model context.')
    return model.to(config.device), tokenizer


def attach_lora(model, config):
    import torch
    from peft import LoraConfig, get_peft_model
    matches = {target: [name for name, module in model.named_modules()
                       if name.endswith('.' + target) and isinstance(module, torch.nn.Linear)] for target in config.targets}
    if any(not names for names in matches.values()):
        raise ValueError('LoRA targets are not verified Linear modules in this architecture.')
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=config.rank, lora_alpha=config.alpha,
        lora_dropout=config.dropout, target_modules=list(config.targets), bias='none'))
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in name for name, _ in trainable):
        raise ValueError('Unexpected non-adapter trainable parameters.')
    total = sum(p.numel() for p in model.parameters())
    count = sum(p.numel() for _, p in trainable)
    return model, {'trainable': count, 'total': total, 'ratio': count / total, 'verified_targets': matches}


def files_manifest(root):
    import hashlib
    return {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file() and p.name != 'manifest.json'}


def inspect_adapter(root, expected_model=None):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema') != 1 or manifest.get('format') != 'retailmind_lora_v1':
        raise ValueError('Unsupported adapter manifest.')
    if expected_model and manifest['base_model'] != expected_model:
        raise ValueError('Adapter/base model mismatch.')
    if manifest['files'] != files_manifest(root):
        raise ValueError('Adapter/tokenizer files are corrupt or changed.')
    config = read_json(root / 'adapter_config.json')
    if config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM' or config.get('modules_to_save'):
        raise ValueError('Unsupported adapter configuration.')
    if config.get('base_model_name_or_path') != manifest['base_model']:
        raise ValueError('Adapter configuration names a different base model.')
    if not (root / 'adapter_model.safetensors').is_file() or list(root.rglob('*.bin')):
        raise ValueError('Safe adapter weights are required; pickle/bin artifacts are rejected.')
    return manifest


def train(data_dir, output, config, *, local_files_only=True, model=None, tokenizer=None, execution='pretrained_lora_training'):
    import torch
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Training output must be a fresh empty directory.')
    manifest, splits = load_prepared(data_dir)
    # Never tokenize or inspect held-out test examples in training.
    torch.manual_seed(config.seed); random.seed(config.seed)
    dtype = device_dtype(config)
    if model is None:
        model, tokenizer = load_base(config, local_files_only=local_files_only)
    if tokenizer is None:
        raise ValueError('Tokenizer is required.')
    encoded, skipped = {}, {}
    for split in ('train', 'validation'):
        encoded[split], skipped[split] = [], []
        for row in splits[split]:
            try:
                encoded[split].append(encode_example(tokenizer, row, config.max_length))
            except ValueError:
                skipped[split].append({'id': row['id'], 'reason': 'oversized_or_zero_target_tokens'})
        if not encoded[split]:
            raise ValueError('No supervised examples remain in ' + split + '; inspect token lengths.')
    model, parameters = attach_lora(model, config)
    model.config.use_cache = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.learning_rate)
    if config.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    log, start = [], time.perf_counter()
    generator = random.Random(config.seed)
    pool = list(range(len(encoded['train'])))
    generator.shuffle(pool)
    cursor = 0
    output.mkdir(parents=True, exist_ok=True)
    for step in range(1, config.max_steps + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(config.accumulation):
            batch = []
            for _ in range(config.batch_size):
                if cursor >= len(pool):
                    generator.shuffle(pool); cursor = 0
                batch.append(encoded['train'][pool[cursor]]); cursor += 1
            context = torch.autocast('cuda', dtype=dtype) if config.precision == 'bfloat16' else __import__('contextlib').nullcontext()
            with context:
                loss = model(**collate(batch, tokenizer.pad_token_id, config.device)).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss; run aborted without automatic retry.')
            (loss / config.accumulation).backward()
            losses.append(float(loss.detach()))
        if any(p.grad is not None for name, p in model.named_parameters() if 'lora_' not in name):
            raise ValueError('A frozen base parameter received a gradient.')
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        entry = {'step': step, 'train_loss': sum(losses) / len(losses)}
        if step % config.eval_every == 0 or step == config.max_steps:
            model.eval()
            values = []
            with torch.inference_mode():
                for row in encoded['validation']:
                    values.append(float(model(**collate([row], tokenizer.pad_token_id, config.device)).loss))
            entry['validation_loss'] = sum(values) / len(values)
        log.append(entry)
        if step % config.save_every == 0:
            # Adapter-only checkpoints, not resumable optimizer state or full-model snapshots.
            model.save_pretrained(output / ('step-' + str(step)), safe_serialization=True)
        write_json(output / 'training_log.json', log)
    runtime = time.perf_counter() - start
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output / 'tokenizer')
    versions = {package: importlib.metadata.version(package) for package in ('torch', 'transformers', 'peft', 'accelerate')}
    result = {'schema': 1, 'format': 'retailmind_lora_v1', 'execution': execution,
        'base_model': config.model_id, 'requested_revision': config.revision,
        'resolved_revision': getattr(model.config, '_commit_hash', None), 'training': asdict(config),
        'parameters': parameters, 'dataset_manifest_hash': digest(manifest), 'dataset_counts': manifest['counts'],
        'dataset_split_hashes': manifest['split_hashes'], 'dataset_membership': manifest['membership'],
        'preprocessing': manifest['preprocessing'], 'tokenization_skipped': skipped,
        'formatting': 'tokenizer_chat_template_or_explicit_roles; independent_target_tokens_plus_eos; no_packing_no_truncation',
        'template_hash': digest(tokenizer.chat_template), 'versions': versions, 'runtime_seconds': runtime,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if config.device == 'cuda' else None,
        'optimizer_steps': config.max_steps, 'log': log, 'quality_claim': 'unmeasured; losses are not factual accuracy'}
    result['files'] = files_manifest(output)
    result['adapter_bytes'] = (output / 'adapter_model.safetensors').stat().st_size
    write_json(output / 'manifest.json', result)
    return result
