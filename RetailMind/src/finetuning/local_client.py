"""Opt-in adapter inference implementing the existing grounded-QA client boundary."""
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext

from src.assistant.llm_client import LLMError
from .data import digest
from .training import TrainConfig, inspect_adapter, load_base, prompt_tokens


class LocalLoRAClient:
    def __init__(self, adapter_dir, *, device='cpu', local_files_only=True, expected_model=None):
        self.root = Path(adapter_dir)
        self.device, self.local_files_only = device, local_files_only
        self.expected_model = expected_model
        self.model = 'experimental_local_lora'
        self.network, self.tokenizer = None, None
        self.last_usage = {}

    def is_configured(self):
        # Manifest existence is configuration, not a claim the weights can be loaded.
        return (self.root / 'manifest.json').is_file()

    def load(self):
        if self.network is not None:
            return
        try:
            manifest = inspect_adapter(self.root, self.expected_model)
            config = TrainConfig(model_id=manifest['base_model'],
                revision=manifest.get('resolved_revision') or manifest['requested_revision'],
                device=self.device, max_length=manifest['training']['max_length'])
            base, _ = load_base(config, local_files_only=self.local_files_only)
            from transformers import AutoTokenizer
            from peft import PeftModel
            tokenizer = AutoTokenizer.from_pretrained(self.root / 'tokenizer', local_files_only=True, trust_remote_code=False)
            if digest(tokenizer.chat_template) != manifest['template_hash']:
                raise ValueError('Tokenizer template differs from training.')
            model = PeftModel.from_pretrained(base, self.root, is_trainable=False).eval()
            model.config.use_cache = True
            self.network, self.tokenizer, self.model = model, tokenizer, manifest['base_model'] + '+lora'
        except Exception as exc:
            raise LLMError('local_model_load', 'Cannot load the local adapter. Check manifest, compatible base cache, dependencies and memory.') from exc

    def _generate(self, messages, *, max_tokens, temperature, adapter_enabled):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512 or temperature != 0:
            raise ValueError('Local inference supports deterministic temperature=0 and 1–512 output tokens.')
        if not isinstance(messages, list) or not messages or any(not isinstance(m, dict) or
                m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str) for m in messages):
            raise ValueError('Invalid local chat messages.')
        if sum(len(m['content']) for m in messages) > 32000:
            raise LLMError('context_budget', 'Local request exceeds the application input bound.')
        self.load()
        import torch
        ids = prompt_tokens(self.tokenizer, messages)
        limit = min(2048, self.network.config.max_position_embeddings)
        if len(ids) + max_tokens > limit:
            raise LLMError('context_budget', 'Local prompt and reserved answer exceed the token context. No evidence was truncated.')
        try:
            inputs = torch.tensor([ids], device=self.device)
            start = perf_counter()
            with torch.inference_mode(), (nullcontext() if adapter_enabled else self.network.disable_adapter()):
                output = self.network.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    do_sample=False, max_new_tokens=max_tokens, pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id)
            elapsed = perf_counter() - start
            text = self.tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()
            self.last_usage = {'seconds': elapsed, 'input_tokens': len(ids), 'generated_tokens': output.shape[-1]-len(ids),
                               'max_new_tokens': max_tokens, 'adapter_enabled': adapter_enabled,
                               'warmup': 'not included; first measured call may be cold'}
            if not text:
                raise LLMError('local_generation', 'Local model returned empty output.')
            return text
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError('local_generation', 'Local inference failed. Check context and available memory; no fallback answer was generated.') from exc

    def generate_messages(self, messages, *, temperature=0.0, max_tokens=256):
        return self._generate(messages, temperature=temperature, max_tokens=max_tokens, adapter_enabled=True)

    def generate_base_messages(self, messages, *, temperature=0.0, max_tokens=256):
        return self._generate(messages, temperature=temperature, max_tokens=max_tokens, adapter_enabled=False)

    def complete_with_tools(self, *args, **kwargs):
        raise LLMError('tool_support', 'Experimental LoRA backend is not enabled for tool calls or supervision.')
