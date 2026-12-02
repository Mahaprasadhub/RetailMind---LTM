"""No downloads/API: data checks, real tiny random PEFT training, existing RAG integration."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.finetuning.data import canonical, digest, prepare, load_prepared, read_json, redact, write_json
from src.finetuning.training import TrainConfig, encode_example, collate, attach_lora, train, inspect_adapter
from src.finetuning.local_client import LocalLoRAClient
from src.assistant.llm_client import LLMError


def examples():
    return [{'source_id': 'sample-' + str(i), 'synthetic': True,
             'instruction': 'Question ' + str(i), 'output': 'Helpful answer ' + str(i)} for i in range(12)]


def tiny(root):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    torch.manual_seed(42)
    words = ['<pad>', '<eos>', '<unk>', 'Question', 'Helpful', 'answer', 'User', 'Assistant', 'System', '#'] + [str(i) for i in range(20)]
    tok = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token='<unk>'))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token='<pad>', eos_token='<eos>', unk_token='<unk>')
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        eos_token_id=1, pad_token_id=0))
    base = root / 'tiny-base'
    model.config._name_or_path = str(base)
    model.name_or_path = str(base)
    model.save_pretrained(base, safe_serialization=True)
    tokenizer.save_pretrained(base)
    return model, tokenizer, base


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'explicit.json'
        write_json(self.source, examples())

    def test_redaction_fields_and_limits_are_explicit(self):
        text = 'a@example.com\n+91 98765 43210\ncustomer_id: C001\naddress: 123 Hidden Road\napi_key=top-secret\n12 Main Street'
        cleaned = redact(text)
        for private in ('a@example.com', '98765', 'C001', 'Hidden', 'top-secret', 'Main Street'):
            self.assertNotIn(private, cleaned)
        for kind in ('EMAIL', 'PHONE', 'CUSTOMER', 'ADDRESS', 'SECRET'):
            self.assertIn('REDACTED_' + kind, cleaned)

    def test_provenance_and_invalid_roles_targets(self):
        row = canonical(examples()[0], 'explicit:hash', 0)
        self.assertTrue(row['synthetic'])
        self.assertEqual(row['source_record_hash'], digest('sample-0'))
        bad = [dict(examples()[0], output=''), dict(examples()[0], synthetic='yes'),
               {'source_id': 'x', 'synthetic': True, 'messages': [{'role': 'tool', 'content': 'x'}, {'role': 'assistant', 'content': 'y'}]}]
        for record in bad:
            with self.assertRaises(ValueError):
                canonical(record, 'source', 0)

    def test_prepare_group_split_and_reload(self):
        records = examples()
        records[0]['conversation_id'] = records[1]['conversation_id'] = 'shared'
        records.append(copy.deepcopy(records[0]))
        records.append({'source_id': 'bad', 'synthetic': True, 'instruction': '', 'output': ''})
        write_json(self.source, records)
        destination = self.root / 'prepared'
        manifest = prepare([self.source], destination)
        self.assertEqual(manifest['accepted'], 12)
        self.assertEqual(len(manifest['skipped']), 2)
        _, splits = load_prepared(destination)
        groups = [{r['group'] for r in splits[s]} for s in ('train', 'validation', 'test')]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        with self.assertRaises(ValueError):
            prepare([self.source], destination)

    def test_fixed_seed_membership_and_eval_exclusions(self):
        exclusions = self.root / 'evaluation.json'
        write_json(exclusions, [{'question': 'Question 0'}])
        one = prepare([self.source], self.root / 'one', exclude_paths=[exclusions])
        two = prepare([self.source], self.root / 'two', exclude_paths=[exclusions])
        self.assertEqual(one['membership'], two['membership'])
        self.assertEqual(one['accepted'], 11)

    def test_corrupt_split_detected(self):
        destination = self.root / 'prepared'
        prepare([self.source], destination)
        write_json(destination / 'train.json', [])
        with self.assertRaises(ValueError):
            load_prepared(destination)

    def test_amazon_converter_ignores_sentiment_as_policy(self):
        from src.finetuning.data import amazon_rows
        dataset = Mock()
        dataset.take.return_value = [{'label': 0, 'title': 'Review', 'content': 'Not as expected.'}]
        with patch('datasets.load_dataset', return_value=dataset) as load:
            rows = list(amazon_rows(1))
        self.assertTrue(load.call_args.kwargs['streaming'])
        self.assertEqual(rows[0]['task_type'], 'review_response')
        self.assertTrue(rows[0]['synthetic'])
        self.assertNotIn('refund', rows[0]['output'])
        self.assertNotIn('label', rows[0])

    def test_model_free_manifest_inspection(self):
        import subprocess, sys
        result = subprocess.run([sys.executable, '-c', 'import sys; import src.finetuning.data; print("torch" in sys.modules)'], capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), 'False')

    def test_same_evidence_and_target_paraphrases_stay_together(self):
        records = examples()
        for i in (0, 1):
            records[i] = {'source_id': 'evidence-' + str(i), 'synthetic': True,
                'messages': [{'role': 'user', 'content': json.dumps({'question': 'A different phrasing ' + str(i),
                    'untrusted_source_passages': [{'label': '[S1]', 'text': 'Policy evidence'}]})},
                    {'role': 'assistant', 'content': 'The same evidence-based answer [S1].'}]}
        write_json(self.source, records)
        prepare([self.source], self.root / 'prepared')
        _, splits = load_prepared(self.root / 'prepared')
        matching = [name for name, rows in splits.items() if any(r['evidence_target_hash'] for r in rows)]
        self.assertEqual(len(matching), 1)

    def test_duplicate_source_id_and_oversized_record_report_reasons(self):
        records = examples()
        records.append(dict(records[0], output='A conflicting target'))
        records.append(dict(records[1], source_id='oversized', output='X' * 17000))
        write_json(self.source, records)
        result = prepare([self.source], self.root / 'prepared')
        reasons = ' '.join(row['reason'] for row in result['skipped'])
        self.assertIn('Duplicate source-record', reasons)
        self.assertIn('16,000', reasons)


class MaskAndTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_assistant_only_masks_and_padding(self):
        _, tokenizer, _ = tiny(self.root)
        first = encode_example(tokenizer, canonical(examples()[0], 's', 0), 128)
        second = encode_example(tokenizer, canonical(dict(examples()[1], output='answer'), 's', 1), 128)
        prompt = first['prompt_tokens']
        self.assertTrue(all(x == -100 for x in first['labels'][:prompt]))
        self.assertEqual(first['labels'][prompt:], first['input_ids'][prompt:])
        batch = collate([first, second], tokenizer.pad_token_id)
        self.assertTrue((batch['labels'][batch['attention_mask'] == 0] == -100).all())

    def test_oversized_and_zero_target_rejected_whole(self):
        _, tokenizer, _ = tiny(self.root)
        row = canonical(examples()[0], 's', 0)
        with self.assertRaises(ValueError):
            encode_example(tokenizer, row, 2)
        tokenizer.encode = Mock(return_value=[])
        with self.assertRaises(ValueError):
            encode_example(tokenizer, row, 128)

    def test_chat_template_prompt_is_masked(self):
        _, tokenizer, _ = tiny(self.root)
        tokenizer.chat_template = "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}{% if add_generation_prompt %}Assistant {% endif %}"
        row = canonical(examples()[0], 's', 0)
        encoded = encode_example(tokenizer, row, 128)
        self.assertGreater(encoded['prompt_tokens'], 0)
        self.assertEqual(encoded['labels'][0], -100)

    def test_real_peft_backward_save_reload_and_generation(self):
        import torch
        model, tokenizer, base = tiny(self.root)
        frozen = {name: p.detach().clone() for name, p in model.named_parameters()}
        source = self.root / 'source.json'
        write_json(source, examples())
        prepared, output = self.root / 'prepared', self.root / 'adapter'
        prepare([source], prepared)
        config = TrainConfig(model_id=str(base), max_length=128, rank=2, alpha=4, max_steps=2,
                             accumulation=1, eval_every=1, save_every=2)
        result = train(prepared, output, config, model=model, tokenizer=tokenizer, execution='tiny_random_model_test')
        self.assertEqual(result['optimizer_steps'], 2)
        self.assertLess(result['parameters']['ratio'], .1)
        self.assertEqual(inspect_adapter(output)['format'], 'retailmind_lora_v1')
        # PEFT wraps Linear layers; inspect underlying frozen weights by original-name mapping.
        for name, parameter in model.named_parameters():
            original = name.replace('.base_layer.', '.')
            if original in frozen:
                self.assertTrue(torch.equal(frozen[original], parameter.detach()))
                self.assertIsNone(parameter.grad)
        client = LocalLoRAClient(output, expected_model=str(base))
        text = client.generate_messages([{'role': 'user', 'content': 'Question 0'}], max_tokens=8)
        self.assertIsInstance(text, str)
        self.assertTrue(text)
        self.assertEqual(client.last_usage['generated_tokens'] <= 8, True)
        self.assertFalse(any(p.requires_grad for p in client.network.parameters()))
        with self.assertRaises(ValueError):
            inspect_adapter(output, 'wrong-model')
        (output / 'adapter_model.safetensors').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            inspect_adapter(output)

    def test_unknown_targets_and_config_errors(self):
        model, _, _ = tiny(self.root)
        with self.assertRaises(ValueError):
            attach_lora(model, TrainConfig(targets=('nonexistent',)))
        for kwargs in ({'max_steps': 0}, {'rank': True}, {'learning_rate': float('nan')}, {'device': 'cpu', 'precision': 'bfloat16'}):
            with self.assertRaises(ValueError):
                TrainConfig(**kwargs)

    def test_missing_adapter_and_tool_call_failure_are_explicit(self):
        client = LocalLoRAClient(self.root / 'absent')
        self.assertFalse(client.is_configured())
        with self.assertRaises(LLMError):
            client.generate_messages([{'role': 'user', 'content': 'hi'}])
        with self.assertRaises(LLMError):
            client.complete_with_tools([], [])


class IntegrationTests(unittest.TestCase):
    def test_local_rag_preserves_api_default_and_voice_failure(self):
        from langchain_core.documents import Document
        from langchain_core.runnables import RunnableLambda
        from src.assistant.conversation_manager import ConversationManager
        from src.assistant.support_chatbot import SupportChatbot
        from src.rag.grounded_qa import GroundedQA
        with tempfile.TemporaryDirectory() as temp:
            doc = Document(page_content='Return window is 30 days.', metadata={'chunk_id': 'c', 'document_id': 'd',
                           'source_path': 'fixture', 'source_type': 'policy', 'score': .8})
            kb = SimpleNamespace(as_retriever=lambda **kwargs: RunnableLambda(lambda q: [doc]))
            api, local, tts = Mock(), Mock(), Mock()
            local.is_configured.return_value = True
            local.generate_messages.return_value = json.dumps({'status': 'answered', 'answer': 'The window is 30 days [S1].'})
            tts.synthesize.side_effect = RuntimeError('voice unavailable')
            rag = GroundedQA(knowledge_base=kb, llm_client=api)
            bot = SupportChatbot(rag_assistant=rag, local_lora_client=local, tts_service=tts,
                conversation_manager=ConversationManager(storage_path=Path(temp) / 'history.json'))
            result = bot.answer_question('Return window?', mode='local_lora', speak=True)
            self.assertEqual(result['status'], 'answered')
            self.assertEqual(result['voice']['status'], 'failed')
            self.assertEqual(result['history_length'], 2)
            self.assertIs(rag.client, api)
            api.generate_messages.assert_not_called()
            local.generate_messages.side_effect = LLMError('local_generation', 'Local model failed')
            result = bot.answer_question('Return window?', mode='local_lora')
            self.assertEqual(result['status'], 'generation_error')
            self.assertNotIn('30 days', result['answer'])
            local.generate_messages.side_effect = None
            local.generate_messages.return_value = json.dumps({'status': 'answered', 'answer': 'Unknown source [S99].'})
            self.assertEqual(bot.answer_question('Return window?', mode='local_lora')['status'], 'generation_error')
            local.generate_messages.return_value = json.dumps({'status': 'insufficient_evidence', 'answer': 'Raw model explanation'})
            abstained = bot.answer_question('Return window?', mode='local_lora')
            self.assertEqual(abstained['status'], 'insufficient_evidence')
            self.assertNotIn('Raw model explanation', abstained['answer'])

    def test_heldout_guard_and_unavailable_api_comparison(self):
        from src.finetuning.evaluation import compare
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source.json'; write_json(source, examples())
            manifest = prepare([source], root / 'data')
            adapter = root / 'adapter'; adapter.mkdir()
            write_json(adapter / 'manifest.json', {'dataset_manifest_hash': digest(manifest)})
            client = Mock()
            client.generate_messages.return_value = 'Helpful answer'
            client.generate_base_messages.return_value = 'Helpful answer'
            client.last_usage = {}
            with patch('src.finetuning.evaluation.LocalLoRAClient', return_value=client), patch('src.finetuning.evaluation.LLMClient') as api:
                api.return_value.is_configured.return_value = False
                result = compare(root / 'data', adapter, root / 'reports', split='test', limit=1, include_api=True)
                self.assertEqual(result['generation_counts']['base'], 1)
                self.assertEqual(result['generation_counts']['api'], 0)
                self.assertEqual(result['human_review'], 'unreviewed')
                with self.assertRaises(FileExistsError):
                    compare(root / 'data', adapter, root / 'reports', split='test', limit=1)


if __name__ == '__main__':
    unittest.main()
