# Day 23 — Retail Support LoRA Fine-Tuning

## Outcome and scope

Day 23 adds explicit data preparation, adapter-only training, safe save/reload,
base/adapter/API comparison, and an experimental local generation backend for the
existing grounded RAG assistant. API-backed generation remains the default. The
local model has no tool-calling or supervisor permission; Day 21–22 lookup and
orchestration behaviour is unchanged.

**A real two-step pretrained-model CPU smoke run succeeded, but the adapter is not
ready to replace the API model.** Both base and adapted models failed JSON/citation
checks on all nine grounded-Q&A comparison cases under the recorded 96-token
generation bound. That result is a structural-format result, not a measurement of
factual accuracy. Human tone/support judgments remain unreviewed. No live API
comparison was possible because API configuration was absent.

## Architecture

```mermaid
flowchart LR
    Explicit[Explicit transcripts / synthetic fixtures / optional streamed reviews] --> Clean[Validate and redact]
    Clean --> Groups[Group conversations and duplicate prompts/evidence-targets]
    Groups --> Train[Train split]
    Groups --> Validation[Validation split]
    Groups --> Test[Held-out split / separate curated cases]
    Train --> Masks[Mask all prompt and padding tokens]
    Masks --> LoRA[Bounded PyTorch loop + PEFT LoRA]
    Validation --> LoRA
    LoRA --> Adapter[Safe adapter + tokenizer + manifest]
    Adapter --> Compare[Base vs adapter vs optional API]
    Test --> Compare
    Adapter --> Local[Experimental LocalLoRAClient]
    KB[Existing Day 18 / 20 retrieval] --> RAG[Existing GroundedQA and citation validation]
    Local --> RAG
    RAG --> Reply[Existing sessions / text / optional TTS]
```

- [data.py](../../src/finetuning/data.py): bounded explicit inputs, provenance,
  redaction, grouped splits, exclusion checks and checksum-verified reload.
- [training.py](../../src/finetuning/training.py): validated settings, token masks,
  verified Linear-module targets, LoRA-only optimizer, safe adapter files and logs.
- [local_client.py](../../src/finetuning/local_client.py): lazy reusable model,
  bounded deterministic generation, adapter-disabled base comparison and sanitized
  failures. Structured tool calls explicitly fail as unsupported.
- [evaluation.py](../../src/finetuning/evaluation.py): same-message comparison,
  one-time held-out admission ledger, structural checks and unscored human rubric.
- [day23.py](../../src/finetuning/day23.py): CLI for preparation, inspection,
  masks, training, reload, comparisons and grounded local requests.
- [support_chatbot.py](../../src/assistant/support_chatbot.py) and
  [assistant_pipeline.py](../../src/assistant/assistant_pipeline.py): explicit
  `local_lora` mode with a separate GroundedQA instance; the original API client
  is never replaced on the existing RAG/agent paths.
- [test_day23_lora.py](../../tests/test_day23_lora.py): no-download data/mask,
  real tiny random-model PEFT, reload, evaluation and integration tests.

## Model, dependencies and hardware

Selected base: **HuggingFaceTB/SmolLM2-135M-Instruct**, an instruction-capable
Llama-architecture checkpoint. Its [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
lists Apache 2.0 licensing and Transformers chat-template usage. The run resolved
revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. It was accessible without a
gated-model approval. No custom remote code, quantization, full-model fine-tuning,
merged export or publication was used. Review the license before redistribution.

The only newly installed direct dependency was **PEFT 0.18.1**, constrained to
`peft>=0.17,<0.19`. Existing PyTorch **2.15.0**, Transformers **4.57.6** and
Accelerate **1.15.0** were reused. Accelerate was already required by earlier work;
the direct PyTorch training loop does not introduce another trainer framework.
LoRA configuration follows the official [PEFT documentation](https://huggingface.co/docs/peft/v0.18.0/package_reference/lora).
Existing Datasets is used only for the optional bounded review stream.

The machine had **no CUDA** and approximately **3.37 GB available system RAM** at
inspection. CPU float32 is the default. CUDA and bfloat16 require explicit selection
and supported hardware; there is no silent fallback/retry with changed settings.
Larger models, batch sizes and sequences may exceed memory. CUDA allocation is
reported separately when available; no measured CPU peak-memory claim is made.

## Data inputs, privacy and split contracts

No real support transcripts were supplied or automatically harvested. The tracked
[synthetic support fixture](../../data/finetuning/synthetic_support.json) contains
20 explicitly synthetic conversations built from the actual supplied store-policy
text and abstention tasks. They are not actual customer conversations. References
remain supplied evidence rather than newly invented store facts.

Inputs are explicit JSON lists of at most 10,000 records and 20 MB per file. Example:

```json
{
  "source_id": "conversation-unique-record",
  "conversation_id": "conversation-group",
  "synthetic": false,
  "task_type": "support",
  "instruction": "Help with the supplied customer request.",
  "input": "Customer question, already reviewed for privacy.",
  "evidence": "Optional authoritative supplied context.",
  "output": "Reviewed assistant answer."
}
```

Alternatively provide `messages` containing text-only role/content objects, ending
with the assistant target. Only an optional initial system message and alternating
user/assistant turns are supported. Tool traces and unsupported roles are rejected.
Empty/malformed/over-16,000-character records, duplicate source IDs, duplicate
redacted examples and evaluation overlaps receive skipped-record reasons. Source
and record fingerprints are retained; private filenames and raw customer/source
identifiers are not copied into manifests. Prompts/evidence preserve meaningful
supplied source references when present.

Regex redaction covers emails, common phone formats, explicit customer/account-ID
fields, address patterns and common secret patterns. It can miss names, unusual
addresses, indirect identifiers and unfamiliar secrets, or over-redact digit
sequences. **This is not guaranteed anonymization.** Manually review data before
training. Put raw explicit transcripts under ignored `data/private_support/` and
keep generated datasets under ignored `outputs/day23/`; do not commit private
inputs elsewhere merely because the loader accepts their paths.

Groups are established before any optional augmentation; no augmentation is
implemented. Conversation IDs, identical normalized user prompts and identical
evidence/target pairs are unioned before seeded splitting. Exact examples are
deduplicated. This prevents the supported duplicate/template cases from leaking
across splits, but does not prove arbitrary semantic paraphrases are independent.
Real datasets need additional manual leakage review. Existing evaluation question
exclusions support literal normalized containment, not semantic similarity.

The actual smoke preparation produced **18 train / 1 validation / 1 test** examples.
These tiny partitions are infrastructure fixtures, not reliable quality estimates.
The trainer tokenizes only train/validation examples; the test partition is not
used for checkpoint selection or training. Separate curated held-out cases cover
policy, product, missing evidence, ambiguity, stock, fulfillment, injection, tone,
conflicting general/product shipping scope, and a synthetic review response.

Prepared directories cannot be silently overwritten. Manifests store source
fingerprints, seed, preprocessing version, split membership/checksums/counts and
accepted/skipped statistics. Reload checks IDs, group/prompt separation, row mapping
and content fingerprints. The final comparison creates an exclusive
`heldout_evaluation.json` admission ledger in the prepared directory. A second test
attempt is rejected, including after a failed first attempt; do development work on
validation instead of deleting the ledger and repeatedly tuning on test results.

The optional [amazon_polarity dataset](https://huggingface.co/datasets/fancyzhx/amazon_polarity)
has `label`, `title` and `content` fields, and is a review/sentiment dataset rather
than support-agent answers. An explicit `--amazon-limit` streams at most 1,000
reviews without downloading the whole dataset. Its derived task is a neutral,
template-generated acknowledgement; sentiment labels never become policy facts.
Those targets are marked synthetic and `review_response`, distinct from real
support records. This limited template is not a high-quality support dataset. The
schema/converter was tested with mocks; no actual Amazon rows were downloaded.

## Formatting, masking and training

The tokenizer's own chat template formats the complete prompt with an assistant
generation prefix. The target is tokenized separately without extra special tokens
and followed by EOS. If there is no chat template, documented `### System/User/
Assistant` role formatting is shared by training and inference. Its template hash
and tokenizer files are saved. Only the final assistant target contributes loss;
system, user, earlier assistant turns and padding receive `-100`. Attention masks
distinguish right padding even when PAD equals EOS.

There is no packing or silent truncation. Examples exceeding the sequence budget
are skipped whole, as are examples with zero target tokens. This avoids broken
JSON answers, missing citations or removed policy context. If all supervised train
or validation examples disappear, training fails before writing a successful
adapter. `masks` reports lengths and masking without printing raw private examples.

Defaults: maximum length 512, batch size 1, accumulation 4, learning rate 0.0002,
20 optimizer steps, seed 42, rank 8, alpha 16, dropout 0.05, `q_proj`/`v_proj`,
evaluation/save every 10 steps. Every target suffix must match actual Linear
modules. PEFT freezes the base; only LoRA parameters enter AdamW. The loop checks
that frozen parameters receive no gradients, clips adapter gradients and rejects
non-finite loss. Validation loss is the mean of per-example losses. Default runs
are bounded by steps; no automatic hyperparameter search or best-test selection
exists. Periodic files are adapter-only snapshots, not resumable optimizer states.

The actual smoke used **2 steps**, accumulation **1**, evaluation every **1**,
save every **2**, float32 CPU and length **512**. It is explicitly not substantive
domain training. No substantive run was attempted on absent genuine transcripts.

## Artifact and inference contracts

The adapter directory contains safetensors weights, PEFT configuration, tokenizer,
logs, periodic adapter snapshots and a manifest with base/revision, configuration,
parameter statistics, environment, data fingerprints/membership, tokenization
skips, runtime and file checksums. Base-model weights stay in the normal ignored
HF cache, not inside the adapter export. Adapter inspection rejects changed files,
unsupported schema, different base identity, non-LoRA configurations, modules-to-save
or pickle/bin weights. Reload uses the resolved base revision and verifies saved
tokenizer format. No dangerous pickle loading or custom remote code is required.

Local inference is deterministic, max 512 new tokens and at most 2,048 total tokens
or the smaller base-model context. Oversized evidence is rejected, not silently
truncated. Failures have sanitized separate model-load/context/generation errors.
The existing GroundedQA validates JSON and source labels, abstains without usable
context and preserves history/text if voice fails. A valid label still does not
prove factual support. The adapter cannot execute tool calls or replace LangGraph
supervision. Raw `generate` output is explicitly labeled ungrounded inspection.

## Reproducible commands

Run from the RetailMind repository root. Use fresh output directories; the recorded
workspace paths below already contain the smoke run and final-test ledger.

```powershell
python -m pip install -r requirements.txt
python -m src.finetuning.day23 prepare --source data/finetuning/synthetic_support.json --output outputs/day23/my_prepared --exclude-eval data/finetuning/heldout_cases.json data/knowledge_base/day20_qa.json
python -m src.finetuning.day23 inspect-data --data outputs/day23/my_prepared
# Model access is opt-in; subsequent commands use the local cache by default.
python -m src.finetuning.day23 inspect-model --allow-model-download
python -m src.finetuning.day23 masks --data outputs/day23/my_prepared
python -m src.finetuning.day23 train --data outputs/day23/my_prepared --output outputs/day23/my_adapter --max-steps 2 --accumulation 1 --eval-every 1 --save-every 2
python -m src.finetuning.day23 inspect-adapter --adapter outputs/day23/my_adapter
python -m src.finetuning.day23 generate --adapter outputs/day23/my_adapter --question "What information would help with an order?" --max-tokens 48
# Reusable development comparison; no test-set tuning:
python -m src.finetuning.day23 compare --data outputs/day23/my_prepared --adapter outputs/day23/my_adapter --split validation --output outputs/day23/my_validation
# Admit a final held-out comparison once; add --api only with valid existing API configuration:
python -m src.finetuning.day23 compare --data outputs/day23/my_prepared --adapter outputs/day23/my_adapter --split test --cases data/finetuning/heldout_cases.json --limit 10 --max-tokens 96 --output outputs/day23/my_final
# Existing real knowledge store, experimental generation; failure is reported honestly:
python -m src.finetuning.day23 ask --adapter outputs/day23/my_adapter --question "What is the return window for unopened items?"
```

Model ID, revision, target modules, precision, device and other bounded settings are
CLI options on training/model/mask commands. For private data, replace the explicit
source with a reviewed ignored JSON file. Use `--amazon-limit 100` to opt into the
optional streaming converter. Configure the existing API environment variables
only when an API comparison is wanted; no new credential namespace exists.

## Measured execution and validation

| Measurement | Observed smoke result |
| --- | --- |
| Trainable / total parameters | 460,800 / 134,975,808 (0.3414%) |
| Adapter weights | 1,858,776 bytes (about 1.86 MB) |
| Optimizer steps | 2 |
| Training-loop duration | 8.898 seconds, including in-loop validation; excludes download/load/preparation |
| Training loss | 1.411535 → 1.368333 |
| Validation loss | 1.803856 → 1.795871 |
| Peak CUDA allocation | Not applicable: no CUDA |
| Reload raw generation | Succeeded, 48 generated tokens in 2.311 seconds; bounded raw output was incomplete prose |
| Final comparison | 10/10 base generations and 10/10 adapter generations |
| Grounded JSON/citation validity | Base 0/9; adapter 0/9; review case not applicable |
| Mean measured generation latency | Base 3.383 s; adapter 3.509 s; same 96-token cap, no warm-up |
| API generations | 0, configuration absent |
| Human tone/factual support scores | Unreviewed; no numeric quality claim |

The adapter reload, actual pretrained generation and final comparisons ran against
the downloaded checkpoint; they were not mocks. Base comparison temporarily
disables the adapter on the same frozen loaded model, preserving the same tokenizer
and messages. This avoids simultaneously holding two base models in limited RAM.
Report timings separate local generation from outer dispatch; first-call dispatch
can include loading, and no steady-state throughput claim is made.

A separate `ask` exercised real cached Day 18 retrieval and actual adapter generation.
The application rejected the completion with `generation_error` rather than
falling back to legacy facts. Its report is recorded under `outputs/day23/reports/`.
Comparison JSON/escaped HTML is under `outputs/day23/final_comparison/`; smoke
weights and logs are under `outputs/day23/smoke_adapter/`. All are ignored by Git.

**17 Day 23 tests and 134 combined Day 18–23 tests passed.** Tests cover preparation,
redaction limitations, groups/exclusions, duplicate and corrupt records, prompt/
target/padding masks, chat templates, oversized/empty supervision, actual PEFT
backpropagation on a tiny randomly initialized Llama, frozen-base preservation,
safe save/reload and generation, incompatible/corrupt adapters, tool-call refusal,
one-time test admission, missing API comparisons, existing RAG citation rejection/
abstention and TTS failure/history. Tiny random-model checks prove plumbing, not
retail capability. `pip check` and `git diff --check` also passed.

```powershell
$env:USE_TF = '0'
$env:RAGAS_DO_NOT_TRACK = 'true'
$env:TOKENIZERS_PARALLELISM = 'false'
python -m unittest discover -s tests -p test_day23_lora.py -v
python -c "import unittest; patterns=['test_day18*.py','test_day19*.py','test_day20*.py','test_day21*.py','test_day22*.py','test_day23*.py']; suite=unittest.TestSuite(unittest.defaultTestLoader.discover('tests',pattern=p) for p in patterns); r=unittest.TextTestRunner(verbosity=1).run(suite); raise SystemExit(not r.wasSuccessful())"
```

## Cost, replacement decision and next increment

No electricity/cloud bill, monetary savings or API pricing estimate was fabricated.
The measurements describe this CPU smoke only; production comparison would require
request volume, hardware cost, serving overhead, warm-up and equivalent answer
quality. Lower loss and small adapter size do not establish cheaper trustworthy
service. No substantive retail improvement is demonstrated by two synthetic-data
steps, and the structural evaluation argues against replacing the default backend.

Privacy review, richer legitimate transcripts, robust deduplication, validation-only
tuning and a new independently governed evaluation would be needed before any
deployment decision. Day 24 can systematize prompt versions and a broader evaluation
harness; this increment does not build that platform. No commit, push, dataset
upload or adapter publication was performed.
