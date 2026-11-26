# Day 20 — Advanced RAG: Hybrid Retrieval, Reranking and Evaluation

## Objective and result

Day 20 adds configurable lexical/vector retrieval and cross-encoder reranking to
the existing Day 19 LangChain RAG pipeline. It provides a fixed development/test
evaluation set, measured retrieval comparisons, explicit RAGAS judge integration,
and a persisted selection tied to its evidence and source store.

The actual development measurements selected **vector-only retrieval**. Reranking
tied it on the declared metrics; the predefined tie-break prefers the simpler
strategy. Hybrid-only performed worse on this small corpus. The frozen vector
configuration was evaluated once on held-out questions and scored lower than on
development. These findings do not establish production readiness or improved
answer quality. No generation API or live RAGAS judging was available.

## Implementation map

- [advanced_retrieval.py](../../src/rag/advanced_retrieval.py): validated retrieval
  configuration, cached BM25-style lexical statistics, reciprocal rank fusion,
  strict/degraded failure reporting and a lazy reusable CrossEncoder reranker.
- [grounded_qa.py](../../src/rag/grounded_qa.py): optional retrieval-strategy
  injection, candidate/ranking diagnostics and separate generation timing. The
  original vector-only path, grounding prompt, citation checks and voice/session
  behavior remain available.
- [experiments.py](../../src/rag/experiments.py): split validation, source-label
  resolution, metrics, bounded comparisons, predefined selection and config reload.
- [ragas_judge.py](../../src/rag/ragas_judge.py): version-bound RAGAS adapters
  using the existing LLM client and local sentence embeddings; explicit sample
  caps, metric failures and no implicit provider fallback.
- [day20.py](../../src/rag/day20.py): ask, development comparison, persisted
  selection, one-time held-out admission and HTML/JSON comparison reports.
- [day19.py](../../src/rag/day19.py): optional `--retrieval-strategy` flag without
  changing the original default baseline.
- [day20_qa.json](../../data/knowledge_base/day20_qa.json): seven development and
  seven held-out questions, references, answerability labels and source selectors.
- [test_day20_rag.py](../../tests/test_day20_rag.py): deterministic retriever,
  reranker/generation/judge mocks, actual RAGAS adapter/metric construction, and
  persistence/selection tests without paid calls.
- [review.py](../../src/multimodal/review.py): displays the actual score type so
  RRF scores and cross-encoder logits are not mislabeled as cosine similarity.

## Dependencies and compatibility

The only new direct evaluation library is `ragas>=0.4.4,<0.5`. Installed RAGAS is
**0.4.4**. Its dependencies include datasets, LangChain integrations and API SDKs;
their installation does not enable generation/judge calls or introduce agent
features into RetailMind.

The first resolver pass selected huggingface-hub 2.5.0, incompatible with the
existing Transformers 4.57.6/Diffusers stack. Compatibility constraints were added
to [requirements.txt](../../requirements.txt): `huggingface-hub>=0.34,<1.0` and
`datasets>=4.0,<5.0`. The corrected environment uses huggingface-hub **0.36.2** and
datasets **4.8.5**. `python -m pip check` reports no broken requirements.

Lexical retrieval uses the existing Python standard library (`Counter`, regex and
math) inside the LangChain pipeline, so no lexical-search package was added.
Cross-encoder inference reuses sentence-transformers **5.7.0**, PyTorch and the
existing Hugging Face cache. No additional vector database or generation client
was introduced.

## Retrieval and fusion

The reusable `RetrievalConfig` supports:

- `vector`: Day 18 vector retrieval, preserving original cosine ranking.
- `hybrid`: BM25-style keyword retrieval plus vector search, merged with RRF.
- `reranked`: hybrid candidate fusion followed by cross-encoder reranking.

Lexical tokenization lowercases and extracts alphanumeric terms; SKU-1001 is
searchable through its SKU/numeric terms. BM25 statistics use the loaded corpus,
with k1=1.5 and b=0.75. Zero lexical matches return no lexical candidates, not a
failure. Both branches apply identical source-type/product-ID filters and retain
the exact original chunk IDs and source metadata.

For each candidate, weighted reciprocal rank fusion computes:

```text
vector_weight / (rrf_k + vector_rank)
  + (1 - vector_weight) / (rrf_k + lexical_rank)
```

Only branches containing the candidate contribute. Defaults are equal weights,
rrf_k=60 and ten candidates per branch. Candidates are deduplicated, with the best
rank retained within each branch. Raw cosine/BM25 scores are retained separately;
they are never directly averaged. Equal fusion/reranker scores use chunk-ID order.

Each branch count accepts 1–100, merged candidates are capped at 1–100 (default
30), and final top-k accepts 1–20. A branch failure stops retrieval by default.
`--allow-degraded` permits the surviving branch explicitly and records degraded
status; degraded comparisons cannot produce a completed configuration selection.
An empty successful branch is distinct from a failed branch. Reranker failure
always produces a retrieval failure, not a silent successful fallback.

## Cross-encoder details

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`, resolved in the real smoke run to
revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. It processes question–passage
pairs jointly and returns raw logits with an identity activation. Higher scores
rank first; logits are not probabilities, confidence or answerability guarantees.

The model loads lazily and is reused. Inference uses float32, PyTorch inference
mode and batches of eight by default, configurable from 1–32. CPU and CUDA are
supported; unavailable CUDA requests fail clearly. The pair limit defaults to 512
tokens and is bounded by the actual tokenizer capacity. Every pair is tokenized
with special tokens before inference. Overlong pairs are **rejected**, not silently
truncated. Shorten the query or rebuild smaller chunks when necessary.

Metadata preserves vector/lexical ranks and scores, fusion rank/score, reranker
rank/score and original provenance. The pipeline separately records fused
candidates, all reranked candidates, final retrieved passages, context-budget
selection, and evidence supplied to generation. Citation labels are assigned only
after final ranking and context packing, so `[S1]` refers to the actual first
supplied passage. The Day 19 answer generator is reused rather than duplicated.

## Baseline and experimental discipline

The original Day 19 CLI default remains unchanged. Optional advanced retrieval can
be selected there or through the Day 20 CLI. The experiment's vector-only arm uses
the same FAISS search/order and fixed candidate cap; it is not reranked.

All comparison arms used the same Day 18 build
`7ed88bde1a3c4022a1479ade45cfde08`, embedding model/revision, evaluation split,
source filters, Day 19 system prompt, 8000-byte context limit, 8192 input allowance,
512 reserved output tokens, temperature 0 and no history. The generation model
setting and prompt hash are recorded even when generation is disabled. Diagnostic
retrieval metadata remains inspectable; selected-context coverage measures the
passages that actually fit the shared budget.

Final top-k was fixed at **1** for the development comparison and the frozen
held-out evaluation. The store has only three chunks, so top-k=3 would retrieve
almost the entire corpus and obscure ranking differences. The ordinary Day 19
default remains top-k=3; using the selected Day 20 configuration restores its
evaluated top-k=1 unless the caller explicitly overrides it for exploration.

The dataset contains seven development questions (five source-labeled cases and
two coverage/ambiguity gaps) and seven held-out questions (five source-labeled and
two coverage gaps). It covers feature paraphrases, exact SKUs, general/product
policies, refund timing, shipping-scope conflicts, missing customs/exchange/stock
facts and an unspecified product. References are grounded in the existing corpus;
selectors resolve to exact chunk IDs and copied source passages in each report.
Unresolved labels are reported and block completed selection.

Before evaluation, the selection rule was fixed as:

1. Maximize development mean source coverage.
2. Then maximize development MRR.
3. Exact ties prefer vector, hybrid, reranked, then canonical parameter JSON.

Latency and held-out/judge scores do not select this retrieval configuration.
Mock/unverified, degraded, unresolved or failed comparisons save a pending
selection with a baseline configuration rather than claiming a measured winner.
Real completed retrieval measurements can select a config even when answer/judge
quality remains unmeasured; the recorded selection basis says so explicitly.

The saved selection includes parameters, top-k, experiment evidence, source build
and embedding identity, prompt/dataset hashes and held-out status. Loading checks
store/model identity, dataset/prompt freshness and the comparison evidence hash.
When reranking wins, its resolved model revision is pinned. The active selection
was reloaded and used by the real assistant CLI successfully.

Held-out admission is recorded before execution. The same selection refuses a
second held-out invocation, including after a failed admitted run. This supports
one-shot evaluation, not a cross-process experiment-management service. Local
single-writer use is assumed. Repeatedly selecting new configs after inspecting
test results would still violate the experimental protocol and is not endorsed.

## Metrics and measured results

For each resolved labeled case:

- Hit@k: at least one expected chunk is in the final top-k.
- Source coverage: fraction of expected source selectors represented. The
  shipping-conflict case needs both product and general-policy sources, so a
  one-passage result can cover only half its selectors.
- MRR@k: reciprocal rank of the first expected chunk in the final top-k, or zero.
- Candidate and final-context coverage: the same selector coverage before final
  ranking and after context-budget packing, respectively.

Coverage/ambiguity gaps are not assigned invented relevant chunks. Their results
and generation/abstention statuses are retained separately. These retrieval
metrics do not measure whether an answer is faithful or whether a gap should be
answered.

### Actual CPU development comparison

Seven dev questions, five resolved source-labeled cases, final top-k=1:

| Strategy | Hit@1 | Source coverage | MRR@1 | Candidate coverage | Final-context coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector baseline | 1.00 | 0.90 | 1.00 | 1.00 | 0.90 |
| Hybrid RRF | 0.80 | 0.70 | 0.80 | 1.00 | 0.70 |
| Hybrid + cross-encoder | 1.00 | 0.90 | 1.00 | 1.00 | 0.90 |

There were no unresolved labels, failed retrievals or degraded branches. Vector
and reranked tied; the rule selected **vector**. Hybrid-only did not improve this
tiny development set, and reranking did not improve the declared metrics over
the vector baseline. References/labels were not changed after measurement.

Recorded mean branch times per dev question were approximately:

| Arm | Vector phase | Lexical phase | Reranking phase |
| --- | ---: | ---: | ---: |
| Vector | 1.463 s | not used | not used |
| Hybrid | 0.0167 s | 0.000122 s | not used |
| Reranked | 0.0143 s | 0.000081 s | 0.504 s |

These sequential timings include cold model initialization in the first applicable
phase; later arms share the warmed embedding model. They are diagnostic timings,
not a controlled throughput benchmark or proof that hybrid makes embeddings
faster. Generation and judge phases were not executed. Current reports include
explicit generation status counts, null means for unexecuted phases, and per-metric
judge counts; the initial evidence report recorded zero generation time because
there were no generation calls.

### Frozen held-out result

The selected vector config was evaluated **once** on seven held-out questions,
including five resolved source-labeled cases. Hit@1, source coverage and MRR@1
were all **0.60**; candidate coverage was **1.00**, and final-context coverage
**0.60**. No retrieval error or unresolved label occurred. The lower held-out
score was recorded without retuning or replacing the selection. It demonstrates
the limits of this small selection exercise, not readiness to ship.

## RAGAS answer-quality integration

Installed RAGAS 0.4.4 APIs were inspected and exercised locally before integration:
`BaseRagasLLM`, `BaseRagasEmbeddings`, `SingleTurnSample`, `Faithfulness` and
`ResponseRelevancy`. The supported 0.4 adapter interface is deprecated in favor of
newer collections APIs, so the dependency is version-bounded rather than claiming
forward compatibility. Adapter and actual metric construction are tested without
network calls.

The judge adapter calls the existing sanitized `LLMClient`, reusing
RETAILMIND_LLM_API_KEY/BASE_URL/MODEL. An explicit `--judge-model` can choose a
different model with the same configured endpoint/credentials. Judge embeddings
reuse the loaded local sentence embedding service. No implicit OpenAI credential
lookup or external embedding provider is selected by this integration.

RAGAS maps `user_input` to the question, `response` to the exact final answer,
`retrieved_contexts` to **only the exact passages supplied to generation**, and
`reference` to the curated reference. Faithfulness and answer_relevancy have
separate scores/failures/timings. Answer relevance uses strictness=1 to bound judge
work. Run config uses one worker, timeout 60 seconds and max_retries=1; the existing
API client has no application retries. Model, embedding settings, RAGAS version
and input mapping are recorded. RAGAS telemetry is disabled for the adapter.

Both `--generate` and `--judge` must be explicit for judged comparisons. Judge
calls can incur API cost. Default sample cap is five across the comparison,
configurable from 1–50; later samples are marked skipped. Abstentions, missing
configuration, generation/retrieval failures, nonfinite metrics and judge errors
are reported distinctly. Metric summaries average completed scores only and show
their denominator/failure counts. No unavailable score is replaced by a heuristic.

No LLM API key/base URL/model environment configuration was available. Consequently
**no live answer generation, faithfulness measurement or answer-relevancy judging
was performed**. Actual real retrieval/reranking is distinguished from mocked
adapter tests. The answer-quality comparison remains pending valid API setup.
RAGAS results, when available, are conditional diagnostic estimates rather than
proof of factual correctness, security or production reliability.

## Reproducible walkthrough

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m pip check
$env:USE_TF = "0"

# Verify the existing persisted source store.
python -m src.rag.day18 inspect

# Inspect retrieval modes without any LLM generation or judging.
python -m src.rag.day20 ask --question "Does SKU-1001 support stereo pairing?" --strategy vector --top-k 1
python -m src.rag.day20 ask --question "Does SKU-1001 support stereo pairing?" --strategy hybrid --top-k 1
python -m src.rag.day20 ask --question "Does SKU-1001 support stereo pairing?" --strategy reranked --top-k 1

# Compare the fixed dev split and persist the evidence-backed selection.
python -m src.rag.day20 compare --top-k 1 --device cpu

# Use the selected configuration in the existing grounded assistant.
python -m src.rag.day20 ask --config outputs/day20/selected_config.json --question "What is the return window?" --local-files-only

# Admit one held-out run on this frozen selection. It refuses a second invocation.
python -m src.rag.day20 heldout --local-files-only

# Existing Day 19 CLI can opt into a Day 20 strategy; omission preserves its baseline.
python -m src.rag.day19 ask --question "What is the return window?" --mode retrieval_only --retrieval-strategy reranked
```

In this workspace the selected configuration has already completed its held-out
run. Inspect the saved report rather than rerunning it. Model downloads happen
only when a needed model is absent; use `--local-files-only` once caches exist.
It controls local embedding/reranker/TTS model access, not the configured LLM API.

After configuring the existing RETAILMIND_LLM_* settings, live answers and an
explicit, separately named answer/judge experiment can be requested:

```powershell
python -m src.rag.day20 ask --strategy reranked --question "What is the Fitness Tracker warranty?" --generate

# This can make paid generation AND judge calls; it does not overwrite the original selection.
python -m src.rag.day20 compare --generate --judge --judge-limit 15 --selection outputs/day20/judged_dev_config.json
```

That second comparison still selects by the declared retrieval criterion; judge
scores inform review, not a silently changed selection rule. Held-out generation
mode/model must match its development experiment. Do not repeatedly inspect the
same test split to tune the new experiment.

## Outputs, tests and limitations

Generated configurations, reports, audio and evaluation state are ignored under
`outputs/day20/`; model weights remain in the external Hugging Face cache.
Relevant actual local artifacts:

- `outputs/day20/selected_config.json`: selected vector config, evidence hashes
  and completed held-out state.
- `outputs/day20/reports/8c587007eeb24aa69a5c6e50961e02e4/`: real dev comparison.
- `outputs/day20/reports/455c3a9450654efe8e982cf88189c567/`: one-time held-out result.

The dev HTML report was opened in the integrated browser and links to individual
evidence pages and full comparison JSON. A fresh process loaded the selection,
validated its store/dataset/evidence, and used it through the assistant CLI.

**All 117 discovered tests passed, including 20 Day 20 tests.** The complete suite
also exercised earlier demand/vision/NLP/assistant/marketing work after dependency
changes. Some existing TensorFlow tests emitted nonfatal warnings but passed.
Focused Day 20 tests were also rerun with actual RAGAS adapter/metric construction,
mocked score calls and a guard against real API calls. Python compilation,
whitespace checks and dependency checks passed.

```powershell
$env:USE_TF = "0"
$env:RAGAS_DO_NOT_TRACK = "true"
python -m unittest discover -s tests -p 'test_day*.py' -v
python -m compileall -q src/rag tests/test_day20_rag.py
git diff --check
python -m pip check
```

Real smoke checks used CPU sentence embeddings, native FAISS, lexical search and
the actual cross-encoder. The corpus still contains only three chunks and no
Fashion dataset was added. Missing/ambiguous coverage and conflict handling need
live answer evaluation. Larger datasets, GPU behavior, calibrated answerability,
reranker fine-tuning and production performance remain unverified. No Day 21
agents or order/inventory tools were added. No commit or push was performed.

## References

- [Sentence Transformers CrossEncoder API](https://sbert.net/docs/package_reference/cross_encoder/model.html)
- [RAGAS LLM adapters](https://docs.ragas.io/en/stable/references/llms/)
- [RAGAS metrics](https://docs.ragas.io/en/stable/references/metrics/)
