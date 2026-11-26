# Day 19 — RAG Pipeline: Grounded Q&A

## Objective and integration

Day 19 makes retrieval-grounded Q&A the default support-answer path. It reuses
Day 18's persisted FAISS store and LangChain retriever, prepares bounded source
context, invokes the existing LLM API client, and checks the response schema and
source labels. Staff can inspect the selected passages, cited evidence and exact
source provenance. This is an integration milestone; factual correctness still
requires evaluation and human review.

No new dependency, vector backend, embedding model or API configuration namespace
was introduced. Day 17 CLIP catalog search remains available separately. Day 18
corpus building, persistence and retrieval evaluation remain unchanged.

## Implementation

- [grounded_qa.py](../../src/rag/grounded_qa.py): reusable `GroundedQA`, LangChain
  Runnable sequence, grounded system prompt, context packing, citation/schema
  validation and explicit failure/abstention results.
- [llm_client.py](../../src/assistant/llm_client.py): reuses the existing client
  and adds role-preserving `generate_messages()`, sanitized typed errors, bounded
  connect/read timeouts, redirect rejection and incomplete-response checks.
- [support_chatbot.py](../../src/assistant/support_chatbot.py): default RAG mode,
  explicit retrieval-only/legacy modes, session/history handling and voice gating.
- [assistant_pipeline.py](../../src/assistant/assistant_pipeline.py): preserves
  the public support helper and exposes mode, index, filters and reusable services.
- [day19.py](../../src/rag/day19.py): `ask` and `evaluate` CLI commands, optional
  voice, source filters, budgets, model-cache options and report generation.
- [qa_evaluation.py](../../src/rag/qa_evaluation.py): separates source retrieval,
  structural completion validation, gap abstention and manual semantic review.
- [day19_questions.json](../../data/knowledge_base/day19_questions.json): nine
  transparent customer/staff questions grounded in the actual corpus or explicitly
  labeled as missing/ambiguous coverage.
- [review.py](../../src/multimodal/review.py): extends the existing local report
  renderer with RAG status/mode, source labels, cited/supplied indicators, exact
  passages, chunk/document IDs, source paths and existing audio controls.
- [test_day19_qa.py](../../tests/test_day19_qa.py): mocked retriever/API checks
  for grounding, context limits, citations, failures, history, voice and evaluation.

## Chain and evidence handling

The LangChain sequence is:

```text
question -> Day 18 retrieval -> bounded whole-passage context
         -> grounded chat prompt -> configured LLM client -> structured result
```

The chain's `retrieve`, `prepare_context`, `generate` and `finalize` methods can be
tested separately. The Day 18 BaseRetriever adapter preserves row/chunk mapping
and scoring. Source freshness is rechecked for each RAG request while the loaded
FAISS index and embedding service are reused. Initial store loading retains Day
18 schema, checksum, dimension and model-compatibility checks. Recreate the
assistant after rebuilding to switch from its cached generation to the new store.

Source-type and product-ID filters are supported. Day 19 top-k is bounded to 1–20;
duplicate chunk IDs are included once. Malformed/empty passages or missing source
provenance produce a retrieval failure rather than being passed to generation.

Labels such as `[S1]` are assigned to the selected context in retrieval order.
Labels are stable within that response, not permanent IDs across questions.
Permanent chunk/document IDs accompany each label. Context packing keeps whole
passages: oversized items are omitted, their IDs are recorded, and smaller later
passages may still fit. No passage is silently cut into a misleading partial quote.

Result fields distinguish:

- `retrieved_passages`: all returned evidence before context packing.
- `context_passages`: whole passages selected and labeled for this request.
- `dropped_chunk_ids`: passages omitted by the budget.
- `supplied_passages`: selected passages passed to the generation client when an
  actual generation attempt occurs; empty for retrieval-only/configuration failure.
- `citations`: supplied passages whose labels occur in an accepted answer.
- `generation_attempted` and `completion_received`: separate API-attempt and
  received-output flags. A timeout does not establish whether the server received
  the request, so supplied passages describe client input rather than confirmed
  remote delivery.

## Prompt and validation limits

The prompt requires answers only from supplied evidence, source labels for factual
claims, clarification/abstention for missing or ambiguous evidence, and explicit
handling of conflicting scopes. Product-specific and general policies must not be
silently substituted for one another or reconciled using an invented priority.

System instructions are a fixed LangChain SystemMessage. Question, source text,
metadata and bounded history are JSON data inside a separate human message.
Retrieved instructions and prior assistant claims cannot change the constructed
system message. Tests check this role separation, including instruction-like
source text and fake system-role history. This does not prove that every remote
model will resist every prompt-injection attempt.

The LLM must return one JSON object with exactly `status` and `answer`; permitted
model statuses are `answered` and `insufficient_evidence`. Answers must be nonempty
and no longer than 6000 characters. Answered responses require at least one exact
supplied citation. Unknown labels, grouped/ranged citations, incorrect casing,
unclosed brackets, missing citations and invalid JSON/schema are rejected.
The format reserves square brackets for source labels. Rejected raw model output
is not shown as an answer or stored in conversation history.

**Citation validation checks syntax and label membership only.** It does not
verify claim-to-passage entailment, completeness of citations, factual accuracy,
or correct conflict resolution. `semantic_support_verified` remains false even
for status `answered`; that status means structurally accepted generation, not
automatically proven groundedness. The tests deliberately demonstrate that a
false claim with an existing label passes this structural check. Staff should
inspect the evidence; semantic grading is not falsely represented as implemented.

No-context results abstain before generation. A model-reported insufficient-evidence
response is converted to a canonical clarification/abstention message rather than
exposing an unchecked rationale as fact. No universal cosine cutoff or score-based
answerability claim is used.

## Workload budgets

Defaults are an 8000-byte cap for serialized source context, input allowance 8192,
512 reserved output tokens, and up to 1500 bytes of history from the latest four
eligible user/assistant turns. The application counts the complete serialized
chat messages in UTF-8 bytes, adds 128 units of message overhead and reserves the
requested output-token allowance. This is conservative for byte-level tokenizers;
it is **not an exact token count or universal guarantee for arbitrary providers**.
Configure the allowance below the remote model's supported context window.

The current question and fixed system instructions take priority. Entire history
turns are omitted if necessary; a question that cannot fit fails clearly. Whole
passages are then selected within both source-context and total input budgets.
The report records actual message bytes and output reservation. Questions accept
1–4000 characters and must also fit the Day 18 embedding model's token limit.
The API client bounds requested output to 2048 tokens, rejects oversized/empty
completion text and rejects API responses marked as length-truncated.

## Status and compatibility behavior

| Status | Meaning |
| --- | --- |
| `answered` | Received JSON answer passes schema and citation-label checks; semantic support remains unverified. |
| `insufficient_evidence` | No usable context, or the model explicitly abstained; canonical clarification text is returned. |
| `retrieval_error` | The store, sources, embeddings or retrieved provenance could not be used. No generation fallback. |
| `configuration_error` | Usable context exists but a configured LLM client is unavailable. No API call. |
| `generation_error` | API/network/authentication/rate-limit failure, exhausted context budget or rejected completion. |
| `retrieval_only` | Evidence inspection only; no generated Q&A answer. |
| `legacy_answer` | Explicit legacy support path; not Day 19 RAG. |

The public `SupportChatbot.answer_question()` and `ask_support_bot()` methods now
default to RAG. `use_llm=False` no longer selects the old responder; that argument
is retained for explicit legacy-mode compatibility. Use `mode="legacy"` to request
the older rule-based/optional old-LLM behavior. RAG failures never call it.
Legacy knowledge loading is lazy, so default RAG requests cannot create the old
sample knowledge files as a side effect.

Earlier Day 14/17 tests that specifically verify the old rule-based reply now set
`mode="legacy"`. New tests cover default RAG behavior, avoiding a silent change in
what those older tests measure. The Day 17 support CLI also exposes `--mode` and
honors its existing device/cache settings for RAG. Its CLIP search mode is unchanged.

Conversation sessions continue storing the question and final user-facing answer
or failure status message. Model/history objects remain reusable within a running
assistant. Optional TTS speaks only accepted answers or canonical abstentions in
RAG mode. It skips configuration/retrieval/generation failures and retrieval-only
results. TTS failure preserves successful answer text, citations and history.
Explicit legacy voice behavior remains available but carries the legacy label.

## API configuration and execution

The existing configuration keys are reused:

```text
RETAILMIND_LLM_API_KEY
RETAILMIND_LLM_BASE_URL
RETAILMIND_LLM_MODEL
```

Set them in the shell using actual provider-approved values. The base URL should
identify the API version root; the client appends `/chat/completions`. The existing
model default remains available, but a configured provider must support the chosen
model, system/user messages and the existing chat-completions request format.
The client does not automatically read `.env`; the checked-in example contains no
secret. No duplicate OpenAI/other-provider credential names were added.

The request has a configurable 1–120 second read timeout and a connect timeout
capped at 10 seconds, with no application retries. Redirects are rejected so the
final API URL must be configured directly. Authentication errors, rate limits,
network failures and malformed API responses receive sanitized codes/messages;
response bodies, request URLs and credentials are not included in those errors.

From the repository root:

```powershell
$env:USE_TF = "0"  # optional for this PyTorch workflow

# 1. Verify the existing Day 18 store; build it first if it is absent/stale.
python -m src.rag.day18 inspect

# 2. Inspect evidence without configuring or calling an LLM.
python -m src.rag.day19 ask --question "What is the return window?" --mode retrieval_only --source-type policy --local-files-only

# 3. Export RETAILMIND_LLM_* using your provider's actual credentials/model.
# 4. Ask a grounded question and open the printed review_page.
python -m src.rag.day19 ask --question "Does the Smart Speaker support stereo pairing?" --local-files-only

# Product-specific retrieval and optional spoken final answer.
python -m src.rag.day19 ask --question "What is the Fitness Tracker return window?" --product-id SKU-1002 --speak --local-files-only

# Missing coverage: assess actual model abstention only with valid API configuration.
python -m src.rag.day19 ask --question "What customs duty applies to a shipment to Japan?" --local-files-only

# Deterministic empty-context abstention, without an LLM call.
python -m src.rag.day19 ask --question "What is the policy for NOT-IN-CATALOG?" --product-id NOT-IN-CATALOG --local-files-only

# Evaluate evidence without an LLM, then evaluate real Q&A after configuration.
python -m src.rag.day19 evaluate --retrieval-only --local-files-only
python -m src.rag.day19 evaluate --local-files-only

# Explicit historical behavior, if needed.
python -m src.rag.day19 ask --question "What is the return window?" --mode legacy
```

`--local-files-only` controls local embedding/TTS weights, not the LLM API: normal
RAG mode still needs its configured endpoint. Day 19 ask/evaluate returns nonzero
on configuration, retrieval or generation failures while saving a reviewable result.
Model abstention is a handled result. CLI help exposes index, top-k, source filters,
context/output budgets, timeout, device, output paths and session settings.

Python callers can reuse `GroundedQA` directly or inject it into `SupportChatbot`.
Reuse the chatbot/QA instance for repeated turns; helper calls that create new
objects should receive a reusable `rag_assistant` when model reuse matters.

## Reports and evaluation

Generated files are under ignored `outputs/day19/reports/`, `outputs/day19/audio/`
and any explicitly chosen local smoke directory. Result pages display mode/status,
answer, selected source labels, cited/supplied indicators, exact passages and
provenance. JSON includes the distinction between retrieved, selected and supplied
evidence. Audio uses the existing embedded WAV player and separate download link.

The nine-case set covers two product features, general and product-specific return
policies, refund timing, absent customs information, an ambiguous product question,
conflicting general/Tracker shipping windows, and an explicitly empty filtered
context. Expected answerability and source/content selectors are checked in.
Evaluation resolves selectors to exact chunk IDs against the loaded corpus.

Retrieval source coverage measures the fraction of resolved source-labeled cases
retrieving every expected selector at top-k. Structural completion validation
counts schema/label checks passing among received completions. Gap abstention is
reported only for evaluated answered/insufficient-evidence gap cases in generation
mode; API/configuration failures are excluded and the denominator is shown.
Retrieval-only runs report no LLM abstention or completion-validation rate.
Conflict handling, factual support and completeness require manual review.

## Verification performed

```powershell
$env:USE_TF = "0"
python -m unittest discover -s tests -p 'test_day1[4789]*.py' -v
python -m compileall -q src/rag src/assistant src/multimodal tests/test_day19_qa.py
git diff --check
```

The focused tests mock expensive retrieval/generation boundaries and HTTP calls.
Day 18 regression checks use real FAISS persistence with mocked embeddings.
They test source labels, malformed/unknown/missing citations, JSON rejection,
whole-passage budgets, multibyte limits, history/role separation, conflict prompt
instructions, stale-source failure, no legacy fallback, API error sanitization,
conversation persistence and voice failure isolation.

**All 68 selected Day 14/17/18/19 tests passed, including 27 Day 19 tests.** Python
compilation and `git diff --check` passed. Earlier rule-based assertions were
retained under explicit legacy mode; new checks verify the RAG default separately.

Separate integration checks used **real Day 18 FAISS retrieval and real cached
sentence embeddings**. The nine-case retrieval-only run returned eight
`retrieval_only` results and one deterministic empty-context abstention. All six
source-labeled cases resolved and retrieved their required sources at top-k=3.
This is a three-chunk corpus, so that coverage is a wiring check, not production
retrieval quality. Completion-validation and LLM-abstention metrics were null.
The report is under `outputs/day19/reports/3a6bb7e9854b4881af1b48b9be4f2cf4/`.

No LLM API key, endpoint or model environment setting was present, and no populated
`.env` file was found. A normal RAG request correctly returned
`configuration_error`, `generation_attempted=false`, and no supplied-to-generation
passages. **No live LLM API request or live hallucination/abstention evaluation
was performed or claimed.**

A separate real-retrieval/mock-generation smoke run produced a structurally valid
speaker answer with `[S1]`, using an explicitly injected test client. Its report
visibly says `mock_generation_smoke`, not live API generation, and was opened in
the integrated browser. It is under `outputs/day19/smoke/efd9caf913714ba39d768195f56738d2/`.

The deterministic no-context abstention was also synthesized using the cached
English VITS service into a real 16 kHz mono WAV of **8.608 seconds**. This verifies
voice on a canonical final response without inventing an LLM answer. The existing
TTS model's noncommercial-license limitation still applies as documented on Day 17.

## Remaining scope

Citation membership and fixed prompt hierarchy are implemented, but neither
semantic entailment checks nor universal prompt-injection immunity is claimed.
Remote API compatibility, model adherence, actual conflict handling and quality
on a larger corpus require live evaluation with valid configuration. Reranking,
hybrid search and advanced quality measurement remain for Day 20. No autonomous
agents, new database backend, commit or push were added.

## References

- [LangChain RunnableLambda](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda)
- [LangChain ChatPromptTemplate](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
