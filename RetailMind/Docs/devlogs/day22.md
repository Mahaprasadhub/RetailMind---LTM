# Day 22 — Multi-Agent Orchestration with LangGraph

## Objective and integration

Day 22 coordinates specialised support, order and inventory agents through a real
LangGraph `StateGraph`. Each specialist reuses the bounded Day 21 LangChain
function-calling agent with a restricted registry. Support calls the existing
Day 19 grounded RAG pipeline and can reuse its Day 20 retrieval strategy. No
second knowledge base, alternate credential namespace or mutation tool was added.

The existing assistant now accepts explicit `mode="orchestration"`. Direct RAG
remains its default; Day 21 single-agent mode, CLIP search, creative features and
optional TTS remain available. The milestone is a local staff/demo assistant that
can coordinate grounded knowledge answers and read-only lookups. It is not a
deployed customer system or a live fulfillment/inventory integration.

## Graph and permissions

```mermaid
flowchart TD
    START --> supervisor
    supervisor -->|validated task| support
    supervisor -->|validated task| order
    supervisor -->|validated task and dependencies| inventory
    support --> supervisor
    order --> supervisor
    inventory --> supervisor
    supervisor -->|finish, clarify, or failure| finalize
    finalize --> END
```

The supervisor uses the existing configured LLM to produce a strict initial plan
and first destination. Later calls return only routing decisions. The plan has at
most six unique tasks, known acyclic dependencies and registered destinations.
Unknown fields, including model-supplied customer scope, are rejected. Each
handoff checks that the destination matches the task, dependencies have terminal
outcomes, and the task has not already been attempted. Repeated handoffs stop
rather than spending calls in a no-progress cycle. A failed parent can be inspected
but supplies no invented identifiers to its dependent task.

| Specialist | Enforced registry | Input |
| --- | --- | --- |
| support | `ask_knowledge` | Bounded product/policy question |
| order | `lookup_order` | Exact invoice ID grounded in user/session text |
| inventory | `lookup_inventory` | Up to three exact stock codes from user/session text or current order line items |

Restrictions apply to the actual LangChain registry, API tool schemas and local
dispatch, not just prompts. The supervisor never executes arbitrary tool names or
model code. Specialist function calls use the existing API adapter and its bounded
HTTP timeouts and sanitized errors. No retries or parallel branches were added.
Before dispatch, order/inventory arguments must also exactly match the active
task's validated invoice or stock-code set. A matching substring or hyphen-delimited
suffix cannot authorize a different lookup. Out-of-task arguments return
`invalid_tool_call` without invoking the service or consuming a tool-call slot.

An inventory task can declare `from_order="invoice"` and
`depends_on=["invoice"]`. Codes then come only from that task's successful order
observations. Every selected code must receive an inventory lookup; missing calls
make the task fail. More than three products or truncated order lines mark coverage
incomplete and prevent an overall completed status. No UCI stock-code-to-SKU
mapping is assumed.

## State and merge contracts

- Frozen request facts contain request ID, session ID, original question and at most
  six bounded recent history turns. Only prior user turns can justify identifiers.
- The supervisor owns the fixed plan, current route and active task.
- Outcomes are keyed by task ID. A reducer rejects overwriting an existing outcome.
- Events and identifier provenance append through reducers. Derived codes identify
  their parent order task; user codes identify the session-text boundary.
- Each outcome preserves the specialist's status, tool trace, RAG sources and any
  error code. Structured results retain original source paths, timestamps and scope.
- A request-local budget counts graph work and nested LLM/tool execution. It is
  shared only within that invocation. No request identifiers or observations are
  stored on the reusable orchestrator.
- Final output includes the plan, pending tasks, outcomes, node sequence, route
  decisions, identifiers, usage, limits, permissions and evidence mappings.

Execution is sequential. There is **no checkpointer** or durable graph resume.
Each question starts a fresh graph; the existing JSON conversation manager passes
bounded same-session history for clarification. Switching sessions excludes the
previous session's identifiers. The conversation manager is a simple local file
store, not a concurrent multi-user database or authentication system.

Host-supplied customer scope stays inside the existing lookup service. Routes,
handoffs and tool arguments cannot widen it. Invoice IDs and session IDs do not
prove authorization. Staff must establish real authorization outside this local
demo before customer deployment.

## Evidence, completion and failures

References are namespaced by specialist and task. For example:

- `[order:invoice:T1]`: exact transaction observation;
- `[inventory:stock:T1]`: inventory observation;
- `[support:policy:T1:S1]`: original RAG passage, retaining `[S1]`, the specialist
  label, exact chunk/document IDs, passage text, source metadata and score.

Final synthesis is deterministic: reuse Day 21's field-based transaction/inventory
formatter and the existing citation-validated RAG response. Supervisor prose is
never used as business facts. Completed evidence survives a later failed
specialist or exhausted budget. Invalid knowledge-source mappings are retained
for inspection but excluded from final policy rendering. Reference validity does
not establish factual entailment; `semantic_support_verified` stays false.

| Status | Meaning |
| --- | --- |
| `completed` | Every planned task succeeded with usable evidence |
| `completed_with_unavailable` | All planned lookups finished, with explicit unavailable/not-found information |
| `partial_complete` | At least one task failed or had incomplete coverage; inspect all outcomes |
| `clarification_required` | Missing/ambiguous identifiers or unresolved scope |
| `completion_blocked` | Supervisor attempted to finish with pending tasks |
| `invalid_route` | Malformed schema, unknown destination, repeated task or unmet dependency |
| `limit_reached` | Shared execution/context budget or LangGraph recursion guard stopped work |
| `configuration_error` | Existing LLM API configuration absent |
| `model_error` | Supervisor API/provider/response failure |

Underlying RAG abstention/configuration/retrieval failures and specialist errors
remain in their outcomes and tool observations. A terminal failure is not silently
reclassified as a successful answer. Completeness is checked against the validated
plan; whether a model's plan captures every nuance of the natural-language request
still needs live routing evaluation and staff review.

Historical transactions never establish shipment status, delivery tracking or
current on-hand stock. Those fields are unavailable unless a legitimate separately
supplied operational snapshot exists. Snapshots retain source and as-of time and
are explicitly not live. Ambiguous snapshot records require clarification rather
than silently choosing one. General and product-specific policy scope stays in the
RAG evidence; orchestration adds no policy precedence rule.

## Workload limits

| Setting | Default |
| --- | ---: |
| admitted supervisor/specialist graph steps | 18 |
| supervisor decisions | 8 |
| total specialist visits | 6 |
| visits per specialist | 3 |
| total tool invocations, including knowledge tool | 8 |
| remote LLM calls, including nested RAG generation | 20 |
| serialized model context bound | 16,000 UTF-8 bytes |
| final answer | 6,000 characters |

Each specialist additionally keeps Day 21's bounds: three model rounds, six tool
calls, 12,000 bytes per observation and a bounded message history. Existing RAG
limits apply as well; its request-local configuration cannot exceed the workflow
context limit. Embedding/reranking computations use the existing retrieval
components' limits; they are not counted as remote LLM calls.

The deterministic finalizer can run after an execution budget is exhausted without
making more API/tool calls. LangGraph's recursion limit is configured to admitted
steps plus four as a secondary guard. State retains at most six task outcomes and
the bounded observations. Final rendering drops whole paragraphs at its output
limit; the full bounded evidence remains in the report. No citation is cut in half.

## Components and dependencies

- [orchestrator.py](../../src/agents/orchestrator.py): executable graph, supervisor,
  handoffs, budgeted RAG client, completion checks and final synthesis.
- [workflow_state.py](../../src/agents/workflow_state.py): strict schemas, frozen
  request facts, reducers, shared budget and client proxy.
- [support_agent.py](../../src/agents/support_agent.py): narrow additions for tool
  allowlists and a pre-invocation budget hook; Day 21 remains backward compatible.
- [support_chatbot.py](../../src/assistant/support_chatbot.py) and
  [assistant_pipeline.py](../../src/assistant/assistant_pipeline.py): explicit mode,
  existing session history and final-response voice integration.
- [day22.py](../../src/agents/day22.py) and [review.py](../../src/agents/review.py):
  CLI and escaped local HTML/JSON reports with handoffs, evidence and usage.
- [workflow_scenarios.py](../../src/agents/workflow_scenarios.py),
  [day22_scenarios.json](../../data/agents/day22_scenarios.json) and
  [test_day22_workflow.py](../../tests/test_day22_workflow.py): transparent scripted
  scenarios and tests exercising the actual graph and services.

`langgraph>=1.2,<2.0` is now an explicit requirement. Installed versions were
LangGraph **1.2.24** and langchain-core **1.8.5**. LangGraph was already available
through earlier dependencies; no new package installation, audio dependency or
model download was needed. The graph follows the official
[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) and
[recursion-limit configuration](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT).

## Reproducible walkthrough

Run from the repository root. Inspect the Day 18 manifest and available Day 21
source files first. Input formats, skipped-record handling and optional CSV/JSON
snapshot schemas remain documented in the [Day 21 devlog](day21.md).

```powershell
python -m pip install -r requirements.txt
python -m src.rag.day18 inspect
python -m src.agents.day22 graph
python -m src.agents.day21 tools

# Offline demonstration: synthetic transactions, scripted routing/function calls.
python -m src.agents.day22 demo
python -m src.agents.day22 evaluate

# Only after supplying your actual local transaction file:
python -m src.agents.day21 inspect --source "data/online_retail_II.xlsx" --limit 10 --currency GBP
python -m src.agents.day21 prepare --source "data/online_retail_II.xlsx" --limit 10000 --currency GBP
python -m src.agents.day21 order --invoice-id YOUR_INVOICE_ID
python -m src.agents.day21 inventory --stock-code YOUR_STOCK_CODE
```

The configured endpoint must support both chat generation and structured tool
calls. Use the existing environment configuration; never put keys in source or
reports. `RETAILMIND_LLM_API_KEY`, `RETAILMIND_LLM_BASE_URL` and
`RETAILMIND_LLM_MODEL` are shared with previous days. Base URL is the existing
OpenAI-compatible API base ending in `/v1`, not a separate agent credential path.
Normal client HTTP timeouts and error sanitization still apply.

After configuration, replace placeholders with actual exact IDs in your prepared
data. These are live API requests, unlike `demo`/`evaluate`:

```powershell
python -m src.agents.day22 ask --question "What is the general return policy?" --session day22
python -m src.agents.day22 ask --question "Look up invoice YOUR_INVOICE_ID" --session day22
python -m src.agents.day22 ask --question "Check inventory for stock code YOUR_STOCK_CODE" --session day22
python -m src.agents.day22 ask --question "Look up invoice YOUR_INVOICE_ID, check inventory for every returned product, and explain the general return policy." --session day22
python -m src.agents.day22 ask --question "Where is my order?" --session clarification
python -m src.agents.day22 ask --question "Look up invoice YOUR_INVOICE_ID" --model-calls 1
# Optional: add --speak --local-files-only when the existing TTS model is cached.
# Optional: --inventory-snapshot path/to/stock.csv --order-snapshot path/to/status.csv
```

`ask` accepts all budget settings as CLI flags, plus prepared/index paths and the
host-controlled scope. Missing explicit prepared paths fail clearly. The default
missing transaction dataset permits policy work but yields unavailable lookup data.
`--local-files-only` applies to retrieval/TTS model access; live LLM calls still
require the configured endpoint. Each ask prints status, evidence and review-page
path. Non-completed/failure outcomes exit nonzero; clarification is an expected
successful command with a non-answer status.

Outputs are ignored under `outputs/day22/`: timestamped report directories contain
review HTML and JSON, demo/evaluation fixtures are explicitly synthetic, evaluation
has its own JSON report, and voice files go under `outputs/day22/audio/`. Open the
printed review page to inspect exact validated arguments, outcomes, routes,
references and budget usage. Optional TTS speaks only the final assembled response;
voice failure preserves stored text/history. The existing TTS service limits replies
to 1,000 characters, so longer final responses remain text with a separate voice
failure rather than silently shortened speech.

## Validation and execution evidence

Routine tests use no model downloads or paid API calls. They execute real LangGraph
conditional edges, LangChain tools and lookup services over synthetic fixtures.
Coverage includes permissions, schema/dependency/cycle rejection, immutable facts
and reducers, namespace/provenance preservation, completion guards, nested RAG
budgets, graph/per-role/global limits, partial failures, missing data, not-found and
ambiguous IDs, prompt-injection boundaries, session isolation, host scope, HTML
escaping and final-response TTS failure/history.

```powershell
$env:USE_TF = '0'
$env:RAGAS_DO_NOT_TRACK = 'true'
python -m unittest discover -s tests -p test_day22_workflow.py -v
python -c "import unittest; patterns=['test_day18*.py','test_day19*.py','test_day20*.py','test_day21*.py','test_day22*.py']; suite=unittest.TestSuite(unittest.defaultTestLoader.discover('tests',pattern=p) for p in patterns); r=unittest.TextTestRunner(verbosity=1).run(suite); raise SystemExit(not r.wasSuccessful())"
python -m src.agents.day22 evaluate
```

- **29 Day 22 tests passed; 117 combined Day 18–22 regression tests passed.**
  `python -m pip check` also passed, and `git diff --check` found no whitespace errors.
  The Day 21 prompt test now checks the preserved system
  prefix because specialists append their actual enforced tool allowlist.
- **24/24 scripted scenarios passed**, checking specialist sequence, workflow
  status, exact validated arguments, observation statuses, pending tasks and evidence
  references. These measure deterministic conformance, not live routing accuracy or
  semantic answer correctness. Expected labels are explicit in the tracked scenario
  file. The ambiguous-invoice scenario expects clarification.
- Offline graph inspection and the all-three-specialist demo ran successfully.
  The generated HTML was opened in the integrated browser and checked for visible
  execution labels, handoffs, unavailable-data wording and source references.
  The demo executed four real tools on synthetic/local boundaries, three specialist
  visits and ten scripted LLM-boundary calls. Result was
  `completed_with_unavailable`, correctly preserving absent stock/fulfillment data.
- A separate real-store smoke loaded the existing Day 18 FAISS knowledge base and
  performed cached sentence-transformers retrieval through the support specialist.
  It retained the real support-policy chunk
  `6f423badececc639db2c31f005e559d18234e6d4eb657f789925dc59270d6b93`, source path,
  document ID and score. Routing, function calls and answer generation were mocked;
  the echoed inspection answer is not a measured customer answer. Report and JSON
  are under `outputs/day22/real_retrieval/` and
  `outputs/day22/real_retrieval_smoke.json`. Five model-boundary invocations were
  counted, including the nested mocked RAG generation.
- No populated live LLM configuration or actual Online Retail II file was available.
  An unconfigured `ask` returned `configuration_error` with zero model/tool calls.
  No live supervisor/function-calling orchestration, real transaction evaluation or
  fresh TTS synthesis is claimed. TTS failure was tested with a mock.

## Limitations and next increment

### Completion audit — 2026-12-02

The existing implementation was inspected and extended rather than duplicated.
The audit added exact task-argument enforcement before tool dispatch, rejection of
duplicate inventory tasks whose codes merely change order, and lazy RAG setup for
order/inventory specialists. New regression tests prove that a suffix such as
`A` cannot replace requested stock code `SYN-A`, that order-only workflows do not
initialize RAG, and that reversed duplicate stock sets cannot create no-progress
tasks. LangChain **1.5.2**, langchain-core **1.8.5** and LangGraph **1.2.24** were
confirmed in the installed environment. The combined regression suite and all
24 scripted evaluation scenarios were rerun; the all-three-specialist demo was
regenerated. API environment configuration remained absent.

No live routing/answer-quality metric, automatic semantic entailment verification,
durable workflow checkpointing, production authentication or concurrent customer
session store is implemented. Instruction-like content stays in data fields and
cannot expand the code-level tool registry; prompts alone do not guarantee a model
will ignore every injection. The route plan and policy factual support still need
human/live evaluation. Completed/failed task evidence is available for review.

Day 23 can explore retail-domain LoRA adaptation separately. This increment adds
no training, agent writes, purchases, cancellations, refunds or stock modifications.
No commit or push was performed.
