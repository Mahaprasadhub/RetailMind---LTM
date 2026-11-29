# Day 21 — AI Agent: Read-Only Order and Inventory Tools

## Objective and integration

Day 21 adds one bounded tool-calling support agent. It can look up exact invoices,
inspect inventory information when supplied, and call the existing grounded RAG
assistant for product/policy evidence. A combined request can use several tools.
The original RAG default, CLIP catalog search and earlier creative modules remain
available. No multi-agent orchestration or order-changing action was introduced.

## Data reality and execution boundary

No local Online Retail II dataset or populated LLM API configuration was available.
The [UCI source](https://archive.ics.uci.edu/dataset/502/online+retail+ii) describes
historical retail transactions and supplies an XLSX workbook. Its documented
fields include invoice/stock identifiers, descriptions, quantities, invoice dates,
unit prices, customer IDs and country. Cancellation-prefixed invoices and negative
quantities are historical indicators; the source does not supply a live delivery
tracking or inventory balance service. Prices are documented in sterling; currency
must nevertheless be supplied explicitly for input files without a currency column.

The implementation therefore returns recorded transaction information and marks
fulfillment/current inventory unavailable unless a separate operational snapshot
is supplied. Historical positive/negative quantities are never subtracted into a
claimed stock balance. Supplied snapshots retain their as-of time and are explicitly
not live. No whole dataset was downloaded automatically and no operational facts
were invented to fill missing fields.

## Components

- [transactions.py](../../src/agents/transactions.py): bounded CSV/XLSX streaming,
  field aliases, identifier/date/quantity/price validation, provenance, reporting,
  prepared JSON checksums and source freshness checks on reload.
- [lookups.py](../../src/agents/lookups.py): reusable read-only lookup services,
  ambiguity detection, host-supplied customer filtering and optional as-of snapshots.
- [tools.py](../../src/agents/tools.py): LangChain StructuredTool definitions,
  strict Pydantic argument models and an adapter over the existing RAG assistant.
- [support_agent.py](../../src/agents/support_agent.py): bounded LangChain Runnable
  tool-calling loop, registry dispatch, identifier provenance checks, result/reference
  validation and controlled lookup summaries.
- [llm_client.py](../../src/assistant/llm_client.py): structured tool turns added
  to the existing client, sharing API configuration, HTTP behavior and sanitized
  errors with normal RAG generation.
- [support_chatbot.py](../../src/assistant/support_chatbot.py): optional agent mode,
  existing session/history handling and final-response TTS integration.
- [day21.py](../../src/agents/day21.py): preparation, inspection, direct lookups,
  schema inspection, agent/RAG requests, synthetic demo and scripted evaluation.
- [review.py](../../src/agents/review.py): extends existing HTML/WAV reporting with
  execution labels, validated tool arguments, bounded observations and RAG sources.
- [scenarios.py](../../src/agents/scenarios.py) and
  [day21_scenarios.json](../../data/agents/day21_scenarios.json): explicit synthetic
  fixture generation and 18 deterministic mocked-call scenarios.
- [test_day21_agents.py](../../tests/test_day21_agents.py): unit/integration checks
  using real services and LangChain tools with mocked model/API boundaries.

## Dependencies

The new direct requirement is `openpyxl>=3.1,<4.0`, installed as **3.1.5**, for
read-only XLSX iteration. Its small XML dependency is installed normally. CSV,
Decimal arithmetic, JSON and hashing use the standard library. Existing
langchain-core **1.8.5**, Pydantic, requests, sentence embeddings and TTS are reused.
No other agent framework, vector backend, provider configuration or API SDK was
added for this increment. `pip check` passed.

The installed LangChain StructuredTool constructor and OpenAI-compatible tool
conversion APIs were inspected before integration. The agent is a bounded
LangChain Runnable using actual StructuredTool invocation and API function calls;
it is not a keyword-routing simulation or an unbounded prebuilt execution loop.

## Preparation and record semantics

Supported inputs are CSV or `.xlsx`; older `.xls` files require explicit conversion.
The reader accepts `Invoice`/`InvoiceNo`, `StockCode`, `Description`, `Quantity`,
`InvoiceDate`, `Price`/`UnitPrice`, `Customer ID`/`CustomerID`, and optional Currency
columns. Workbook sheets are read in workbook order by default, or explicitly
selected with `--sheets`. At most 20 distinct sheets can be selected.

String identifiers retain leading zeros and case. Integral numeric spreadsheet
IDs become integral strings; explicit zero-only number formats such as `000000`
are respected. Zeros already lost by an earlier export cannot be reconstructed.
Fractional, nonfinite, boolean and numerically inexact large IDs are rejected.
Tool arguments require strings, so LLM numeric coercion cannot silently remove zeros.

Dates accept native Excel datetimes, ISO strings, or documented day/month/year
exports. No US date-order guessing occurs. The reader preserves timezone presence
rather than inventing a timezone. Historical date ranges are omitted if mixed
naive/aware timestamps prevent a meaningful comparison.

Quantities must be nonzero bounded integers. Prices must be finite, nonnegative
and bounded; Decimal arithmetic preserves recorded line amounts. Currency is read
from a valid input column or an explicit `--currency` setting; otherwise it is
unspecified. Amounts are grouped by currency instead of summing different currencies.
Zero prices remain legitimate recorded values. Cancellation prefixes and negative
quantities are separate flags; they do not establish a shipment/refund workflow.

Missing customer IDs are retained with warnings; customer-scoped order lookup
denies unknown ownership. Invalid rows and exact normalized duplicate transactions
are excluded with reasons, counts and up to 200 detailed examples. This explicit
deduplication rule can exclude legitimate indistinguishable repeated source rows;
it is not a claim about authoritative order-line reconciliation.

Limits are 100 MB per transaction source and 1–100,000 scanned rows (default 10,000).
The subset applies across selected sheets. The report records whether additional
rows were omitted. Thus an invoice result may include only its loaded lines, and
not_found means not found in that loaded scope. It does not establish global absence.

Prepared JSON contains normalized private records, source/record hashes, recipe
settings, line-level file/sheet/row provenance, and preparation reports. Reloads
check schema, source freshness and record checksums. These detect accidental
changes, not authenticity of untrusted files. Lookup services reuse the loaded
snapshot; reload/reprepare after source changes. Private prepared data is ignored
by Git and is not exposed wholesale to the agent.

## Lookup behavior and optional operational sources

An order is grouped by exact invoice identifier. Multiple customer/date groups
under one identifier produce an ambiguous result. Found results include recorded
date, bounded line items, loaded line count, amounts by currency, indicators and
provenance. Customer IDs are removed from returned line items. Returned lines are
capped at 20 by default (1–50 configurable); truncation is explicit.

Inventory lookup uses an exact stock code. Without a supplied snapshot it reports
unavailable current inventory, plus separately labeled historical quantities and
date range when available. It does not map descriptions or RetailMind SKUs onto
unrelated UCI stock codes.

Optional snapshot files are CSV or JSON lists, capped at 10 MB and 100,000 records.
They must come from an operational source the caller is entitled to use; the
application cannot authenticate the truth of a user-supplied file.

Inventory schema:

```json
[{"stock_code":"YOUR-STOCK-CODE","on_hand":7,"as_of":"2026-11-29T09:00:00+05:30"}]
```

Order-status schema:

```json
[{"invoice_id":"YOUR-INVOICE-ID","fulfillment_status":"shipped","as_of":"2026-11-29T09:00:00+05:30"}]
```

These are schema examples, not facts about the UCI data. On-hand counts must be
nonnegative bounded integers. Snapshots retain source path/hash, row, as-of time
and `is_live=false`. Multiple matching records are ambiguous; no latest-record or
policy-precedence rule is guessed.

Service statuses include found, not_found, invalid_input, ambiguous,
data_unavailable and access_denied. `found` means transaction/history or snapshot
data was found; nested inventory/fulfillment status still determines whether that
particular operational field is available.

## Tools, function calls and execution limits

Three tools are registered:

| Tool | Required argument | Evidence boundary |
| --- | --- | --- |
| lookup_order | invoice_id | Exact transaction group; fulfillment unavailable without snapshot. |
| lookup_inventory | stock_code | As-of snapshot if supplied; transaction summaries are historical only. |
| ask_knowledge | question | Existing RAG answer/citations or its explicit failure/abstention. |

Argument schemas forbid extra fields and enforce text IDs. The API uses the
existing RETAILMIND_LLM_API_KEY, BASE_URL and MODEL configuration. It sends actual
`tools`/`tool_choice=auto` requests, parses structured function names/JSON arguments,
returns assistant tool-call messages and appends correlated role=tool observations.
Malformed calls, duplicate IDs, unsupported tool-enabled requests, incomplete
responses, authentication/rate limits and endpoint errors are handled explicitly.
No text-based pretend tool parser or unsupported-model fallback is used.

Dispatch executes only registry functions through LangChain. Exact business IDs
must occur in the current question, bounded user history from the same session,
or stock-code fields returned by current order lines. Guessed IDs and descriptions
used as inferred codes are rejected before lookup. Unknown tools and extra arguments
cannot change customer scope or invoke a write operation.

Defaults are four model turns, six executed tool calls, at most three requested
calls per model turn, 12 KB per observation, 48 KB serialized message history,
up to 3000 bytes of the latest six eligible history turns, and final text under
4000 characters. Limits are validated and bounded. Duplicate identical calls are
blocked within a request. Oversized results are replaced with an explicit error,
not silently cut into malformed JSON. Completed observations remain in the trace
when a later call/model step fails or a limit is reached.

System instructions remain a fixed system-role message. User/history/data/RAG and
tool outputs are untrusted content in lower-role messages. Tests check construction
and reject unknown calls even after instruction-like source data. This is not a
claim that every model resists every injection; code-level registry, ID and dispatch
checks enforce the read-only execution boundary regardless of model prose.

## Final answers, RAG citations and voice

The LLM selects tools, fills arguments and indicates completion, clarification or
insufficient evidence. Accepted final responses require current evidence references.
Order/inventory business wording is then rendered from validated observation fields,
not unconstrained model prose. For example, a model completion claiming current
stock=999 cannot override a transaction-only result: the final template reports
current inventory unavailable and labels historical quantities correctly.

The existing RAG answer is reused for policy prose; it is not regenerated by a
second knowledge-answering implementation. Original RAG citations are preserved
under a tool namespace: `[S1]` from tool T2 becomes `[T2:S1]`, with original label,
chunk/document ID, passage and source metadata retained. Order/inventory observations
use `[T1]`, `[T2]`, etc. References are scoped to the current request. Unknown/malformed
references and a final answer with no current observations are rejected.

RAG citation membership is still not semantic entailment. The result keeps
`semantic_support_verified=false`; factual policy quality depends on the existing
RAG pipeline and its evidence. Conflicting general/product policies remain distinct,
and no UCI-stock-to-RetailMind-SKU mapping is assumed.

`SupportChatbot.answer_question(..., mode="agent")` and the existing helper expose
the agent. Default mode remains RAG for straightforward policy questions; CLIP search
is separate. Sessions record only the final user-facing response, not raw model prose.
Tool traces are saved in the report. Optional TTS speaks the final rendered answer
or canonical clarification/abstention, never raw tool arguments. TTS failure preserves
the answer/history. Model/tool/limit/configuration failures are not spoken as successful
answers.

The round limit counts outer function-calling turns. Each ask_knowledge invocation
may additionally make one bounded generation request through the existing RAG
client; it does not recursively invoke this agent.

## Access assumptions

This is a **local staff/demo workflow**, not a secure customer-facing deployment.
There is no authentication system in the current project. An invoice ID or session
ID is not proof of customer identity. An optional host-provided `customer_scope`
filters orders in the lookup service and excludes other customers from historical
summaries; it is not an LLM argument and cannot be overridden through tool input.
The CLI flag is a testing/staff filter, not authentication or authorization issuance.

Unknown ownership is denied in scoped order lookup. Same-session user identifiers
may support follow-up questions; another session receives no such history. Services
and agent objects do not persist per-request identifier sets between requests.
An authenticated deployment would need a trusted identity/access layer outside
this increment; do not expose the unrestricted staff interface as a customer API.

## Reproducible walkthrough

Run from the repository root. Store real local inputs under ignored
`data/online-retail-ii/`, or use the actual workbook path:

```powershell
python -m pip install -r requirements.txt
python -m pip check

# Inspect a bounded local input without creating a prepared file.
python -m src.agents.day21 inspect --source "data/online_retail_II.xlsx" --limit 10 --currency GBP

# Prepare the desired subset. Use actual sheet names when selecting sheets.
python -m src.agents.day21 prepare --source "data/online_retail_II.xlsx" --limit 10000 --currency GBP

# Inspect typed tool definitions; no LLM call or model loading occurs.
python -m src.agents.day21 tools

# Direct offline service checks, using IDs actually present in your loaded subset.
python -m src.agents.day21 order --invoice-id YOUR_INVOICE_ID
python -m src.agents.day21 inventory --stock-code YOUR_STOCK_CODE

# After exporting the existing RETAILMIND_LLM_* API settings:
python -m src.agents.day21 ask --question "Look up invoice YOUR_INVOICE_ID."
python -m src.agents.day21 ask --question "Check inventory for YOUR_STOCK_CODE."
python -m src.agents.day21 ask --question "Look up invoice YOUR_INVOICE_ID and explain the general return policy." --local-files-only

# The same entry point can use the existing RAG path directly.
python -m src.agents.day21 ask --mode retrieval_only --question "What is the general return policy?" --local-files-only
```

GBP is appropriate only when justified by the source's documented unit; do not use
it blindly for another retailer's CSV. The placeholders above must be replaced
with real IDs; no live tool-selection success is implied by these examples.
Operational snapshots can be supplied with `--inventory-snapshot` and
`--order-snapshot`. `--prepared` selects another prepared dataset. `.env` is not
auto-loaded; API settings are exported in the shell as before. `--local-files-only`
controls cached RAG/TTS models, not LLM API networking.

Without real data/API configuration, the explicit demo and scenario commands work:

```powershell
python -m src.agents.day21 demo
python -m src.agents.day21 evaluate
python -m src.agents.day21 order --prepared outputs/day21/demo/prepared.json --invoice-id D1001
```

The demo creates synthetic files only under ignored outputs, uses a ScriptedClient,
and visibly labels execution `mocked_demo`. Evaluation uses predefined function-call
sequences and reports conformance, not live model accuracy. Neither is an implicit
fallback for normal agent requests. Open the printed review_page to inspect validated
arguments, observations and qualified RAG citations. Source/report inputs and generated
audio are local; no order, refund or inventory mutation tool exists.

## Verification evidence

**All 88 selected Day 18–21 tests passed, including 22 Day 21 tests.** The focused
suite covers real CSV/XLSX preparation, both workbook sheets, zeros/case, skipped
rows, exact duplicate handling, source checks, snapshots, ambiguity/access scope,
strict schemas, multi-tool loops, derived IDs, invalid calls, repeated calls/limits,
failed/empty/oversized observations, injection-like data, session isolation, source
namespacing, API wire format and TTS failure preservation.

```powershell
python -m unittest discover -s tests -p 'test_day21*.py' -v
# Relevant earlier suites were also run: test_day18*.py, test_day19*.py, test_day20*.py.
python -m compileall -q src/agents src/assistant tests/test_day21_agents.py
git diff --check
python -m pip check
```

The **18/18 curated scripted scenarios passed** on actual fixture lookup services.
They cover existing/missing invoices and stock codes, missing/invented IDs,
cancellation indicators, multiple tools, derived item codes, order+RAG combination,
unknown tools, repeats/round limits, host-scope denial, instruction-like descriptions,
ambiguity and same-/cross-session follow-ups. This checks expected tools, arguments
and statuses under supplied model decisions, not whether a live LLM chooses correctly.
Results are at `outputs/day21/evaluation/evaluation.json`.

Separate smoke checks:

- The synthetic order/inventory demo executed actual LangChain tool invocations,
  returned recorded amounts/history and explicitly unavailable operations, and
  produced a local HTML trace. The final report is under
  `outputs/day21/demo/182ba87da5314b45aec80d7de529b281/`.
- A combined order+knowledge smoke run used **real cached sentence embeddings and
  the real Day 18 FAISS store**, with mocked outer function decisions and mocked
  RAG generation. It returned the actual support-policy passage as `[T2:S1]`.
  Execution is explicitly labeled accordingly. The report is under
  `outputs/day21/rag_smoke/ce75889a621647389f9a1d08a85e24cd/`.
- A normal agent request without credentials returned configuration_error with
  zero model turns and zero executed tools, rather than running a hidden demo.
- Browser inspection verified the tool trace and controlled transaction/inventory
  answer. The report renderer exposes execution labels and downloadable JSON.
- No actual UCI dataset records, operational system or live LLM function-calling
  endpoint were exercised. No live tool-selection accuracy, customer security,
  stock freshness or delivery accuracy is claimed.

## Remaining scope

Supply a real local dataset, genuine operational snapshots where needed, and valid
tool-capable LLM API settings to complete live integration evaluation. Policy factual
support still needs semantic review beyond citation membership. The current local
history store and service caches are not a concurrent customer-serving architecture.
Day 22 multi-agent orchestration, actual order/inventory actions, authentication
deployment work and production readiness remain outside scope. No commit or push
was performed.

## References

- [UCI Online Retail II documentation and attribution](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- [LangChain StructuredTool reference](https://reference.langchain.com/python/langchain-core/tools/structured/StructuredTool)
