# Day 18 — RAG Foundations: Persistent Vector Knowledge Base

## Objective and integration

Day 18 creates persistent semantic passage retrieval for the next RAG increment.
It indexes existing product metadata and store policy/FAQ text, preserves source
provenance, and returns ranked passages. It does not generate answers or change
the current assistant's default lexical retrieval. Day 17 CLIP search remains a
separate image/text product-discovery feature.

## Backend and dependencies

Chosen backend: **FAISS CPU, IndexFlatIP**, using L2-normalized sentence vectors.
This supports exact local cosine ranking without a database service or another
vector backend. Product/source metadata and chunk text are stored in JSON beside
the native FAISS file. Reloads do not use pickle or enable dangerous LangChain
deserialization.

Four direct requirements were added to [requirements.txt](../../requirements.txt):

- `sentence-transformers>=3.4,<6.0`
- `faiss-cpu>=1.9,<2.0`
- `langchain-core>=1.0,<2.0`
- `langchain-text-splitters>=1.0,<2.0`

The local install resolved sentence-transformers **5.7.0**, faiss-cpu **1.16.0**,
langchain-core **1.8.5**, and langchain-text-splitters **1.2.0**, plus their normal
transitive dependencies. Existing PyTorch, Transformers and NumPy are reused.
Neither ChromaDB nor the LangChain community/vector-store bundles were added.
LangChain supplies Documents, token-aware recursive splitting, the Embeddings
interface and a BaseRetriever adapter. No paid API or LLM is required.

## Implementation map

- [corpus.py](../../src/rag/corpus.py): input validation, corpus reporting,
  LangChain Documents, source/content hashes and stable token-aware chunks.
- [embeddings.py](../../src/rag/embeddings.py): lazy sentence-transformers model
  with a LangChain Embeddings adapter, shared preprocessing, token-limit checks,
  bounded inference batches and normalized float32 output.
- [store.py](../../src/rag/store.py): full builds, native FAISS persistence,
  JSON row mapping, checksums, atomic active-generation switching, source freshness
  checks, filtering and a reusable LangChain retriever.
- [evaluation.py](../../src/rag/evaluation.py): source-grounded hit@k reporting,
  resolved expected document/chunk IDs, and separately reported coverage gaps.
- [day18.py](../../src/rag/day18.py): corpus, build, inspect, query and evaluate CLI.
- [review.py](../../src/rag/review.py): local HTML passage/evaluation inspection
  with escaped text, source paths, ranks, scores and downloadable JSON.
- [day18_queries.json](../../data/knowledge_base/day18_queries.json): six labeled
  queries against the actual project sources and two out-of-corpus queries.
- [knowledge_retriever.py](../../src/assistant/knowledge_retriever.py): explicit
  opt-in `retrieve_semantic_passages()`; existing assistant methods keep their
  prior behavior.
- [test_day18_rag.py](../../tests/test_day18_rag.py): focused embedding mocks with
  real LangChain splitting and real FAISS build/save/load/search operations.

## Sources, provenance and validation

Default sources are the existing
[product catalog](../../data/knowledge_base/product_information.json) and
[support policies](../../data/knowledge_base/support_policies.txt). The checked-in
catalog has two products; the policy file contains return, shipping, refund,
support-contact and warranty information. Neither images nor the optional Kaggle
dataset are required for these text embeddings.

Supported inputs:

- Product JSON: a list of product objects or an object containing `products`.
  IDs come from `product_id`, `id` or `sku`. Product name, description, category
  and available shipping/return/warranty/contact fields form readable text.
- Fashion `styles.csv`: existing local CSV metadata only. IDs use the
  `fashion:<id>` namespace; available display name/category/article type/color
  and other descriptive fields are embedded. No image lookup or dataset download
  occurs.
- Policy text and Markdown: readable paragraphs with Markdown headings retained
  as section metadata. Plain text without headings uses an Introduction section.
- Policy/FAQ JSON: a `faqs`/`documents` list or top-level list. FAQ rows contain
  question/answer; document rows contain text/content. Optional title, ID and
  supplied page metadata are preserved where applicable.

Each Document records source path/type, document ID, content hash, product ID or
section when available, and applicable record/page information. Stable document
IDs hash source path, source type and record identity. Chunk IDs additionally
include chunk order and content; unchanged corpus/settings retain the same IDs.
Absolute source paths make these IDs stable within the current source placement;
moving a corpus requires rebuilding and can change IDs.

Duplicate source paths are reported and ingested once. Duplicate product IDs
within a source, malformed rows, missing IDs, empty records and records without
descriptive fields are reported as skipped. The build/manifest exposes these
reasons. Failed source files (missing, unreadable, invalid JSON, unsupported format,
or empty source) prevent publication of a partial rebuild. Correct the source or
explicitly exclude it when intentionally rebuilding a smaller corpus.

The development subset defaults to 100 accepted product records across supplied
product sources, configurable up to 10,000. Once the limit is reached, later
product rows are explicitly reported as not inspected. Inputs are bounded to 100
source paths, 50 MB per source, 1,000,000 characters per Document, and 50,000 chunks.

## Chunking and model behavior

Default model: `sentence-transformers/all-MiniLM-L6-v2`. In the verified runtime,
it produced **384-dimensional** embeddings and allowed **256 total tokens**,
including two special tokens. Defaults are **180 content tokens** per chunk and
**30 tokens** of target overlap, measured with this model's tokenizer, not in
characters. Invalid overlap or a chunk target larger than the model's content
capacity is rejected.

The recursive splitter prefers paragraph, newline, sentence and word boundaries.
Overlap is a target and can be smaller at natural boundaries. Short product
records remain intact. Every final chunk is checked using the tokenizer with
special tokens before embedding; overlong chunks and queries fail with a request
to reduce size rather than silently truncating text. The current small corpus
fits into three chunks; overlap behavior is exercised with longer test documents.

Document and query preprocessing strips surrounding whitespace, applies no prompt
prefix and L2-normalizes output. Models load lazily and are reused per embedding
service. CPU and CUDA embedding inference are supported, with float32 output;
FAISS itself remains the CPU backend. Explicit unavailable CUDA requests fail.
Embedding batches default to 16 and accept 1–64. First use needs model access or
a complete local cache. `--local-files-only` requires cached files; shell HF_TOKEN
is supported through the existing environment convention without saving secrets.
The CLI does not automatically load `.env`.

## Persistence and rebuild semantics

```text
outputs/day18/
  knowledge_base/
    current.json
    builds/<build-id>/
      manifest.json
      chunks.json
      vectors.faiss
  reports/<report-id>/
    review.html
    results.json
```

Every build fully replaces the active corpus rather than appending records. This
prevents repeated ingestion from duplicating search results and naturally removes
changed/deleted records when a new corpus is built. Previous generations remain
on disk for inspection but are not searched by the active store.

A new generation is written to an isolated UUID directory, checksummed and
reopened for verification. Only then is `current.json` atomically replaced.
Failed embedding/export/verification leaves the prior active pointer intact.
Source hashes are checked after embedding and again while verifying the build.
The workflow is intended for local single-writer use, not simultaneous builds.

The manifest records source fingerprints, ingestion/skipped reports, model ID and
resolved revision, embedding dimensions, normalization/preprocessing, chunking
settings, build statistics, dependency versions and file checksums. Load/inspect
checks source freshness, manifest/schema/backend, file hashes, unique chunk IDs,
content hashes, FAISS row count/dimension/metric and unit-vector normalization.
Queries check encoder compatibility before inference, using the resolved model
revision when available. Native files are local generated artifacts; checksums
detect accidental corruption and do not authenticate untrusted remote stores.

Loading/inspecting does not initialize sentence-transformers. Source edits or
missing source files make the stored generation stale and produce a clear rebuild
instruction. Loaded objects are snapshots: reload them after rebuilding to check
current source state and switch generations. The optional assistant method caches
its loaded store; use a new retriever or inject a newly loaded knowledge base after
a rebuild. Generated stores/reports are ignored by Git; model weights remain in
the external Hugging Face cache.

## Retrieval interface and scoring

`KnowledgeBase.search(query, top_k=5, filters=None)` returns passage text, rank,
chunk ID, cosine score and provenance. `top_k` accepts 1–100. Exact FAISS search
retrieves all indexed rows before metadata filtering and tie resolution; this
makes source-type/product-ID filtering complete for the bounded local corpus.
Equal scores are ordered by chunk ID. Smaller corpora/filtered subsets return
fewer results, including an empty list when there are no matching records.

Supported filters: source_type (`product`, `policy`, `faq`) and product_id. Queries
must contain 1–4000 characters and fit the model token limit. Scores are inner
products of unit vectors, equivalent to cosine similarity: **larger is better**.
They are not probabilities, calibrated confidence or proof of answerability.

`KnowledgeBase.as_retriever()` returns a LangChain BaseRetriever whose `invoke()`
returns Documents with provenance, rank and score. The existing
`KnowledgeRetriever.retrieve_semantic_passages()` is another explicit integration
point. Both return passages only. No default support routing, generated answer,
reranker or Day 19 chain was added.

## Reproducible walkthrough

Run from the repository root:

```powershell
python -m pip install -r requirements.txt

# Optional: keep this PyTorch-only workflow from initializing TensorFlow.
$env:USE_TF = "0"

# Inspect actual source documents and validation reports without loading a model.
python -m src.rag.day18 corpus

# Build/chunk/embed/persist the existing product and policy sources.
python -m src.rag.day18 build --device cpu --chunk-size 180 --overlap 30 --batch-size 16

# A separate process verifies/reopens the store without loading the embedder.
python -m src.rag.day18 inspect

# Search passages and open the printed review_page path in a browser.
python -m src.rag.day18 query --text "Which product supports stereo pairing?" --top-k 3 --local-files-only
python -m src.rag.day18 query --text "What is the return window?" --source-type policy --top-k 3 --local-files-only
python -m src.rag.day18 query --text "What is the warranty?" --product-id SKU-1001 --local-files-only

# Run the transparent diagnostic set; out-of-corpus queries remain separate.
python -m src.rag.day18 evaluate --top-k 1 --local-files-only

# Re-run build after changing product records/policies; full rebuild switches generations.
python -m src.rag.day18 build --local-files-only --device cpu
```

For an existing Fashion dataset, add it explicitly without requiring images:

```powershell
python -m src.rag.day18 build --products "data/knowledge_base/product_information.json" "data/fashion-product-images-small/styles.csv" --product-limit 100
```

Supply policy/FAQ paths with `--documents`. Passing `--products` or `--documents`
without values intentionally excludes that source category. `--index-dir`, model,
revision, device and output paths are configurable in subcommand help.

Python reuse for Day 19:

```python
from src.rag.store import KnowledgeBase

kb = KnowledgeBase("outputs/day18/knowledge_base", local_files_only=True)
passages = kb.search("What is the return window?", filters={"source_type": "policy"})
documents = kb.as_retriever(top_k=3).invoke("What is the warranty?")
```

## Validation and real execution

Automated checks mock the embedding model boundary but use real LangChain and
FAISS operations. They cover ingestion/skips, provenance, overlap, stable IDs,
token limits, row alignment, normalization, ranking, filters, ties, safe reloads,
changed/deleted records, failed rebuild publication, corrupt stores, unsupported
schemas, opt-in assistant integration, and labeled/out-of-corpus evaluation.

**All 41 selected Day 14/17/18 checks passed, including 19 Day 18 tests.** Python
compilation and `git diff --check` passed. A separate real-model invocation through
the LangChain retriever adapter also returned the expected Smart Speaker record.

```powershell
$env:USE_TF = "0"
python -m unittest discover -s tests -p 'test_day1[478]*.py' -v
python -m compileall -q src/rag tests/test_day18_rag.py
git diff --check
```

Separate **real CPU sentence-transformers inference succeeded** on the actual
checked-in corpus: two source files, two product Documents and one policy
Document, three chunks, 384-dimensional vectors, zero skipped records. The model
resolved revision was `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; the persisted
build was `7ed88bde1a3c4022a1479ade45cfde08`. Independent CLI processes reopened
the native store, queried it, and evaluated the labeled set using cached models.

The diagnostic set has six labeled queries and two explicit out-of-corpus queries.
At k=1, **5/6 labeled queries hit (83.3%)**, with no unresolved labels. The shipping
query ranked the Smart Speaker product's shipping passage above the specifically
labeled general-policy document, so it counted as a source-specific miss even
though the returned passage contains shipping information. Labels were not
changed to improve the score. Expected document/chunk IDs and every returned
passage are saved in the evaluation JSON. Two uncovered queries were inspected
but excluded from hit@1; their nearest neighbors do not establish answerability.

The HTML evaluation report was opened in the integrated browser and showed query
text, source paths/types, scores and chunk IDs. The local report is under
`outputs/day18/reports/7da348cd98c74f259764b83f079c4502/`. No production relevance
claim follows from this three-chunk corpus. The optional Fashion dataset, a
large-scale indexing workload and CUDA execution were not tested.

## Remaining scope

The persistent store and LangChain retriever provide Day 19's input passages and
provenance. LLM answer generation, grounded-answer prompts, citation validation,
advanced reranking and agents remain outside Day 18. Conflicting source policies
are preserved with provenance rather than silently reconciled. No commit or push
was performed.

## References

- [SentenceTransformer model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
- [LangChain text splitters](https://reference.langchain.com/python/langchain-text-splitters)
- [FAISS metrics and cosine similarity](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
