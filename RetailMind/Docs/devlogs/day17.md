# Day 17 — TTS Voice Replies and CLIP Multimodal Product Search

## Objective and integration

Day 17 connects optional spoken support answers with local search by description
or reference image. It extends the existing assistant and adds a small catalog
search package, preserving the Day 14 support policies/history and Day 15–16
image/video workflows. The interface follows the existing Python CLI plus local
HTML review-page pattern. There is no new server or frontend framework.

## Components

- [tts.py](../../src/assistant/tts.py): lazy reusable English VITS service, bounded
  text synthesis, mono PCM16 WAV export, model/sample-rate metadata, and isolated
  voice failures. WAV writing uses Python's `wave` module and existing NumPy;
  no audio dependency was added.
- [support_chatbot.py](../../src/assistant/support_chatbot.py): optional `speak`
  argument on the existing answer method and explicit `search_products()` intent.
  The final text reply is stored before synthesis; failed speech never removes
  the answer or conversation turn. Policy routing remains unchanged.
- [assistant_pipeline.py](../../src/assistant/assistant_pipeline.py): extends
  `ask_support_bot()` with optional voice and exposes `search_catalog()`.
- [catalog.py](../../src/multimodal/catalog.py): validates CSV/JSON metadata,
  readable images, stable IDs, duplicates and descriptions; reports skipped rows;
  records source/image hashes and ordered row fingerprints.
- [clip_encoder.py](../../src/multimodal/clip_encoder.py): lazy reusable Hugging
  Face CLIP model/processor, bounded text tokenization, EXIF-aware RGB images,
  inference mode and normalized embeddings.
- [search.py](../../src/multimodal/search.py): batch embedding, safe NumPy index
  persistence/reload, catalog freshness checks, and deterministic cosine ranking.
- [review.py](../../src/multimodal/review.py): standalone result pages with
  embedded product thumbnails, rank/description/similarity, spoken-answer controls
  and WAV/JSON downloads. Text is HTML-escaped. Audio is embedded in the page for
  reliable playback from local-file URLs, with a separate downloadable WAV copy.
- [day17.py](../../src/multimodal/day17.py): `prepare`, `build`, `inspect`, `search`
  and `support` commands.
- [test_day17_multimodal.py](../../tests/test_day17_multimodal.py): focused model
  mocks with real catalog, NumPy archive, WAV, history and HTML I/O.

## Model choices and resource requirements

### Voice

Default: `facebook/mms-tts-eng`, loaded with Transformers `VitsModel` and its
tokenizer. This is an English single-speaker model with an integrated waveform
decoder, so external speaker embeddings and a separate vocoder are unnecessary.
Other VITS checkpoints can be supplied with `--tts-model`; multi-speaker models
are explicitly rejected because this increment does not configure speaker IDs.

The default model's [model card](https://huggingface.co/facebook/mms-tts-eng)
declares **CC-BY-NC-4.0**. It is suitable here for educational/noncommercial
experimentation; commercial retail use requires an appropriately licensed model
or permission. This implementation does not claim commercial deployment readiness.

The service uses float32 on CPU/CUDA and reuses loaded model instances. Text is
limited to 1000 characters without silent truncation; overlong replies retain
their complete text and return a separate voice error. Empty/invalid waveform
outputs and audio exceeding 120 seconds are rejected. Audio uses the model's
declared sample rate and is saved as mono 16-bit PCM WAV. A synthesis seed is
recorded; bit-identical output across hardware/library versions is not guaranteed.

### Multimodal search

Default: `openai/clip-vit-base-patch32` with `CLIPModel` and `CLIPProcessor`.
This checkpoint projects text and images into a 512-dimensional shared space.
Image and description embeddings are persisted separately and L2-normalized.
The slow image processor is selected explicitly, and processor configuration,
resolved model revision, requested revision, text length, dtype and dependency
versions are saved. Queries use the index's resolved revision when available.

Text beyond CLIP's context window is truncated by its tokenizer; the maximum
token length is recorded in the index. Catalog preparation keeps the full
description for display. Query text is bounded to 1000 characters.

CPU and CUDA are supported; explicit unavailable CUDA requests fail clearly.
Models use float32 for CPU compatibility. Default indexing batches contain 8
products, configurable from 1–64. Catalog preparation defaults to the first 100
valid products and supports up to 10,000. Index construction holds the resulting
matrices in memory and exact NumPy ranking scans them locally. Two 10,000×512
float32 matrices occupy about 39 MiB, excluding model weights, images, metadata
and temporary arrays. First model downloads require network access and additional
disk space outside the repository.

## Dataset and catalog mapping

The repository's existing support catalog has text but no image references. The
Fashion Product Images dataset was not present when this increment began. The
implementation does not invent matching images or map Kaggle IDs onto RetailMind
SKUs. An empty usable catalog produces a diagnostic report and cannot be indexed.

Expected Kaggle layout:

```text
data/fashion-product-images-small/
  styles.csv
  images/
    15970.jpg
    ...
```

CSV records receive namespaced IDs such as `fashion:15970`. Descriptions combine
available display name, category, article type, color, gender, season and usage
fields. JSON catalogs retain their supplied `product_id`, `id` or `sku`; provide
actual image references, for example:

```json
{
  "products": [
    {
      "product_id": "YOUR-SKU",
      "name": "Your product name",
      "description": "Actual product description and color",
      "image_path": "images/YOUR-SKU.jpg"
    }
  ]
}
```

Relative image paths resolve against the metadata directory, then `--image-dir`.
Without explicit paths, the loader checks `<id>.jpg`, `.jpeg` and `.png` in the
image directory. Missing IDs/descriptions, duplicates, malformed CSV rows and
missing/corrupt images are reported with row numbers and reasons. The subset
limit stops after enough valid products; later rows are not evaluated, and
`subset_limit_reached` reports this boundary.

## Reproducible walkthrough

From the repository root, install the existing requirements and use your own
locally extracted dataset. No additional packages were needed for Day 17:

```powershell
python -m pip install -r requirements.txt
python -m src.multimodal.day17 --help

# Optional: avoid initializing TensorFlow during this PyTorch-only workflow.
$env:USE_TF = "0"

# 1. Validate local images and text; inspect the skipped-row report.
python -m src.multimodal.day17 prepare --metadata "data/fashion-product-images-small/styles.csv" --limit 100

# 2. Build the image and description embeddings.
python -m src.multimodal.day17 build --batch-size 8 --device cpu

# 3. Validate source freshness and inspect the index without loading a model.
python -m src.multimodal.day17 inspect

# 4. Text-to-image search; the default scores against catalog images.
python -m src.multimodal.day17 search --text "red cotton t-shirt" --top-k 5

# Optional: blend image cosine and description cosine equally.
python -m src.multimodal.day17 search --text "red cotton t-shirt" --image-weight 0.5

# 5. Image-to-image product search, with optional spoken result names.
python -m src.multimodal.day17 search --image "data/fashion-product-images-small/images/15970.jpg" --top-k 5 --speak

# 6. Speak an existing grounded support reply; no catalog index is needed.
python -m src.multimodal.day17 support --question "What is the return window for unopened items?" --speak
```

For RetailMind JSON data, replace the preparation command with
`prepare --metadata "data/catalog/products.json" --image-dir "data/catalog/images"`.
The file and its image references must exist. A successful search/support command
prints a `review_page` path: open it in a browser to inspect results and play or
download voice output. Run another CLI command for a new request. These are static
result pages, not browser-submitted live search forms.

Use `--local-files-only` on `build`, `search` or spoken `support` to require cached
models. Model access uses the existing shell `HF_TOKEN` when supplied. Secrets are
never saved into index/audio metadata; the CLI does not automatically read `.env`.
Model IDs, revisions, output/index paths, session IDs and device are configurable
through the relevant subcommand help.

### Python integration

The existing entry point now accepts `ask_support_bot(question, speak=True)`.
Long-lived callers can inject/reuse a `TTSService` and `ProductSearch` through
`SupportChatbot`, then call `answer_question(..., speak=True)` or
`search_products(text=..., speak=True)`. `search_catalog()` provides the
corresponding top-level helper. Helper calls that create a new chatbot each time
should receive reusable service objects to avoid repeated model loading.

## Ranking and index integrity

- Text queries default to cosine similarity against image embeddings. An
  `--image-weight` of 0 uses description embeddings only; intermediate values
  compute `weight × image_cosine + (1 - weight) × description_cosine`.
- Image queries compare query images to catalog image embeddings; description
  weighting is rejected for that mode. Simultaneous image+text queries are outside
  this increment's interface; both individual modalities are supported.
- `top_k` accepts 1–100 and returns at most the catalog size. Equal scores are
  ordered by product ID, making ties deterministic.
- Similarity scores rank matches; they are not probabilities, calibrated
  confidence values, exact recognition, or a guarantee of product identity.
- Archives use `.npz` numeric/string arrays loaded with `allow_pickle=False`;
  manifests use JSON. Image/text row counts, dimensions, float32 normalization,
  product-ID mapping and archive hashes are validated on load.
- Loading/inspecting also checks original metadata and image hashes. Changed or
  missing sources require rerunning **both prepare and build**. Query-time model
  revision/processor checks reject incompatible encoders. A long-lived search
  object is a loaded snapshot; reload it to check changes made after loading.
- New builds write a uniquely named archive before atomically replacing the JSON
  pointer, so an interrupted rebuild does not publish a partial archive. Older
  archives may remain locally; source paths are local absolute paths, so moving
  the catalog requires preparation/index rebuilding.

## Output locations

```text
outputs/day17/
  catalog.json
  index/
    index.json
    embeddings_<build-id>.npz
  audio/reply_<id>.wav
  reports/<request-id>/
    review.html
    response.json
    reply.wav                    # copied when speech succeeds
```

Conversation history continues using the Day 14 session store. Generated Day 17
audio, indexes, reports and smoke fixtures are ignored by Git. Model downloads
remain in the normal external Hugging Face cache.

## Validation evidence

The focused checks mock expensive CLIP/TTS boundaries while exercising actual
catalog validation, batched row alignment, embedding normalization, index reload,
stale/corrupt index rejection, text/image/weighted ranking, tie order, WAV sample
rates and clipping, HTML escaping, assistant history and voice-failure isolation.
Earlier assistant/marketing checks are run alongside them:

```powershell
$env:USE_TF = "0"
python -m unittest discover -s tests -p 'test_day1[4567]*.py' -v
python -m compileall -q src/assistant src/multimodal tests/test_day17_multimodal.py
git diff --check
```

**All 40 Day 14–17 tests passed**, including **18 Day 17 tests**. Compilation and
`git diff --check` also passed. Automated model calls use mocks; no model downloads
are triggered by the Day 17 tests.

### Separate real-model smoke runs

Environment: Windows, Python 3.12, Transformers 4.57.6, PyTorch 2.15.0 CPU,
NumPy 2.2.3, Pillow 11.1.0. No CUDA GPU was available. The real model checkpoints
were downloaded to the external Hugging Face cache; no new Python dependency was
installed.

- **Real TTS succeeded** with `facebook/mms-tts-eng`, resolved revision
  `c71de0fe7204c83f1c10820a7d696d0b450048ba`. A short greeting produced a 3.392-second,
  16 kHz mono PCM16 WAV. The existing support answer about returns was then
  synthesized through the CLI into a **14-second** WAV, with the original text,
  knowledge sources and conversation history intact.
- **Real CLIP indexing and both search modes succeeded** with
  `openai/clip-vit-base-patch32`, resolved revision
  `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Two explicitly synthetic red/blue
  shirt fixtures were created solely under the ignored smoke-output directory.
  The index contained two rows and 512 dimensions. These fixtures did not replace
  or augment the real RetailMind product catalog.
- For text query `a red t-shirt`, the synthetic red shirt ranked first with
  cosine similarity approximately **0.2764**, ahead of blue at **0.2480**. A blue
  fixture image query ranked itself first at approximately **1.0**. This confirms
  the model/index wiring, not real-catalog relevance or recognition accuracy.
- A fresh CLI process successfully inspected the index without loading a model,
  then reloaded the pinned model locally, searched it and generated a spoken
  result summary. That audio was **6.944 seconds** at 16 kHz.
- The generated browser page displayed both thumbnails, ranks and descriptions.
  Initial local-file audio loading failed in the integrated browser; embedding
  the WAV player source resolved it. The final browser audio element reported
  **readyState 4**, **duration 6.944**, and **no media error**. The separate WAV
  download remains available. No subjective voice-quality assessment is claimed.

Local smoke artifacts reside under `outputs/day17/smoke/`, with the final combined
result page at
`search_reports/5adc682501f6451fbdaf7492b9616835/review.html` within that directory.
The actual Fashion Product Images dataset remains absent. Preparation against the
existing text-only support catalog correctly reported both products as skipped
for missing images. Production catalog indexing, relevance evaluation and CUDA
execution were not tested.

## Milestone and remaining scope

The codebase now connects text support, marketing images, image variations,
crossfade promo video, optional speech and image/text catalog search. This is the
Day 17 generation-track integration milestone, not a deployed production service.
No real catalog relevance benchmark, commercial voice clearance, accessibility
audit, concurrent-serving benchmark or GPU validation is implied. Day 18 vector
databases and grounded retrieval changes, speech recognition and microphone
capture are outside this increment. No commit or push was performed.

## References

- [Transformers VITS documentation](https://huggingface.co/docs/transformers/model_doc/vits)
- [Transformers CLIP documentation](https://huggingface.co/docs/transformers/model_doc/clip)
- [English MMS TTS model card and license](https://huggingface.co/facebook/mms-tts-eng)
