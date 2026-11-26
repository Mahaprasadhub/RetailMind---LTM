# Day 16 — Image Variations and Promo Video Generation

## Objective

Extend the Day 15 creative module so a retailer can start with a catalog image,
compare controlled image-to-image variations, select an ordered sequence, and
export a short promotional clip plus a portable campaign asset bundle.

## Implementation

- [variations.py](../../src/marketing/variations.py) validates bounded generation
  settings and runs Hugging Face Diffusers img2img serially. The default CLI sweep
  makes two images: strengths `0.3` and `0.5`, guidance `7.5`, 30 steps, seed `42`.
  Sweeps are capped at 16 images. Repeated samples use `seed + sample index`;
  the same sample seed is reused across sweep cells for comparison.
- [diffusion_pipeline.py](../../src/marketing/diffusion_pipeline.py) adds an
  `AutoPipelineForImage2Image` loader. CUDA uses float16; CPU uses float32. An
  explicit unavailable CUDA request fails with instructions. The Day 15 wrapper
  can share previously loaded text-to-image components through `from_pipe`.
  Diffusers pipeline imports are lazy, so reviewing/exporting assets does not
  initialize the diffusion stack.
- [marketing_image_generator.py](../../src/marketing/marketing_image_generator.py)
  exposes `generate_variations()` and `create_campaign()` alongside Day 15's
  existing `generate()` method. The img2img pipeline is reused within the wrapper.
- [campaign_assets.py](../../src/marketing/campaign_assets.py) builds an offline
  HTML comparison gallery, validates/persists selections, copies selected assets,
  and packages an MP4, images, prepared source and manifest into a ZIP.
- [promo_video.py](../../src/marketing/promo_video.py) streams crossfade frames
  into an OpenCV MP4 writer, closes the writer, and checks that the result decodes
  and has the expected frame count. The first and last frames preserve sequence
  endpoints. No audio is added.
  Pillow also writes a 256×256 animated GIF preview, so the browser can show the
  sequence even when its built-in MP4 decoder cannot play `mp4v`.
- [day16.py](../../src/marketing/day16.py) exposes `generate`, `review`, and
  `curate` commands using the repository's existing Python CLI pattern.
- [test_day16_marketing.py](../../tests/test_day16_marketing.py) covers validation,
  sweep mapping, real image persistence, fixed seeds, model reuse, loader dtype,
  safety-check failures, failure manifests, selection reload, foreign selections,
  encoder failure, real MP4 playback order, and ZIP contents.

No frontend framework or server was present, so the review interface is a local
HTML page. It displays the prepared original and each generated variation with
parameters, lets the user select images and edit their playback order, and
downloads a selection JSON. The CLI imports that JSON and persists it inside the
run. After export, refreshing the page adds video preview and MP4/ZIP links.

## Dependencies and model setup

Generation uses only Hugging Face Diffusers, backed by the project's PyTorch and
Transformers stack. Pillow prepares RGB images and preserves aspect ratio with
white padding; NumPy passes pixel arrays to OpenCV. These packages were already
available locally; Pillow, NumPy and PyTorch are now explicit requirements rather
than relying on transitive installation. OpenCV was already a project dependency.
No additional video library, paid API, video model, or system FFmpeg installation
was added. The installed OpenCV build must support the `mp4v` encoder/decoder.

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -m src.marketing.day16 --help
```

Default Day 16 model:
`stable-diffusion-v1-5/stable-diffusion-v1-5`. Use `--model-id` to select a compatible
Diffusers checkpoint or a local pretrained pipeline directory. The Day 15 wrapper
retains its existing model default for compatibility. Download/access requires
internet or a complete local cache and may require accepting model terms. For
restricted models, set `$env:HF_TOKEN` in PowerShell. Tokens are never written to
asset manifests. The CLI does not automatically load `.env`.

CUDA is selected automatically when available; `--device cpu` is supported but
slower. On systems where Transformers unnecessarily initializes TensorFlow,
`$env:USE_TF = "0"` can be set for this PyTorch-only command. No dataset download
is necessary: use one locally owned catalog image or an existing Fashion Product
Images sample. Product ID is optional and must refer to the RetailMind metadata
catalog if supplied; Kaggle image IDs do not automatically map to RetailMind SKUs.

## Reproducible walkthrough

Run these commands from the repository root. Replace the example input path with
an actual local product image.

```powershell
python -m src.marketing.day16 generate --image "data/fashion-product-images-small/images/15970.jpg" --prompt "Product hero photograph, clean neutral studio background, premium retail lighting" --strengths 0.3 0.5 --guidance-scales 5 7.5 --seed 42 --steps 30
```

The command prints a unique run directory. Copy that exact value:

```powershell
$run = "outputs/day16/runs/REPLACE_WITH_PRINTED_RUN_ID"
```

Open `review.html` inside that run in a browser. Inspect the original alongside
the sweep, select preferred images, edit their IDs into playback order, and
download `selection.json`. Use the downloaded file's actual path:

```powershell
python -m src.marketing.day16 curate --run-dir $run --selection-file "$env:USERPROFILE/Downloads/selection.json" --duration 6 --fps 12
```

Alternatively select explicitly, or save a selection before rendering:

```powershell
python -m src.marketing.day16 review --run-dir $run --select v004 v001 v003
python -m src.marketing.day16 curate --run-dir $run --duration 6 --fps 12
```

The clip follows this exact order. Reload the review page to preview the latest
clip or download the campaign ZIP. Each export gets a unique campaign folder;
previous exports are retained. The saved selection is reused across CLI invocations.

### Output layout

```text
outputs/day16/runs/<run-id>/
  source.png                       # prepared catalog initialization image
  manifest.json                    # source hash/reference, model, runtime, settings
  asset_index.json                 # existing marketing index convention
  generated_images/v001.png
  asset_metadata/v001_metadata.json
  review.html
  selection.json                   # persisted ordered IDs
  latest_campaign.json
  campaigns/<campaign-id>/
    source.png
    v001.png
    v002.png
    promo.mp4
    preview.gif                    # browser-compatible animated preview
    manifest.json                  # selected images and video settings/order
  campaigns/<campaign-id>.zip
```

Image metadata records the prompt, negative prompt, strength, guidance, inference
steps, seed, dimensions, model identifier and source hash. The run also records
pipeline class, scheduler configuration, PyTorch/Diffusers versions, device and
source preprocessing. The campaign manifest uses image paths relative to the ZIP
root, so it remains usable after extraction. GPU kernels and future dependency or
model changes can prevent pixel-identical reproduction despite fixed seeds.

## Verification performed

```powershell
python -m unittest discover -s tests -p 'test_day1[56]*.py' -v
git diff --check
```

All **18 Day 15/16 tests passed**, including **12 Day 16 tests**. Diffusion is mocked
in automated tests; image saving, MP4 encoding/decoding, selection persistence,
ZIP writing, and frame-order checks execute for real in temporary directories.
The **9 Day 12–14 regression tests also passed**. Python compilation and whitespace
checks passed. The generated review page was opened in the integrated browser;
selection checkbox changes correctly updated playback order. Browser inspection
confirmed this runtime cannot decode `mp4v`, motivating the animated GIF preview.

A separate **real CPU model smoke run succeeded** using the already cached
`runwayml/stable-diffusion-v1-5` checkpoint at revision
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. It used a clearly synthetic navy-shirt
input, 64×64 output, two inference steps, strengths `0.5` and `1.0`, guidance `5`,
and seed `42`. Both img2img results were saved, then curated into a real 2-second,
8-fps, 16-frame MP4 and campaign ZIP. The run is under the ignored local path
`outputs/day16/smoke/runs/a61e3b1efd1345deb61e700d8ea85f3d/`.

This was a model integration test, not a production catalog quality evaluation.
No real retailer catalog image was provided, no CUDA GPU was available, and no
512×512 campaign-quality inference or text-to-video model was tested. Generated
smoke outputs are ignored by Git.

## Limitations and review requirements

- The video is a crossfade between generated stills, not model-generated motion.
  Duration is rounded to the nearest frame. Video settings are bounded to 1–30
  seconds and 1–30 fps; at least two distinct variation IDs must be selected.
- Browser support for MPEG-4 Part 2 (`mp4v`) varies. The HTML preview includes a
  small animated GIF and a download link so the real MP4 can be played in a
  compatible desktop player. The GIF is a low-resolution preview with timing
  rounded to centiseconds, not the full-quality export.
- Img2img can alter product identity, logos, colors, shape and other factual
  details. Review each asset before publishing. Lower strength usually retains
  more source detail; higher strength allows more reinterpretation.
- Runs have isolated UUID directories. Generation failure leaves a `failed`
  manifest and any completed images for diagnosis; incomplete runs cannot be
  curated. An encoder failure is reported without publishing a latest campaign.
- This is a local single-user workflow. Model caches live outside the repository;
  generated Day 16 assets are excluded from Git. No commit or push was performed.
- Day 17 voice replies and CLIP search remain outside this increment.

## References

- [Diffusers image-to-image guide](https://huggingface.co/docs/diffusers/using-diffusers/img2img)
- [Diffusers AutoPipeline API](https://huggingface.co/docs/diffusers/api/pipelines/auto_pipeline)
