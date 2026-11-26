"""Mock expensive diffusion; exercise real image, MP4 and campaign persistence."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
from PIL import Image

from src.marketing.campaign_assets import asset_path, curate_campaign, save_selection, write_review
from src.marketing.day16 import main
from src.marketing.diffusion_pipeline import load_variation_pipeline
from src.marketing.marketing_image_generator import MarketingImageGenerator
from src.marketing.promo_video import create_promo_video
from src.marketing.variations import generate_variations


class Day16Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "catalog.jpg"
        Image.new("RGB", (96, 64), "red").save(self.source)
        self.calls = []

        def fake(**kwargs):
            self.calls.append(kwargs)
            color = "red" if len(self.calls) % 2 else "blue"
            return SimpleNamespace(images=[Image.new("RGB", (64, 64), color)])
        self.pipeline = Mock(side_effect=fake)
        self.pipeline.device = "cpu"
        del self.pipeline.scheduler

    def generate(self, **kwargs):
        params = dict(strengths=[0.3, 0.5], guidance_scales=[5, 7.5], width=64, height=64,
                      pipeline=self.pipeline, output_dir=self.root)
        params.update(kwargs)
        return generate_variations(self.source, "A premium red product", **params)

    def test_sweep_mapping_seed_and_metadata(self):
        result = self.generate(num_images=2)
        records = result["manifest"]["variations"]
        self.assertEqual(len(records), 8)
        self.assertEqual([(r["strength"], r["guidance_scale"], r["seed"]) for r in records],
                         [(s, g, seed) for s in [0.3, 0.5] for g in [5, 7.5] for seed in [42, 43]])
        self.assertEqual([call["generator"].initial_seed() for call in self.calls], [42, 43] * 4)
        self.assertEqual(self.calls[0]["image"].size, (64, 64))
        run = Path(result["run_dir"])
        self.assertTrue((run / "review.html").exists())
        self.assertEqual(len(json.loads((run / "asset_index.json").read_text())["generated_images"]), 8)
        self.assertEqual(len(list((run / "asset_metadata").glob("*.json"))), 8)
        self.assertEqual(len(result["manifest"]["source"]["sha256"]), 64)
        self.assertEqual(result["manifest"]["status"], "complete")

    def test_validation_precedes_pipeline_call(self):
        for params in [dict(strengths=[0]), dict(strengths=[float("nan")]),
                       dict(guidance_scales=[float("inf")]), dict(seed=-1),
                       dict(num_images=9), dict(width=65), dict(inference_steps=1),
                       dict(num_images=5), dict(strengths=[])]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.generate(**params)
        self.assertFalse(self.calls)

    def test_invalid_image_and_missing_prompt(self):
        self.source.write_text("not an image")
        with self.assertRaises(ValueError):
            self.generate()
        with self.assertRaises(ValueError):
            generate_variations(self.source, None, pipeline=self.pipeline)

    def test_generation_failure_retains_failed_manifest(self):
        self.pipeline.side_effect = RuntimeError("out of memory")
        with self.assertRaisesRegex(RuntimeError, "Partial run"):
            self.generate()
        manifest = json.loads(next((self.root / "runs").glob("*/manifest.json")).read_text())
        self.assertEqual(manifest["status"], "failed")
        with self.assertRaisesRegex(ValueError, "successfully completed"):
            write_review(next((self.root / "runs").iterdir()))

    def test_selection_campaign_zip_and_real_video(self):
        run = Path(self.generate()["run_dir"])
        ids = ["v004", "v001"]
        selection = save_selection(run, ids)
        result = curate_campaign(run, selection_file=run / "selection.json", duration=2, fps=8)
        target = Path(result["campaign_dir"])
        campaign = json.loads((target / "manifest.json").read_text())
        self.assertEqual(campaign["selected_ids"], ids)
        self.assertEqual([r["id"] for r in campaign["variations"]], ids)
        self.assertEqual(json.loads((run / "selection.json").read_text()), selection)
        self.assertIn("Download campaign ZIP", (run / "review.html").read_text(encoding="utf-8"))
        capture = cv2.VideoCapture(str(target / "promo.mp4"))
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 16)
            self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 8)
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            self.assertEqual(len(frames), 16)
            self.assertGreater(float(frames[0][:, :, 0].mean()), 200)  # blue first
            self.assertGreater(float(frames[-1][:, :, 2].mean()), 200)  # red last
        finally:
            capture.release()
        with ZipFile(result["zip_path"]) as archive:
            self.assertEqual(set(archive.namelist()), {"v004.png", "v001.png", "source.png", "promo.mp4", "preview.gif", "manifest.json"})
        with Image.open(target / "preview.gif") as preview:
            self.assertGreater(preview.n_frames, 1)
            self.assertEqual(preview.size, (256, 256))
        curate_campaign(run, duration=1, fps=4)  # Reuse persisted selection after restart.

    def test_reject_foreign_duplicate_missing_selections(self):
        run = Path(self.generate()["run_dir"])
        for ids in [[], ["v001", "v001"], ["missing"]]:
            with self.assertRaises(ValueError):
                save_selection(run, ids)
        foreign = self.root / "foreign.json"
        foreign.write_text(json.dumps({"run_id": "foreign", "selected_ids": ["v001", "v002"]}))
        with self.assertRaisesRegex(ValueError, "another run"):
            curate_campaign(run, selection_file=foreign)
        with self.assertRaises(ValueError):
            asset_path(run, "../../catalog.jpg")

    def test_video_validation_and_encoder_error(self):
        for kwargs in [dict(fps=0), dict(duration=float("nan")), dict(width=65), dict(duration=1, fps=1)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                create_promo_video([self.source] * 2, self.root / "clip.mp4", **kwargs)
        writer = Mock()
        writer.isOpened.return_value = False
        with patch("cv2.VideoWriter", return_value=writer), self.assertRaisesRegex(RuntimeError, "encoder"):
            create_promo_video([self.source] * 2, self.root / "clip.mp4", width=64, height=64)
        self.assertTrue(writer.release.called)

    def test_pipeline_reused_by_wrapper(self):
        wrapper = MarketingImageGenerator(output_dir=self.root)
        with patch("src.marketing.diffusion_pipeline.load_variation_pipeline", return_value=(self.pipeline, "cpu")) as loader:
            for _ in range(2):
                result = wrapper.generate_variations(self.source, "Product", width=64, height=64)
                self.assertTrue(Path(result["run_dir"]).is_relative_to(self.root))
        self.assertEqual(loader.call_count, 1)

    def test_cli_reports_errors(self):
        with self.assertRaises(SystemExit) as caught:
            main(["generate", "--image", str(self.source)])
        self.assertEqual(caught.exception.code, 1)

    def test_cuda_unavailable_is_explicit(self):
        with patch("src.marketing.diffusion_pipeline.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                load_variation_pipeline("unused", "cuda")

    def test_safety_checker_blocks_export(self):
        self.pipeline.side_effect = None
        self.pipeline.return_value = SimpleNamespace(images=[Image.new("RGB", (64, 64))], nsfw_content_detected=[True])
        with self.assertRaises(RuntimeError):
            self.generate()
        self.assertFalse(list((self.root / "runs").glob("*/generated_images/*.png")))

    def test_loader_uses_cpu_dtype_and_shares_components(self):
        import sys
        import torch
        auto = Mock()
        loaded = Mock()
        auto.from_pretrained.return_value = loaded
        auto.from_pipe.return_value = loaded
        loaded.to.return_value = loaded
        with patch.dict(sys.modules, {"diffusers": SimpleNamespace(AutoPipelineForImage2Image=auto)}):
            pipe, device = load_variation_pipeline("local-model", "cpu")
            self.assertEqual(device, "cpu")
            self.assertIs(pipe, loaded)
            self.assertEqual(auto.from_pretrained.call_args.kwargs["torch_dtype"], torch.float32)
            existing = object()
            load_variation_pipeline("local-model", "cpu", text_pipeline=existing)
            auto.from_pipe.assert_called_once_with(existing)


if __name__ == "__main__":
    unittest.main()
