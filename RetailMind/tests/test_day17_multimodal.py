"""Day 17 checks use deterministic fake encoders/TTS and real WAV/NumPy/HTML I/O."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.assistant.conversation_manager import ConversationManager
from src.assistant.support_chatbot import SupportChatbot
from src.assistant.tts import TTSService, write_wav
from src.multimodal.catalog import file_hash, prepare_catalog, validate_catalog, write_json
from src.multimodal.clip_encoder import CLIPEncoder, normalize
from src.multimodal.day17 import main
from src.multimodal.review import render_response
from src.multimodal.search import ProductSearch, build_index


class FakeEncoder:
    def __init__(self):
        self.batch_sizes = []

    def settings(self):
        return {"model_id": "test-clip", "revision": "fixed", "resolved_revision": "fixed",
                "processor": {"size": 32}, "normalization": "L2", "dtype": "float32"}

    def encode_text(self, texts):
        self.batch_sizes.append(len(texts))
        return np.array([[0, 2, 0] if "blue" in text.lower() else [3, 0, 0] for text in texts], dtype=np.float32)

    def encode_images(self, paths):
        self.batch_sizes.append(len(paths))
        vectors = []
        for path in paths:
            with Image.open(path) as image:
                red, _, blue = image.convert("RGB").getpixel((0, 0))
            vectors.append([2, 0, 0] if red > blue else [0, 3, 0])
        return np.asarray(vectors, dtype=np.float32)


class Day17Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (32, 32), "red").save(self.images / "1.jpg")
        Image.new("RGB", (32, 32), "blue").save(self.images / "2.jpg")
        self.source = self.root / "catalog.json"
        self.rows = [
            {"product_id": "B", "name": "Item B", "description": "blue", "image_path": "images/1.jpg"},
            {"product_id": "A", "name": "Item A", "description": "red", "image_path": "images/2.jpg"},
        ]
        write_json(self.source, {"products": self.rows})
        self.encoder = FakeEncoder()

    def build(self):
        catalog = prepare_catalog(self.source)
        metadata = build_index(catalog, self.root / "index", encoder=self.encoder, batch_size=1)
        return ProductSearch(self.root / "index", encoder=self.encoder), metadata

    def bot(self, **kwargs):
        manager = ConversationManager("day17-test", self.root / "history.json")
        return SupportChatbot(conversation_manager=manager, **kwargs)

    def test_catalog_missing_invalid_duplicate_and_subset(self):
        (self.images / "bad.png").write_text("invalid image")
        extra = [self.rows[0], {"product_id": "missing", "name": "Unavailable"},
                 {"product_id": "bad", "name": "Broken", "image_path": "images/bad.png"},
                 {"product_id": "empty", "image_path": "images/1.jpg"}, {"name": "No ID"}]
        write_json(self.source, {"products": self.rows + extra})
        catalog = prepare_catalog(self.source)
        self.assertEqual(len(catalog["products"]), 2)
        self.assertEqual(len(catalog["skipped"]), 5)
        self.assertTrue(any("Duplicate" in r["reason"] for r in catalog["skipped"]))
        subset = prepare_catalog(self.source, limit=1)
        self.assertEqual(subset["scanned"], 1)
        self.assertTrue(subset["subset_limit_reached"])

    def test_csv_ids_and_descriptions(self):
        source = self.root / "styles.csv"
        with source.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "productDisplayName", "articleType", "baseColour"])
            writer.writeheader()
            writer.writerow({"id": 1, "productDisplayName": "Shirt", "articleType": "Tshirts", "baseColour": "red"})
        result = prepare_catalog(source)
        self.assertEqual(result["products"][0]["product_id"], "fashion:1")
        self.assertIn("Tshirts", result["products"][0]["description"])

    def test_normalize_invalid_and_unit_vectors(self):
        self.assertTrue(np.allclose(normalize([[3, 4]]), [[0.6, 0.8]]))
        for values in ([], [[0, 0]], [[float("nan"), 1]], [1, 2]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                normalize(values)

    def test_index_alignment_reload_and_bounded_batches(self):
        search, meta = self.build()
        self.assertEqual([p["product_id"] for p in search.products], ["B", "A"])
        self.assertEqual(meta["embedding_dimension"], 3)
        self.assertEqual(self.encoder.batch_sizes, [1, 1, 1, 1])
        self.assertTrue(np.allclose(np.linalg.norm(search.images, axis=1), 1))
        with patch.object(CLIPEncoder, "load", side_effect=AssertionError("Model should not load")):
            ProductSearch(self.root / "index")

    def test_text_image_and_description_ranking(self):
        search, _ = self.build()
        self.assertEqual(search.search(text="red")[0]["product_id"], "B")
        self.assertEqual(search.search(text="red", image_weight=0)[0]["product_id"], "A")
        self.assertEqual(search.search(image=self.images / "2.jpg")[0]["product_id"], "A")
        tied = search.search(text="red", image_weight=0.5)
        self.assertEqual([p["product_id"] for p in tied], ["A", "B"])
        self.assertEqual([p["rank"] for p in tied], [1, 2])
        self.assertEqual(len(search.search(text="red", top_k=100)), 2)

    def test_query_validation(self):
        search, _ = self.build()
        for kwargs in ({}, {"text": " "}, {"text": "x", "image": self.images / "1.jpg"},
                       {"text": "red", "top_k": 0}, {"text": "x", "top_k": True},
                       {"text": "red", "image_weight": float("nan")},
                       {"text": "red", "image_weight": -1}, {"text": "x" * 1001},
                       {"image": self.images / "1.jpg", "image_weight": 0.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                search.search(**kwargs)

    def test_stale_metadata_and_images(self):
        self.build()
        original = self.source.read_text()
        self.source.write_text(original + " ")
        with self.assertRaisesRegex(ValueError, "prepare and build"):
            ProductSearch(self.root / "index", encoder=self.encoder)
        self.source.write_text(original)
        Image.new("RGB", (32, 32), "green").save(self.images / "1.jpg")
        with self.assertRaisesRegex(ValueError, "image changed"):
            ProductSearch(self.root / "index", encoder=self.encoder)

    def test_corrupt_index_mapping_and_dimensions(self):
        _, metadata = self.build()
        path = self.root / "index" / metadata["arrays_file"]
        with np.load(path, allow_pickle=False) as arrays:
            images, texts = arrays["image_embeddings"], arrays["text_embeddings"]
        np.savez_compressed(path, image_embeddings=images, text_embeddings=texts,
                            product_ids=np.asarray(["A", "B"]))
        metadata["arrays_sha256"] = file_hash(path)
        write_json(self.root / "index/index.json", metadata)
        with self.assertRaisesRegex(ValueError, "mapping"):
            ProductSearch(self.root / "index", encoder=self.encoder)

    def test_corrupt_arrays_and_shape_rejected(self):
        _, metadata = self.build()
        metadata["embedding_dimension"] = 7
        write_json(self.root / "index/index.json", metadata)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            ProductSearch(self.root / "index", encoder=self.encoder)
        metadata["embedding_dimension"] = 3
        path = self.root / "index" / metadata["arrays_file"]
        path.write_bytes(b"not a numpy archive")
        metadata["arrays_sha256"] = file_hash(path)
        write_json(self.root / "index/index.json", metadata)
        with self.assertRaisesRegex(ValueError, "rerun prepare and build"):
            ProductSearch(self.root / "index", encoder=self.encoder)

    def test_clip_inference_uses_processor_and_model_once_loaded(self):
        import torch
        encoder = CLIPEncoder(device="cpu")
        encoder.model = Mock()
        encoder.model.config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=77))
        encoder.model.get_text_features.return_value = torch.tensor([[3.0, 4.0]])
        encoder.model.get_image_features.return_value = torch.tensor([[0.0, 5.0]])
        inputs = Mock()
        inputs.to.return_value = {}
        encoder.processor = Mock(return_value=inputs)
        self.assertTrue(np.allclose(encoder.encode_text(["red"]), [[0.6, 0.8]]))
        self.assertEqual(encoder.processor.call_args.kwargs["max_length"], 77)
        self.assertTrue(np.allclose(encoder.encode_images([self.images / "1.jpg"]), [[0, 1]]))
        with self.assertRaises(ValueError):
            encoder.encode_images([self.root / "missing.jpg"])

    def test_encoder_model_and_dimension_mismatch(self):
        search, _ = self.build()
        with patch.object(self.encoder, "settings", return_value={"model_id": "different"}):
            with self.assertRaisesRegex(ValueError, "encoder differs"):
                search.search(text="red")
        with patch.object(self.encoder, "encode_text", return_value=np.ones((1, 7))):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                search.search(text="red")

    def test_empty_catalog_and_bad_batch_shape(self):
        empty = prepare_catalog(self.source)
        empty["products"] = []
        with self.assertRaises(ValueError):
            build_index(empty, self.root / "index", encoder=self.encoder)
        with patch.object(self.encoder, "encode_images", return_value=np.ones((2, 7))):
            with self.assertRaisesRegex(ValueError, "shape"):
                build_index(prepare_catalog(self.source), self.root / "index", encoder=self.encoder, batch_size=1)

    def test_real_wav_sample_rate_clipping_and_invalid_audio(self):
        path = self.root / "audio.wav"
        duration = write_wav(path, [[-2.0, 0.0, 2.0]], 16000)
        with wave.open(str(path), "rb") as handle:
            self.assertEqual((handle.getframerate(), handle.getnchannels(), handle.getsampwidth()), (16000, 1, 2))
            self.assertEqual(np.frombuffer(handle.readframes(3), dtype="<i2").tolist(), [-32767, 0, 32767])
        self.assertEqual(duration, 3 / 16000)
        for audio, rate in (([], 16000), ([float("nan")], 16000), ([0], 0), ([[0], [1]], 16000)):
            with self.subTest(audio=audio, rate=rate), self.assertRaises(ValueError):
                write_wav(path, audio, rate)

    def test_tts_input_validation_does_not_load_model(self):
        service = TTSService()
        with patch.object(service, "load", side_effect=AssertionError("No model load expected")):
            for text in ("", " ", None, "a" * 1001):
                with self.assertRaises(ValueError):
                    service.synthesize(text)
            with self.assertRaises(ValueError):
                service.synthesize("Hello", seed=-1)

    def test_tts_inference_reuse_and_metadata(self):
        import torch
        service = TTSService(device="cpu")
        inputs = Mock()
        inputs.__getitem__ = Mock(return_value=torch.tensor([[1, 2]]))
        inputs.to.return_value = {}
        service.tokenizer = Mock(return_value=inputs)
        service.model = Mock(return_value=SimpleNamespace(waveform=torch.zeros((1, 160))))
        service.model.config = SimpleNamespace(sampling_rate=16000, _commit_hash="revision")
        for _ in range(2):
            result = service.synthesize("Hello", output_dir=self.root)
        self.assertEqual(result["sample_rate"], 16000)
        self.assertEqual(result["resolved_revision"], "revision")
        self.assertTrue(Path(result["audio_path"]).exists())
        self.assertEqual(service.model.call_count, 2)

    def test_optional_voice_success_failure_preserves_text_and_history(self):
        tts = Mock()
        tts.synthesize.return_value = {"audio_path": "reply.wav", "sample_rate": 16000}
        bot = self.bot(tts_service=tts)
        plain = bot.answer_question("What is the return window?", mode="legacy")
        self.assertNotIn("voice", plain)
        tts.synthesize.assert_not_called()
        spoken = bot.answer_question("What is the return window?", speak=True, mode="legacy")
        self.assertEqual(spoken["voice"]["status"], "ready")
        self.assertEqual(spoken["answer"], plain["answer"])
        tts.synthesize.side_effect = RuntimeError("Model unavailable")
        failed = bot.answer_question("What is the return window?", speak=True, mode="legacy")
        self.assertEqual(failed["voice"]["status"], "failed")
        self.assertEqual(failed["answer"], plain["answer"])
        self.assertEqual(len(bot.conversation_manager.get_history()), 6)

    def test_search_assistant_and_portable_review_audio(self):
        search, _ = self.build()
        audio = self.root / "test.wav"
        write_wav(audio, np.zeros(160), 16000)
        tts = Mock()
        tts.synthesize.return_value = {"audio_path": str(audio), "sample_rate": 16000}
        bot = self.bot(product_search=search, tts_service=tts)
        result = bot.search_products(text="red", top_k=1, speak=True)
        self.assertIn("B: Item B", result["answer"])
        self.assertEqual(len(bot.conversation_manager.get_history()), 2)
        result["question"] = "<script>alert(1)</script>"
        page = Path(render_response(result, self.root / "reports"))
        content = page.read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64,", content)
        self.assertIn("&lt;script&gt;", content)
        self.assertIn("Download WAV", content)
        self.assertIn("data:audio/wav;base64,", content)
        self.assertTrue((page.parent / "reply.wav").exists())

    def test_cli_errors_are_explicit(self):
        with self.assertRaises(SystemExit) as caught:
            main(["prepare", "--metadata", str(self.root / "missing.csv")])
        self.assertEqual(caught.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
