"""Focused tests for the Day 15 marketing-image pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.marketing.product_prompt_builder import build_negative_prompt, build_product_prompt, find_product, load_product_catalog
from src.marketing.prompt_templates import get_prompt_template, load_prompt_library
from src.marketing.save_assets import ensure_output_directories, save_generation_metadata, update_asset_index


class Day15MarketingTests(unittest.TestCase):
    def test_product_metadata_loading(self):
        catalog = load_product_catalog()
        self.assertIn("products", catalog)
        self.assertTrue(catalog["products"])

    def test_missing_product_raises(self):
        self.assertIsNone(find_product(product_id="does-not-exist"))

    def test_prompt_library_and_template_selection(self):
        library = load_prompt_library()
        self.assertIn("templates", library)
        template = get_prompt_template("premium_studio")
        self.assertEqual(template["name"], "premium_studio")

    def test_positive_prompt_construction(self):
        product = load_product_catalog()["products"][0]
        prompt = build_product_prompt(product, template_name="premium_studio")
        self.assertIn(product["name"], prompt)
        self.assertIn(product["category"], prompt)

    def test_negative_prompt_construction(self):
        negative = build_negative_prompt("poor lighting", ["oversaturated colors"])
        self.assertIn("poor lighting", negative)
        self.assertIn("oversaturated colors", negative)

    def test_output_dir_creation_and_metadata_saving(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir, images_dir, metadata_dir = ensure_output_directories(Path(temp_dir) / "day15")
            self.assertTrue(base_dir.exists())
            self.assertTrue(images_dir.exists())
            self.assertTrue(metadata_dir.exists())

            metadata = save_generation_metadata(
                image_path=images_dir / "sample.png",
                product_name="Sample Product",
                product_id="SKU-SAMPLE",
                prompt_template="premium_studio",
                positive_prompt="positive text",
                negative_prompt="negative text",
                seed=7,
                width=512,
                height=512,
                inference_steps=20,
                guidance_scale=7.5,
                model_id="runwayml/stable-diffusion-v1-5",
                device="cpu",
                output_dir=base_dir,
            )
            self.assertTrue((metadata_dir / "sample_metadata.json").exists())
            self.assertIn("image_filename", metadata)

            index = update_asset_index(metadata, asset_index_path=base_dir / "asset_index.json")
            self.assertIn("generated_images", index)
            self.assertEqual(len(index["generated_images"]), 1)


if __name__ == "__main__":
    unittest.main()
