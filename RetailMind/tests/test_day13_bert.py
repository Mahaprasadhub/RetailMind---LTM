"""Focused tests for the Day 13 BERT and ticket-routing pipeline scaffolding."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.nlp.integrate_nlp_pipeline import get_default_sentiment_model
from src.nlp.prepare_ticket_data import assign_ticket_category, prepare_ticket_data


class Day13BertTests(unittest.TestCase):
    @staticmethod
    def _write_review_dataset(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        rows = [
            {"label": 1, "title": "excellent", "content": "The product quality is excellent and delivery was fast."},
            {"label": 0, "title": "late", "content": "The package arrived late and the item was damaged."},
            {"label": 0, "title": "refund", "content": "I want a refund because the product was defective."},
            {"label": 1, "title": "billing", "content": "The billing was accurate and the payment was easy."},
        ]
        with (path / "amazon_reviews.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["label", "title", "content"])
            writer.writeheader()
            writer.writerows(rows)

    def test_assign_ticket_category(self):
        category, reason = assign_ticket_category("The product quality is poor and the item arrived late.")
        self.assertEqual(category, "Product Quality")
        self.assertIsInstance(reason, str)
        self.assertTrue(reason)

    def test_prepare_ticket_data_creates_proxy_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "data"
            output_csv = Path(temp_dir) / "proxy.csv"
            self._write_review_dataset(dataset_dir)
            metadata = prepare_ticket_data(dataset_directory=dataset_dir, max_reviews=10, output_csv_path=output_csv)
            self.assertTrue(output_csv.exists())
            self.assertIn("record_count", metadata)
            self.assertGreater(metadata["record_count"], 0)

    def test_default_model_selection_without_bert_artifacts(self):
        self.assertEqual(get_default_sentiment_model(), "day12_classical")


if __name__ == "__main__":
    unittest.main()
