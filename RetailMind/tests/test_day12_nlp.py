"""Focused tests for the Day 12 classical NLP sentiment pipeline."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.nlp.load_reviews import load_reviews
from src.nlp.predict_sentiment import predict_review, predict_reviews
from src.nlp.preprocess_text import preprocess_review
from src.nlp.train_sentiment import train_sentiment_model


class Day12NLPTests(unittest.TestCase):
    @staticmethod
    def _write_dataset(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        rows = [
            {"label": 1, "title": "excellent", "content": "The product quality is excellent and delivery was fast."},
            {"label": 1, "title": "fantastic", "content": "I love this item and the packaging was nice."},
            {"label": 1, "title": "great", "content": "Very happy with the product quality and service."},
            {"label": 1, "title": "love it", "content": "The shoes fit perfectly and are very comfortable."},
            {"label": 0, "title": "bad", "content": "The product was defective and the quality was poor."},
            {"label": 0, "title": "late", "content": "Delivery was late and the item arrived damaged."},
            {"label": 0, "title": "terrible", "content": "I did not like the quality and the fit was awful."},
            {"label": 0, "title": "disappointed", "content": "The item is not good and the return process was slow."},
        ]
        with (path / "amazon_reviews.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["label", "title", "content"])
            writer.writeheader()
            writer.writerows(rows)

    def test_load_reviews_and_preprocessing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "data"
            self._write_dataset(dataset_dir)
            rows, summary, _ = load_reviews(dataset_directory=dataset_dir, max_reviews=10)
            self.assertTrue(rows)
            self.assertEqual(summary["class_distribution"]["negative"], 4)
            self.assertEqual(summary["class_distribution"]["positive"], 4)
            cleaned = preprocess_review("This product is not good and the delivery was late")
            self.assertIn("not", cleaned)
            self.assertNotIn("the", cleaned)

    def test_train_model_save_and_predict(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "data"
            model_dir = Path(temp_dir) / "models"
            output_dir = Path(temp_dir) / "outputs"
            self._write_dataset(dataset_dir)
            metadata = train_sentiment_model(
                dataset_directory=dataset_dir,
                max_reviews=50,
                model_directory=model_dir,
                output_directory=output_dir,
                max_features=200,
                min_df=1,
            )
            self.assertIn(metadata["best_model"], {"Linear SVM", "Logistic Regression"})
            self.assertTrue((model_dir / "logistic_regression.joblib").is_file())
            self.assertTrue((model_dir / "linear_svm.joblib").is_file())
            self.assertTrue((model_dir / "best_sentiment_model.joblib").is_file())
            self.assertTrue((output_dir / "model_comparison.csv").is_file())
            self.assertTrue((output_dir / "positive_terms.csv").is_file())
            self.assertTrue((output_dir / "negative_terms.csv").is_file())

            single_prediction = predict_review("The product quality is excellent and delivery was fast.", model_dir / "best_sentiment_model.joblib")
            self.assertIn(single_prediction["sentiment"], {"Positive", "Negative"})
            multi_prediction = predict_reviews([
                "The item is not good and quality is poor.",
                "This is excellent and very fast.",
            ], model_dir / "best_sentiment_model.joblib")
            self.assertEqual(len(multi_prediction), 2)


if __name__ == "__main__":
    unittest.main()
