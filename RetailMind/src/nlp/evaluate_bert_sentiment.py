"""Evaluate the fine-tuned Day 13 BERT sentiment model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.nlp.bert_sentiment import DEFAULT_SENTIMENT_MODEL, SENTIMENT_MODEL_DIR, SENTIMENT_OUTPUT_DIR, build_review_text, load_bert_sentiment_model, load_sentiment_dataset


def evaluate_bert_sentiment(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 10_000,
    model_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    max_length: int = 128,
) -> dict:
    """Evaluate the saved BERT sentiment model and export a comparison summary."""
    split = load_sentiment_dataset(dataset_directory=dataset_directory, max_reviews=max_reviews)
    tokenizer, model = load_bert_sentiment_model(model_dir=model_dir or SENTIMENT_MODEL_DIR, model_name=model_name)
    output_dir = Path(output_dir) if output_dir is not None else SENTIMENT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    texts = split["test_texts"]
    labels = split["test_labels"]
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    import torch

    with torch.no_grad():
        logits = model(**encoded).logits
    predictions = np.argmax(logits.numpy(), axis=-1)
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "test_size": len(labels),
    }

    with (output_dir / "bert_sentiment_metrics.json").open("w", encoding="utf-8") as json_file:
        json.dump(metrics, json_file, indent=2)

    with (output_dir / "bert_sentiment_predictions.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["text", "actual_label", "predicted_label", "prediction_prob"])
        for review, actual, predicted in zip(texts, labels, predictions):
            writer.writerow([review, actual, int(predicted), float(np.max(torch.softmax(model(**tokenizer(review, truncation=True, padding=True, max_length=max_length, return_tensors="pt")).logits, dim=-1), dim=-1).values)])

    return metrics


def main() -> None:
    try:
        result = evaluate_bert_sentiment()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
