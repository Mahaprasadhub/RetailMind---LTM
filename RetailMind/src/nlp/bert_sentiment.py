"""Reusable BERT sentiment utilities for Day 13."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.nlp.load_reviews import load_reviews

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SENTIMENT_MODEL = "bert-base-uncased"
SENTIMENT_MODEL_DIR = PROJECT_ROOT / "models" / "day13" / "bert_sentiment"
SENTIMENT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "day13" / "sentiment"


def build_review_text(record: dict) -> str:
    """Combine title and content while preserving the review context."""
    title = str(record.get("title") or "").strip()
    content = str(record.get("content") or record.get("text") or "").strip()
    parts = [part for part in (title, content) if part]
    return " ".join(parts)


def normalize_binary_label(value) -> int:
    """Convert a review label to the expected {0,1} binary encoding."""
    normalized = int(value)
    if normalized not in (0, 1):
        raise ValueError(f"Expected a binary label, received {value!r}.")
    return normalized


def ensure_bert_model_available(model_name: str = DEFAULT_SENTIMENT_MODEL) -> None:
    """Ensure the tokenizer and sequence-classification model can be loaded."""
    try:
        AutoTokenizer.from_pretrained(model_name)
        AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    except Exception as error:  # pragma: no cover - network/cache dependency
        raise RuntimeError(
            f"Unable to load the pretrained {model_name} BERT sentiment model. "
            "Verify internet access, Hugging Face cache permissions, and the model name. "
            "The project will keep the Day 12 classical baseline available as a fallback."
        ) from error


class BertReviewDataset(torch.utils.data.Dataset):
    """Minimal PyTorch dataset wrapper for BERT text classification."""

    def __init__(self, texts: Iterable[str], labels: Iterable[int], tokenizer, max_length: int = 128):
        self.texts = list(texts)
        self.labels = [int(label) for label in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, item: int) -> dict:
        text = self.texts[item]
        label = self.labels[item]
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.squeeze(0) for key, value in encoded.items()}
        encoded["labels"] = torch.tensor(label, dtype=torch.long)
        return encoded


def compute_sentiment_metrics(eval_pred) -> dict:
    """Return accuracy, precision, recall, and F1 for binary sentiment predictions."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }


def load_sentiment_dataset(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 10_000,
    random_state: int = 42,
    test_size: float = 0.2,
    validation_size: float = 0.1,
):
    """Load and split the local Amazon review dataset into train/validation/test partitions."""
    records, summary, _ = load_reviews(dataset_directory=dataset_directory, max_reviews=max_reviews)
    texts = [build_review_text(record) for record in records]
    labels = [normalize_binary_label(record["label"]) for record in records]
    if len(set(labels)) < 2:
        raise ValueError("The sentiment dataset must include both positive and negative labels.")

    from sklearn.model_selection import train_test_split

    min_class_count = min(labels.count(0), labels.count(1))
    if min_class_count < 6:
        split_ratio = max(test_size, 0.5)
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts,
            labels,
            test_size=split_ratio,
            random_state=random_state,
            stratify=labels,
        )
        return {
            "train_texts": train_texts,
            "val_texts": test_texts,
            "test_texts": test_texts,
            "train_labels": train_labels,
            "val_labels": test_labels,
            "test_labels": test_labels,
            "summary": summary,
        }

    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    val_fraction = validation_size / max(1.0 - test_size, 1e-6)
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts,
        temp_labels,
        test_size=val_fraction,
        random_state=random_state,
        stratify=temp_labels,
    )

    return {
        "train_texts": train_texts,
        "val_texts": val_texts,
        "test_texts": test_texts,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "summary": summary,
    }


def load_bert_sentiment_model(model_dir: str | Path | None = None, model_name: str = DEFAULT_SENTIMENT_MODEL):
    """Load the saved Day 13 BERT model and matching tokenizer."""
    resolved_model_dir = Path(model_dir) if model_dir is not None else SENTIMENT_MODEL_DIR
    if not resolved_model_dir.exists():
        raise FileNotFoundError(
            f"No Day 13 sentiment model was found at {resolved_model_dir}. "
            "Run python -m src.nlp.train_bert_sentiment to train it or ensure the model artifact is present."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(resolved_model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(resolved_model_dir), local_files_only=True)
    model.eval()
    return tokenizer, model


def predict_sentiment_batch(
    texts: list[str],
    model_dir: str | Path | None = None,
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    max_length: int = 128,
) -> list[dict]:
    """Predict sentiment labels and confidence scores for a batched list of review strings."""
    tokenizer, model = load_bert_sentiment_model(model_dir=model_dir, model_name=model_name)
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**encoded).logits
    probabilities = torch.softmax(logits, dim=-1)
    predictions = probabilities.argmax(dim=-1).tolist()
    confidences = probabilities.max(dim=-1).values.tolist()
    results = []
    for idx, prediction in enumerate(predictions):
        sentiment = "Positive" if int(prediction) == 1 else "Negative"
        results.append({
            "text": texts[idx],
            "prediction": int(prediction),
            "sentiment": sentiment,
            "confidence": float(confidences[idx]),
            "model_name": model_name,
        })
    return results


def predict_review_text(text: str, **kwargs) -> dict:
    """Predict sentiment for a single review string and return a compact result dictionary."""
    if text is None or not str(text).strip():
        raise ValueError("A non-empty review string is required.")
    result = predict_sentiment_batch([str(text)], **kwargs)[0]
    return {
        "cleaned_review": str(text).strip(),
        "prediction": result["prediction"],
        "sentiment": result["sentiment"],
        "confidence": result["confidence"],
        "model_name": result["model_name"],
    }


def export_sentiment_summary(metrics: dict, output_path: str | Path) -> None:
    """Persist a compact JSON summary of the sentiment evaluation results."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
