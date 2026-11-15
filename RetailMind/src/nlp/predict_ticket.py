"""Predict the review-derived support-ticket category using the Day 13 BERT routing model."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.nlp.prepare_ticket_data import RULES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "day13" / "bert_ticket_routing"


def predict_ticket_category(text: str, model_dir: str | Path = DEFAULT_MODEL_PATH, max_length: int = 128) -> dict:
    """Predict a review-derived support-ticket routing category and confidence score."""
    if text is None or not str(text).strip():
        raise ValueError("A non-empty ticket text string is required.")
    if not Path(model_dir).exists():
        raise FileNotFoundError(
            f"Ticket routing model not found at {model_dir}. Run python -m src.nlp.train_ticket_classifier to train it."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    encoded = tokenizer(str(text), truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encoded).logits
    probabilities = torch.softmax(logits, dim=-1)
    best_index = int(probabilities.argmax(dim=-1).item())
    category = list(RULES.keys())[best_index]
    confidence = float(probabilities[0, best_index].item())
    return {
        "prediction": category,
        "confidence": confidence,
        "model_name": "bert_ticket_routing",
    }


def main() -> None:
    print(json.dumps(predict_ticket_category("My order arrived late and I want a refund."), indent=2))


if __name__ == "__main__":
    main()
