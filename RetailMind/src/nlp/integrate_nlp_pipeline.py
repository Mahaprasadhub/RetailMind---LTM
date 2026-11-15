"""Coordinate the classical and transformer-based NLP sentiment pipelines."""

from __future__ import annotations

from pathlib import Path

from src.nlp.predict_sentiment import predict_review as predict_classical_review

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BERT_MODEL_DIR = PROJECT_ROOT / "models" / "day13" / "bert_sentiment"


def get_default_sentiment_model() -> str:
    """Return the preferred sentiment model name while preserving the older baselines as fallbacks."""
    return "bert_sentiment" if BERT_MODEL_DIR.exists() else "day12_classical"


def predict_sentiment(review: str, prefer_bert: bool = True):
    """Run the Day 13 sentiment pipeline by default, falling back to the Day 12 classical model when required."""
    if prefer_bert and BERT_MODEL_DIR.exists():
        from src.nlp.bert_sentiment import predict_review_text

        return predict_review_text(review, model_dir=BERT_MODEL_DIR)
    return predict_classical_review(review)


def main() -> None:
    print({"default_model": get_default_sentiment_model()})


if __name__ == "__main__":
    main()
