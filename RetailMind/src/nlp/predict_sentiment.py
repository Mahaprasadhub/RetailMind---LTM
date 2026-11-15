"""Reusable prediction helpers for Day 12 sentiment models and the Day 13 BERT default."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.nlp.preprocess_text import preprocess_review

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "day12" / "best_sentiment_model.joblib"
DEFAULT_BERT_MODEL_PATH = PROJECT_ROOT / "models" / "day13" / "bert_sentiment"


def _score_prediction(model, review_text: str) -> tuple[int, str, float | None]:
    prediction = int(model.predict([review_text])[0])
    label = "Positive" if prediction == 1 else "Negative"
    score = None
    if hasattr(model, "named_steps"):
        classifier = model.named_steps["model"]
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(model.named_steps["tfidf"].transform([review_text]))
            score = float(probabilities[0][1])
        elif hasattr(classifier, "decision_function"):
            score = float(classifier.decision_function(model.named_steps["tfidf"].transform([review_text]))[0])
    return prediction, label, score


def _predict_with_bert(review: str, model_path: str | Path = DEFAULT_BERT_MODEL_PATH):
    from src.nlp.bert_sentiment import predict_review_text

    return predict_review_text(review, model_dir=model_path)


def predict_review(review: str, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Predict the sentiment for a single review string. Uses BERT by default when available."""
    if review is None:
        raise ValueError("A review string is required to make a prediction.")
    review_text = str(review).strip()
    if not review_text:
        raise ValueError("A review string is required to make a prediction.")

    if Path(DEFAULT_BERT_MODEL_PATH).exists() and Path(model_path).samefile(DEFAULT_BERT_MODEL_PATH):
        return _predict_with_bert(review_text, model_path=DEFAULT_BERT_MODEL_PATH)

    if Path(DEFAULT_BERT_MODEL_PATH).exists() and str(model_path) == str(DEFAULT_MODEL_PATH):
        return _predict_with_bert(review_text, model_path=DEFAULT_BERT_MODEL_PATH)

    model = joblib.load(str(model_path))
    cleaned = preprocess_review(review)
    prediction, label, score = _score_prediction(model, cleaned)
    return {
        "cleaned_review": cleaned,
        "prediction": prediction,
        "sentiment": label,
        "score": score,
        "model_name": "day12_logistic_or_svm",
    }


def predict_reviews(reviews: list[str], model_path: str | Path = DEFAULT_MODEL_PATH) -> list[dict]:
    """Predict sentiment for multiple reviews."""
    if not isinstance(reviews, list):
        raise TypeError("reviews must be a list of review strings.")
    if Path(DEFAULT_BERT_MODEL_PATH).exists() and str(model_path) == str(DEFAULT_MODEL_PATH):
        return [_predict_with_bert(review, model_path=DEFAULT_BERT_MODEL_PATH) for review in reviews]

    model = joblib.load(str(model_path))
    cleaned_texts = [preprocess_review(review) for review in reviews]
    predictions = model.predict(cleaned_texts)
    result = []
    for review_text, prediction in zip(cleaned_texts, predictions):
        label = "Positive" if int(prediction) == 1 else "Negative"
        score = None
        if hasattr(model.named_steps["model"], "predict_proba"):
            probabilities = model.named_steps["model"].predict_proba(model.named_steps["tfidf"].transform([review_text]))
            score = float(probabilities[0][1])
        elif hasattr(model.named_steps["model"], "decision_function"):
            score = float(model.named_steps["model"].decision_function(model.named_steps["tfidf"].transform([review_text]))[0])
        result.append({
            "cleaned_review": review_text,
            "prediction": int(prediction),
            "sentiment": label,
            "score": score,
            "model_name": "day12_logistic_or_svm",
        })
    return result


def main() -> None:
    print(json.dumps(predict_review("The product quality is excellent and delivery was fast."), indent=2))


if __name__ == "__main__":
    main()
