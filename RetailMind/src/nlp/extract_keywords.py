"""Extract informative terms for positive and negative sentiment."""

from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day12"


def extract_informative_terms(model, top_n: int = 20) -> dict:
    """Return the highest-weight positive and negative terms for a trained linear classifier."""
    if not hasattr(model, "named_steps"):
        raise ValueError("The model must be a scikit-learn Pipeline that contains a TF-IDF vectorizer and classifier.")
    vectorizer = model.named_steps["tfidf"]
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "coef_"):
        raise ValueError("The classifier must expose coefficients for informative word extraction.")
    feature_names = vectorizer.get_feature_names_out()
    coefficients = estimator.coef_[0]
    ranked = sorted(zip(feature_names, coefficients), key=lambda pair: pair[1], reverse=True)
    positive_terms = [
        {"term": term, "weight": float(weight)} for term, weight in ranked[:top_n]
    ]
    negative_terms = [
        {"term": term, "weight": float(weight)} for term, weight in sorted(ranked, key=lambda pair: pair[1])[:top_n]
    ]
    return {"positive_terms": positive_terms, "negative_terms": negative_terms}


def save_terms_csv(path: str | Path, terms: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["term", "weight"])
        writer.writeheader()
        for term in terms:
            writer.writerow({"term": term["term"], "weight": term["weight"]})


def main() -> None:
    print("Use the training pipeline to extract informative terms from a fitted model.")


if __name__ == "__main__":
    main()
