"""Train Logistic Regression and Linear SVM sentiment classifiers for Day 12."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.nlp.extract_keywords import extract_informative_terms, save_terms_csv
from src.nlp.evaluate_sentiment import evaluate_sentiment_model, export_model_comparison, save_confusion_matrix
from src.nlp.load_reviews import load_reviews
from src.nlp.preprocess_text import preprocess_review
from src.nlp.vectorize_text import build_vectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "day12"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "day12"


def _build_logistic_pipeline(vectorizer) -> Pipeline:
    return Pipeline([
        ("tfidf", vectorizer),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def _build_svm_pipeline(vectorizer) -> Pipeline:
    return Pipeline([
        ("tfidf", vectorizer),
        ("model", LinearSVC(C=1.0, random_state=42)),
    ])


def train_sentiment_model(
    dataset_directory: str | Path | None = None,
    max_reviews: int | None = 100_000,
    test_size: float = 0.2,
    random_state: int = 42,
    model_directory: str | Path | None = None,
    output_directory: str | Path | None = None,
    max_features: int = 5000,
    min_df: int = 2,
    max_df: float = 0.95,
) -> dict:
    """Train the Day 12 logistic regression and Linear SVM text classifiers."""
    records, dataset_summary, _ = load_reviews(dataset_directory=dataset_directory, max_reviews=max_reviews)
    texts = [preprocess_review(record["text"]) for record in records]
    labels = [int(record["label"]) for record in records]

    if len(set(labels)) < 2:
        raise ValueError("The loaded review dataset does not contain both positive and negative labels.")

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    model_dir = Path(model_directory) if model_directory is not None else MODEL_DIRECTORY
    output_dir = Path(output_directory) if output_directory is not None else OUTPUT_DIRECTORY
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    vectorizer = build_vectorizer(max_features=max_features, min_df=min_df, max_df=max_df)
    logistic_pipeline = _build_logistic_pipeline(vectorizer)
    svm_pipeline = _build_svm_pipeline(build_vectorizer(max_features=max_features, min_df=min_df, max_df=max_df))

    logistic_pipeline.fit(train_texts, train_labels)
    svm_pipeline.fit(train_texts, train_labels)

    results = {}
    model_comparison = []
    for name, pipeline in [("Logistic Regression", logistic_pipeline), ("Linear SVM", svm_pipeline)]:
        metrics = evaluate_sentiment_model(pipeline, test_texts, test_labels)
        results[name] = metrics
        model_comparison.append({
            "model_name": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        })

    best_model_name = max(model_comparison, key=lambda row: (row["f1_score"], row["accuracy"]))["model_name"]
    best_model = logistic_pipeline if best_model_name == "Logistic Regression" else svm_pipeline

    joblib.dump(logistic_pipeline, model_dir / "logistic_regression.joblib")
    joblib.dump(svm_pipeline, model_dir / "linear_svm.joblib")
    joblib.dump(best_model, model_dir / "best_sentiment_model.joblib")

    logistic_terms = extract_informative_terms(logistic_pipeline, top_n=20)
    svm_terms = extract_informative_terms(svm_pipeline, top_n=20)
    save_terms_csv(output_dir / "positive_terms.csv", logistic_terms["positive_terms"])
    save_terms_csv(output_dir / "negative_terms.csv", logistic_terms["negative_terms"])
    save_terms_csv(output_dir / "svm_positive_terms.csv", svm_terms["positive_terms"])
    save_terms_csv(output_dir / "svm_negative_terms.csv", svm_terms["negative_terms"])

    export_model_comparison(output_dir / "model_comparison.csv", model_comparison)
    classification_path = output_dir / "classification_report.txt"
    with classification_path.open("w", encoding="utf-8") as report_file:
        report_file.write("Logistic Regression\n")
        report_file.write(results["Logistic Regression"]["classification_report"])
        report_file.write("\n\nLinear SVM\n")
        report_file.write(results["Linear SVM"]["classification_report"])

    logistic_preds = logistic_pipeline.predict(test_texts)
    svm_preds = svm_pipeline.predict(test_texts)
    save_confusion_matrix(output_dir / "logistic_confusion_matrix.csv", test_labels, logistic_preds)
    save_confusion_matrix(output_dir / "svm_confusion_matrix.csv", test_labels, svm_preds)

    metadata = {
        "dataset_summary": dataset_summary,
        "train_size": len(train_texts),
        "test_size": len(test_texts),
        "random_state": random_state,
        "max_features": max_features,
        "min_df": min_df,
        "max_df": max_df,
        "best_model": best_model_name,
        "model_comparison": model_comparison,
        "results": results,
        "positive_terms": logistic_terms["positive_terms"],
        "negative_terms": logistic_terms["negative_terms"],
    }
    (model_dir / "day12_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    try:
        results = train_sentiment_model()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps({"best_model": results["best_model"], "train_size": results["train_size"]}, indent=2))


if __name__ == "__main__":
    main()
