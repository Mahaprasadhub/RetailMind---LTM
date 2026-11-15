# Day 12 Devlog: Classical NLP Sentiment Analysis for Reviews

**Date:** 2026-11-15

## Goal

Add a classical NLP sentiment-analysis pipeline to RetailMind AI for Amazon product reviews. The day builds on the project's existing incremental structure and keeps the new work modular and reusable for a later Day 13 transformer upgrade.

## Why this day matters

Customer sentiment is an important signal for a retail platform. Reviews often contain both product quality signals and service issues, and they are usually expressed in free-form text rather than structured columns. A classical NLP pipeline can still provide meaningful sentiment labels and explanatory terms before later moving to transformer models.

## Constraints and project rules

The implementation follows the task rules exactly:

- Use scikit-learn and NLTK only for the NLP workflow.
- Do not add TensorFlow, PyTorch, Hugging Face, pandas, or other unrelated libraries.
- Reuse the existing project architecture instead of creating a separate application.
- Keep the code beginner-friendly and easy to reuse.
- Do not fabricate evaluation metrics when the dataset is absent.

## Dataset and inspection strategy

The repo does not ship the Amazon review dataset. The loader therefore searches for existing CSV files under `data/` and common Amazon-review folder names, then inspects their real header names rather than assuming a fixed schema. It supports the expected Amazon Polarity fields (`label`, `title`, `content`) and a few common alternatives, while safely skipping empty rows and unparseable labels.

The implementation also caps the number of reviews loaded at a configurable value so a large dataset can be tested without filling memory unnecessarily.

## Preprocessing design

The Day 12 preprocessing module is intentionally simple but correct. It:

- lowercases text,
- strips HTML and URLs,
- removes punctuation and duplicate whitespace,
- tokenizes with NLTK,
- removes standard stopwords,
- keeps important negation words such as `not`, `no`, `nor`, and `never`.

This is crucial: a phrase like "not good" should stay negative even though the word "good" may otherwise look positive. Preserving negation is as important as removing filler words.

## TF-IDF and model choice

The text is transformed with scikit-learn's `TfidfVectorizer` using unigram and bigram features. The vectorizer is fit only on the training split, and the test data is transformed with the fitted vocabulary. This avoids leakage and keeps the pipeline consistent with proper model development.

Two models are trained and compared:

- Logistic Regression
- Linear SVM (`LinearSVC`)

Both use the same TF-IDF input and the same train/test split.

## Evaluation and important terms

The evaluation code computes:

- accuracy,
- precision,
- recall,
- F1-score,
- confusion matrix,
- classification report.

The keyword extraction step maps model coefficients to feature names and then saves the strongest positive and negative terms to CSV. These help identify repeated product strengths or common quality complaints, but they are only statistical associations and not direct proof of a specific product issue.

## Model persistence and prediction interface

The trained pipelines are saved under `models/day12/`:

- `logistic_regression.joblib`
- `linear_svm.joblib`
- `best_sentiment_model.joblib`

The project also saves under `outputs/day12/`:

- `model_comparison.csv`
- `classification_report.txt`
- `logistic_confusion_matrix.csv`
- `svm_confusion_matrix.csv`
- `positive_terms.csv`
- `negative_terms.csv`

The reusable prediction API accepts a review string or a list of review strings and returns the cleaned review, predicted label, and score.

## Testing and verification

The Day 12 workflow was validated with a temporary synthetic review dataset in `tests/test_day12_nlp.py`. The tests confirm:

- dataset loading,
- review cleaning,
- stopword removal while preserving negation words,
- tokenization,
- TF-IDF generation,
- model training,
- evaluation artifact creation,
- important-term extraction,
- model save/load,
- single-review and multi-review prediction.

No real Amazon review metrics are claimed until the actual Amazon dataset is available and executed locally.

## Files added or updated

Key files for this increment include:

- `src/nlp/__init__.py`
- `src/nlp/load_reviews.py`
- `src/nlp/preprocess_text.py`
- `src/nlp/vectorize_text.py`
- `src/nlp/train_sentiment.py`
- `src/nlp/evaluate_sentiment.py`
- `src/nlp/extract_keywords.py`
- `src/nlp/predict_sentiment.py`
- `tests/test_day12_nlp.py`
- `requirements.txt`
- `README.md`
- `project-documentation.md`

The next step, Day 13, can build on the same review-loading and prediction interfaces with a BERT-based model while keeping the classical NLP baseline intact.
