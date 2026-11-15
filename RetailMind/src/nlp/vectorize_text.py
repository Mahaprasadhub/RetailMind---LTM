"""Scikit-learn TF-IDF vectorization for Day 12 review sentiment analysis."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(
    max_features: int = 5000,
    min_df: int = 2,
    max_df: float = 0.95,
    ngram_range: tuple[int, int] = (1, 2),
) -> TfidfVectorizer:
    """Create a reusable vectorizer that keeps the feature space manageable."""
    return TfidfVectorizer(
        lowercase=False,
        strip_accents="unicode",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
    )
