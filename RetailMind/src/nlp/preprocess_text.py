"""Preprocess text for Day 12 sentiment analysis while preserving negation words."""

from __future__ import annotations

import re

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
except ModuleNotFoundError:  # pragma: no cover - exercised by installation path
    nltk = None
    stopwords = None
    word_tokenize = None

NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "cannot",
    "can't",
    "won't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "don't",
    "doesn't",
    "didn't",
    "didnt",
    "hardly",
    "barely",
}


def ensure_nltk_resources() -> None:
    """Download the NLTK sentence tokenizer and stopword corpus if needed."""
    if nltk is None:
        raise ModuleNotFoundError("NLTK is required for Day 12. Install it with pip install nltk.")
    for resource_name, kind in (("punkt", "tokenizers"), ("stopwords", "corpora")):
        try:
            if kind == "tokenizers":
                nltk.data.find(f"tokenizers/{resource_name}")
            else:
                nltk.data.find(f"corpora/{resource_name}")
        except LookupError:
            nltk.download(resource_name, quiet=True)


def clean_text(text: str | None) -> str:
    """Lowercase, strip HTML, URLs and punctuation, then collapse repeated whitespace."""
    if text is None:
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_text(text: str | None) -> list[str]:
    """Tokenize text with the NLTK word tokenizer and preserve negation-related terms."""
    if text is None:
        return []
    ensure_nltk_resources()
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return word_tokenize(cleaned)


def remove_stopwords(tokens: list[str] | None) -> list[str]:
    """Remove common English stopwords while keeping negation words that truly change sentiment."""
    if tokens is None:
        return []
    ensure_nltk_resources()
    stop_words = set(stopwords.words("english"))
    filtered = []
    for token in tokens:
        if token in stop_words and token not in NEGATION_WORDS:
            continue
        filtered.append(token)
    return filtered


def preprocess_review(text: str | None) -> str:
    """Clean, tokenize, drop stopwords, and return a single normalized review string."""
    tokens = tokenize_text(text)
    filtered = remove_stopwords(tokens)
    return " ".join(filtered)


def main() -> None:
    review = "This product is not great, but the delivery was fast! Visit https://example.com"
    print(preprocess_review(review))


if __name__ == "__main__":
    main()
