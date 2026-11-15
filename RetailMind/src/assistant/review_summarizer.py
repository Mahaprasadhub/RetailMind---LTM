"""Review summarization utilities for Day 14 with a transformer fallback."""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

try:
    from transformers import pipeline
except ModuleNotFoundError:  # pragma: no cover - optional dependency path
    pipeline = None


def _model_cached(model_name: str) -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    if not cache_root.exists():
        return False
    expected = model_name.replace("/", "--")
    return any(cache_root.rglob(expected))


def _fallback_summary(reviews: list[str]) -> str:
    cleaned = [review.strip() for review in reviews if review and review.strip()]
    if not cleaned:
        return "No review text was provided for summarization."

    words = []
    for review in cleaned:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", review.lower())
        words.extend(token for token in tokens if token not in {"the", "and", "for", "with", "that", "this", "from", "but", "was", "were", "have", "has", "very", "more", "about"})

    counts = Counter(words)
    top_terms = [term for term, _ in counts.most_common(6)]
    if not top_terms:
        return "Customers are generally positive about the product experience and mention a few improvement opportunities."

    positive_terms = {"fast", "great", "easy", "quality", "love", "good", "excellent", "reliable", "perfect", "smooth", "clean"}
    negative_terms = {"slow", "late", "poor", "damaged", "missing", "refund", "issue", "problem", "defective", "broken"}

    positive_mentions = any(term in positive_terms for term in top_terms)
    negative_mentions = any(term in negative_terms for term in top_terms)

    if positive_mentions and negative_mentions:
        return (
            "Customers generally like the product for its quality and convenience, but some reviews also mention delivery "
            "delays, packaging concerns, or product issues that should be monitored."
        )
    if positive_mentions:
        return "Customers mostly praise the product for its quality, convenience, and overall value, with a generally positive sentiment."
    if negative_mentions:
        return "Customers report recurring concerns around delivery, product quality, and post-purchase support, suggesting a need for operational improvements."
    return "Customers share a balanced mix of feedback with a few practical concerns and some positive product sentiment."


def summarize_reviews(reviews: list[str], product_id: str | None = None, model_name: str | None = None) -> dict:
    """Create a short business-friendly summary from one or more reviews."""
    cleaned_reviews = [review.strip() for review in reviews if review and review.strip()]
    if not cleaned_reviews:
        return {
            "product_id": product_id,
            "review_count": 0,
            "summary": "No review text was provided for summarization.",
            "model": model_name or "fallback",
            "method": "fallback",
        }

    model = model_name or os.getenv("RETAILMIND_SUMMARY_MODEL", "sshleifer/distilbart-cnn-12-6")
    if pipeline is not None and os.getenv("RETAILMIND_ENABLE_LIVE_SUMMARY", "0").lower() in {"1", "true", "yes"}:
        try:
            summarizer = pipeline("summarization", model=model, device=-1)
            result = summarizer(" ".join(cleaned_reviews[:8]), max_length=120, min_length=30, do_sample=False)
            summary = result[0]["summary_text"].strip()
            return {
                "product_id": product_id,
                "review_count": len(cleaned_reviews),
                "summary": summary,
                "model": model,
                "method": "transformers",
            }
        except Exception:
            summary = _fallback_summary(cleaned_reviews)
            return {
                "product_id": product_id,
                "review_count": len(cleaned_reviews),
                "summary": summary,
                "model": model,
                "method": "fallback",
            }
    if pipeline is not None and _model_cached(model):
        try:
            summarizer = pipeline("summarization", model=model, local_files_only=True, device=-1)
            result = summarizer(" ".join(cleaned_reviews[:8]), max_length=120, min_length=30, do_sample=False)
            summary = result[0]["summary_text"].strip()
            return {
                "product_id": product_id,
                "review_count": len(cleaned_reviews),
                "summary": summary,
                "model": model,
                "method": "transformers",
            }
        except Exception:
            pass

    summary = _fallback_summary(cleaned_reviews)
    return {
        "product_id": product_id,
        "review_count": len(cleaned_reviews),
        "summary": summary,
        "model": model,
        "method": "fallback",
    }
