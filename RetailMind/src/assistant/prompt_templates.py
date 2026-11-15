"""Reusable prompt templates for the Day 14 assistant."""

from __future__ import annotations


def build_summary_prompt(reviews: list[str], product_id: str | None = None) -> str:
    product_hint = f" for product {product_id}" if product_id else ""
    reviews_block = "\n".join(f"- {review.strip()}" for review in reviews if review and review.strip())
    return (
        f"Summarize the following customer reviews{product_hint} in a clear, business-friendly paragraph. "
        "Highlight the main positives, recurring complaints, and the likely product sentiment. "
        "Keep the summary actionable and concise.\n\n{reviews_block}"
    )


def build_support_prompt(question: str, history: list[dict], knowledge_context: str) -> str:
    history_block = "\n".join(
        f"{entry.get('role', 'user').title()}: {entry.get('content', '')}" for entry in history if entry.get("content")
    )
    return (
        "Answer the user using only the provided knowledge and conversation context. "
        "If the answer is not in the knowledge base, say so clearly and do not invent facts.\n\n"
        f"Conversation history:\n{history_block or 'No prior messages.'}\n\n"
        f"Knowledge context:\n{knowledge_context}\n\n"
        f"Question: {question}"
    )
