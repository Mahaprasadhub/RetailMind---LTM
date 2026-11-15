"""Top-level interface for the Day 14 RetailMind assistant."""

from __future__ import annotations

from pathlib import Path

from .conversation_manager import ConversationManager
from .knowledge_retriever import KnowledgeRetriever
from .review_summarizer import summarize_reviews
from .support_chatbot import SupportChatbot

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "day14"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_review_summary(reviews: list[str], product_id: str | None = None) -> dict:
    return summarize_reviews(reviews, product_id=product_id)


def ask_support_bot(question: str, session_id: str = "default", use_llm: bool = False) -> dict:
    manager = ConversationManager(session_id=session_id)
    chatbot = SupportChatbot(knowledge_retriever=KnowledgeRetriever(), conversation_manager=manager)
    return chatbot.answer_question(question, use_llm=use_llm, session_id=session_id)


def run_day14_demo() -> dict:
    sample_reviews = [
        "The speaker arrived quickly and the sound quality is excellent for the price.",
        "Delivery was fast, but the packaging was slightly damaged on arrival.",
        "The device is easy to set up and works reliably, although customer support took a while to respond.",
    ]
    summary = generate_review_summary(sample_reviews, product_id="SKU-1001")
    chatbot_response = ask_support_bot("What is the return window for unopened products?")
    return {"summary": summary, "chatbot_response": chatbot_response}


def main() -> None:
    demo = run_day14_demo()
    print("Review summary:")
    print(demo["summary"]["summary"])
    print("\nChatbot answer:")
    print(demo["chatbot_response"]["answer"])


if __name__ == "__main__":
    main()
