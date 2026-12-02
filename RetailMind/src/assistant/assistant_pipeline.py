"""Top-level interface for the Day 14 RetailMind assistant."""

from __future__ import annotations

from pathlib import Path

from .conversation_manager import ConversationManager
from .review_summarizer import summarize_reviews
from .support_chatbot import SupportChatbot

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "day14"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_review_summary(reviews: list[str], product_id: str | None = None) -> dict:
    return summarize_reviews(reviews, product_id=product_id)


def ask_support_bot(question: str, session_id: str = "default", use_llm: bool = False,
                    speak: bool = False, tts_service=None, audio_output_dir=None, *, mode="rag",
                    index_dir=None, rag_assistant=None, llm_client=None, top_k=3, filters=None,
                    lookup_service=None, tool_agent=None, orchestrator=None, local_lora_client=None) -> dict:
    manager = ConversationManager(session_id=session_id)
    chatbot = SupportChatbot(conversation_manager=manager,
                             tts_service=tts_service, rag_assistant=rag_assistant, index_dir=index_dir,
                             llm_client=llm_client, lookup_service=lookup_service, tool_agent=tool_agent,
                             orchestrator=orchestrator, local_lora_client=local_lora_client)
    return chatbot.answer_question(question, use_llm=use_llm, session_id=session_id,
                                   speak=speak, audio_output_dir=audio_output_dir, mode=mode, top_k=top_k, filters=filters)


def search_catalog(index_dir, *, text=None, image=None, session_id="default", speak=False,
                   product_search=None, tts_service=None, audio_output_dir=None, **search_settings):
    from src.multimodal.search import ProductSearch
    search = product_search if product_search is not None else ProductSearch(index_dir)
    chatbot = SupportChatbot(conversation_manager=ConversationManager(session_id=session_id),
                             product_search=search, tts_service=tts_service)
    return chatbot.search_products(text=text, image=image, speak=speak,
                                    audio_output_dir=audio_output_dir, **search_settings)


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
    print(f"Mode: {demo['chatbot_response']['mode']} | Status: {demo['chatbot_response']['status']}")
    print(demo["chatbot_response"]["answer"])


if __name__ == "__main__":
    main()
