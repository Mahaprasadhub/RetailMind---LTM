"""Focused tests for the Day 14 assistant pipeline."""

from __future__ import annotations

import tempfile
import unittest

from src.assistant import KnowledgeRetriever, LLMClient, SupportChatbot
from src.assistant.conversation_manager import ConversationManager
from src.assistant.review_summarizer import summarize_reviews


class Day14AssistantTests(unittest.TestCase):
    def test_summarize_reviews_returns_summary(self):
        reviews = [
            "The product arrived quickly and the sound quality is excellent.",
            "Delivery was fast, but the packaging was damaged on arrival.",
            "The device is easy to set up and works reliably.",
        ]
        result = summarize_reviews(reviews, product_id="SKU-1001")
        self.assertEqual(result["review_count"], 3)
        self.assertIn("summary", result)
        self.assertTrue(result["summary"])

    def test_knowledge_retriever_finds_policy_and_product_matches(self):
        retriever = KnowledgeRetriever()
        matches = retriever.retrieve_knowledge("return window for unopened products")
        self.assertTrue(matches["products"] or matches["policy_matches"])

    def test_chatbot_answers_and_tracks_history(self):
        manager = ConversationManager(session_id="day14-test")
        manager.clear()
        chatbot = SupportChatbot(conversation_manager=manager)
        response = chatbot.answer_question("What is the return window for unopened products?", mode="legacy")
        self.assertIn("return", response["answer"].lower())
        self.assertGreater(len(manager.get_history()), 1)

        chatbot.clear_chat_history()
        self.assertEqual(len(manager.get_history()), 0)

    def test_llm_client_raises_without_api_configuration(self):
        client = LLMClient(api_key="", base_url="")
        with self.assertRaises(RuntimeError):
            client.generate("Hello")


if __name__ == "__main__":
    unittest.main()
