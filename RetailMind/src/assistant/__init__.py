"""RetailMind Day 14 assistant utilities for review summarization and customer support."""

from importlib import import_module

__all__ = [
    "ask_support_bot",
    "search_catalog",
    "TTSService",
    "ConversationManager",
    "generate_review_summary",
    "KnowledgeRetriever",
    "LLMClient",
    "load_product_catalog",
    "load_support_policy",
    "run_day14_demo",
    "summarize_reviews",
    "SupportChatbot",
]


def __getattr__(name):
    mapping = {
        "ask_support_bot": ("src.assistant.assistant_pipeline", "ask_support_bot"),
        "search_catalog": ("src.assistant.assistant_pipeline", "search_catalog"),
        "TTSService": ("src.assistant.tts", "TTSService"),
        "ConversationManager": ("src.assistant.conversation_manager", "ConversationManager"),
        "generate_review_summary": ("src.assistant.assistant_pipeline", "generate_review_summary"),
        "KnowledgeRetriever": ("src.assistant.knowledge_retriever", "KnowledgeRetriever"),
        "LLMClient": ("src.assistant.llm_client", "LLMClient"),
        "load_product_catalog": ("src.assistant.knowledge_retriever", "load_product_catalog"),
        "load_support_policy": ("src.assistant.knowledge_retriever", "load_support_policy"),
        "run_day14_demo": ("src.assistant.assistant_pipeline", "run_day14_demo"),
        "summarize_reviews": ("src.assistant.review_summarizer", "summarize_reviews"),
        "SupportChatbot": ("src.assistant.support_chatbot", "SupportChatbot"),
    }
    if name not in mapping:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = mapping[name]
    module = import_module(module_name, package=__package__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value
