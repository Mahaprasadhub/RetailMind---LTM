# Day 14 — LLM Review Summaries and Support Assistant

## Objective

Day 14 adds an LLM-oriented assistant layer on top of the existing RetailMind review intelligence stack. The goal is to keep Day 12 and Day 13 sentiment work intact while adding a reusable review summarizer and a grounded customer support assistant that can answer product and policy questions with local knowledge and optional live LLM access.

## What was added

- `src/assistant/__init__.py`: package-level exports for the Day 14 assistant utilities.
- `src/assistant/knowledge_retriever.py`: loads product metadata and support policy text and retrieves the most relevant entries by keyword overlap.
- `src/assistant/review_summarizer.py`: summarizes one or more reviews using a Hugging Face summarization pipeline when available, with a deterministic offline fallback when the model or dependency is unavailable.
- `src/assistant/support_chatbot.py`: answers customer questions with grounded retrieval and conversation history.
- `src/assistant/conversation_manager.py`: tracks user and assistant turns for a session and supports new-chat and clear-history actions.
- `src/assistant/prompt_templates.py`: stores the prompt templates used for summarization and incident support.
- `src/assistant/llm_client.py`: wraps an OpenAI-compatible API client and checks for configuration before making live requests.
- `src/assistant/assistant_pipeline.py`: high-level convenience functions for summary generation and support answers.
- `data/knowledge_base/product_information.json`: sample catalog metadata used by the assistant.
- `data/knowledge_base/support_policies.txt`: support policy text used by the retrieval layer.
- `.env.example`: documents the environment variables needed for a live LLM integration.

## Why this matters

The earlier Day 12 and Day 13 work focused on review classification and routing. Day 14 adds the next layer: turning lots of raw review text into a short, actionable summary and enabling a customer-support bot that can answer grounded questions. This is useful for both product teams and support teams, and it remains modular enough for future Day 15 marketing-image work.

## Design choices

- A real LLM API call is optional and only happens when `RETAILMIND_LLM_API_KEY` and `RETAILMIND_LLM_BASE_URL` are configured.
- Summarization defaults to an offline fallback so the module keeps working in development and CI environments without a live model download.
- The knowledge base is local and explicit, so answers are anchored to product and policy content instead of fabricated text.
- Conversation history is kept per session and can be cleared or replaced with a fresh chat when desired.

## Important limitations

- The project does not include a production customer-support dataset or a live API key.
- The LLM-based path is intentionally gated behind environment variables and fails with a clear error if the configuration is missing.
- The knowledge base is a lightweight sample dataset intended to keep the assistant runnable and testable without requiring a large external knowledge corpus.
- The summarization model is optional and may require model download access; otherwise the code automatically uses the offline fallback summary.

## Validation

The Day 14 flow is validated with focused tests that check:

- review summarization returns a valid summary,
- product and policy retrieval finds relevant content,
- the support chatbot answers grounded questions and supports history clearing,
- the LLM client raises a clear error when it is not configured.

A real API request is not claimed because no production API key or live endpoint was configured during this session.

## Example execution

```powershell
python -m src.assistant.assistant_pipeline
python -m unittest tests.test_day14_assistant -v
```
