"""Thin OpenAI-compatible LLM client wrapper for the Day 14 assistant."""

from __future__ import annotations

import json
import os
import math
from urllib.parse import urlsplit
from typing import Any

import requests


class LLMError(RuntimeError):
    """Sanitized API failure; never includes response bodies, URLs or credentials."""
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class LLMClient:
    """Call an OpenAI-compatible chat-completions endpoint when configured."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("RETAILMIND_LLM_API_KEY")
        self.base_url = ((base_url if base_url is not None else os.getenv("RETAILMIND_LLM_BASE_URL")) or "").strip()
        self.model = model if model is not None else (os.getenv("RETAILMIND_LLM_MODEL") or "gpt-4o-mini")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise ValueError("LLM timeout must be between 1 and 120 seconds.")
        self.timeout = timeout

    def is_configured(self) -> bool:
        try:
            parsed = urlsplit(self.base_url)
        except ValueError:
            return False
        return bool(self.api_key and self.api_key.strip() and self.model and self.model.strip()
                    and parsed.scheme in ("http", "https") and parsed.hostname
                    and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment)

    def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.2, max_tokens: int = 256) -> str:
        """Generate a completion using an OpenAI-compatible endpoint."""
        return self.generate_messages([
                {"role": "system", "content": system_prompt or "You are RetailMind's support assistant."},
                {"role": "user", "content": prompt},
            ], temperature=temperature, max_tokens=max_tokens)

    def generate_messages(self, messages, *, temperature=0.0, max_tokens=512):
        if not self.is_configured():
            raise LLMError("configuration", "LLM API is unavailable. Set RETAILMIND_LLM_API_KEY, RETAILMIND_LLM_BASE_URL and the model setting.")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise ValueError("max_tokens must be an integer from 1 to 2048.")
        if not messages or len(messages) > 20 or any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Invalid chat messages.")
        if len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) > 100000:
            raise ValueError("LLM messages exceed the application input limit.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        try:
            response = requests.post(endpoint, headers=headers, json=payload,
                                     timeout=(min(10, self.timeout), self.timeout), allow_redirects=False)
        except requests.Timeout:
            raise LLMError("timeout", "LLM request timed out; no generated answer is available.") from None
        except requests.RequestException:
            raise LLMError("connection", "LLM endpoint could not be reached.") from None
        if 300 <= response.status_code < 400:
            raise LLMError("redirect", "LLM endpoint redirected the request; configure its final API base URL.")
        if response.status_code >= 400:
            code = "authentication" if response.status_code in (401, 403) else "rate_limit" if response.status_code == 429 else "http_error"
            raise LLMError(code, f"LLM request failed (HTTP {response.status_code}); check API configuration or availability.")
        try:
            result = response.json()
            choice = result["choices"][0]
            text = choice["message"]["content"]
            if choice.get("finish_reason") == "length" or not isinstance(text, str) or not text.strip() or len(text) > 12000:
                raise ValueError("Incomplete or invalid completion.")
            return text.strip()
        except (KeyError, IndexError, TypeError, ValueError):
            raise LLMError("malformed_response", "LLM returned an incomplete or unexpected response format.") from None

    def generate_json(self, prompt: str, system_prompt: str | None = None) -> dict[str, Any]:
        text = self.generate(prompt, system_prompt=system_prompt, temperature=0.1, max_tokens=500)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_output": text}
