"""Thin OpenAI-compatible LLM client wrapper for the Day 14 assistant."""

from __future__ import annotations

import json
import os
from typing import Any

import requests


class LLMClient:
    """Call an OpenAI-compatible chat-completions endpoint when configured."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("RETAILMIND_LLM_API_KEY")
        self.base_url = (base_url or os.getenv("RETAILMIND_LLM_BASE_URL") or "").strip()
        self.model = model or os.getenv("RETAILMIND_LLM_MODEL") or "gpt-4o-mini"

    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def generate(self, prompt: str, system_prompt: str | None = None, temperature: float = 0.2, max_tokens: int = 256) -> str:
        """Generate a completion using an OpenAI-compatible endpoint."""
        if not self.is_configured():
            raise RuntimeError(
                "LLM API is not configured. Set RETAILMIND_LLM_API_KEY and RETAILMIND_LLM_BASE_URL "
                "before enabling live model calls."
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt or "You are RetailMind's support assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        endpoint = self.base_url.rstrip("/") + "/chat/completions"
        response = requests.post(endpoint, headers=headers, data=json.dumps(payload), timeout=30)
        if response.status_code >= 400:
            detail = response.text[:300].replace("\n", " ")
            raise RuntimeError(f"LLM request failed with status {response.status_code}: {detail}")

        result = response.json()
        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:  # pragma: no cover - defensive path
            raise RuntimeError(f"Unexpected API response format: {result}") from exc

    def generate_json(self, prompt: str, system_prompt: str | None = None) -> dict[str, Any]:
        text = self.generate(prompt, system_prompt=system_prompt, temperature=0.1, max_tokens=500)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_output": text}
