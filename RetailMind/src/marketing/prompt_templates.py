"""Prompt-library access utilities for Day 15 marketing generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY_PATH = PROJECT_ROOT / "data" / "marketing" / "prompt_library.json"


def load_prompt_library(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_LIBRARY_PATH
    if not target.exists():
        raise FileNotFoundError(f"Prompt library was not found at {target}. Create data/marketing/prompt_library.json before using day 15 prompts.")
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "templates" in payload:
        return payload
    return {"templates": []}


def get_prompt_template(template_name: str, path: str | Path | None = None) -> dict[str, Any]:
    payload = load_prompt_library(path)
    for template in payload.get("templates", []):
        if str(template.get("name", "")).lower() == str(template_name).lower():
            return template
    raise ValueError(f"Template '{template_name}' was not found in the prompt library.")
