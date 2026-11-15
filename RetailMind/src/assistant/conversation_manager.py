"""Session-aware history tracking for the Day 14 support assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHAT_HISTORY_PATH = PROJECT_ROOT / "outputs" / "day14" / "chat_history.json"


class ConversationManager:
    """Stores conversation turns and enables new-chat and clear-history actions."""

    def __init__(self, session_id: str = "default", storage_path: str | Path | None = None) -> None:
        self.session_id = session_id
        self.storage_path = Path(storage_path) if storage_path is not None else DEFAULT_CHAT_HISTORY_PATH
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._history: list[dict[str, str]] = []
        self.load()

    def load(self) -> list[dict[str, str]]:
        if not self.storage_path.exists():
            self._history = []
            return self._history
        try:
            with self.storage_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict) and self.session_id in payload:
                self._history = payload.get(self.session_id, [])
            else:
                self._history = list(payload) if isinstance(payload, list) else []
        except (json.JSONDecodeError, OSError):
            self._history = []
        return self._history

    def save(self) -> None:
        payload: dict[str, Any] = {}
        if self.storage_path.exists():
            try:
                with self.storage_path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (json.JSONDecodeError, OSError):
                payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload[self.session_id] = self._history
        with self.storage_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def add_user_message(self, message: str) -> None:
        self._history.append({"role": "user", "content": message.strip()})
        self.save()

    def add_assistant_message(self, message: str) -> None:
        self._history.append({"role": "assistant", "content": message.strip()})
        self.save()

    def get_history(self) -> list[dict[str, str]]:
        return list(self._history)

    def clear(self) -> None:
        self._history = []
        self.save()

    def start_new_chat(self) -> "ConversationManager":
        new_manager = ConversationManager(session_id=f"{self.session_id}-new", storage_path=self.storage_path)
        new_manager.clear()
        return new_manager

    def __len__(self) -> int:
        return len(self._history)
