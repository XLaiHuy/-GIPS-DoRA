"""Gemini through Google's OpenAI-compatible endpoint."""

import os
import re
from threading import Lock
from typing import Any

from .openai_provider import OpenAICompatibleProvider


def is_valid_api_key(key: str | None) -> bool:
    """Check for a configured credential and reject template placeholders."""
    value = (key or "").strip().lower()
    return (
        len(value) >= 8
        and any(ch.isalnum() for ch in value)
        and not (
            value.startswith(("your_", "your-", "insert_", "replace_", "${", "<",
                              "example_", "dummy_", "test_"))
            or value in {"placeholder", "changeme", "change_me", "[set]", "none", "null", "n/a"}
            or any(char.isspace() for char in value)
        )
    )


def gemini_key_pool(api_key: str | None = None) -> tuple[str, ...]:
    candidates = (
        api_key,
        os.getenv("GEMINI_API_KEY"),
        *re.split(r"[,;\s]+", os.getenv("GEMINI_API_KEYS", "")),
    )
    return tuple(dict.fromkeys(key.strip() for key in candidates if is_valid_api_key(key)))


class GeminiProvider(OpenAICompatibleProvider):
    """Rotate credentials after a rate-limit response, then defer to base retries."""

    def __init__(
        self,
        model_name="gemini-3.8-flash",
        api_key=None,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        rpm_limit=15,
        **kwargs,
    ):
        self._keys = gemini_key_pool(api_key)
        if not self._keys:
            raise ValueError("Configure GEMINI_API_KEY or GEMINI_API_KEYS")
        self._key_index = 0
        self._key_lock = Lock()
        self._dead_keys: set[str] = set()
        super().__init__(
            family="gemini", model_name=model_name, api_key=self._keys[0],
            base_url=base_url, rpm_limit=rpm_limit, **kwargs,
        )

    def _prepare_payload(self, payload: dict[str, Any]) -> None:
        if self.model_name == "gemini-3.8-flash":
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = max(payload["max_tokens"], 2048)

    def _schema_unsupported(self, error: dict[str, Any]) -> bool:
        return True  # Gemini can report schema rejection as a generic HTTP 400.

    def _error_detail(self, detail: Any) -> str:
        return ""  # Keep provider response bodies out of logs and exceptions.

    def _post(self, url, headers, payload):
        with self._key_lock:
            start = self._key_index
            dead = set(self._dead_keys)
        n_keys = len(self._keys)
        candidate_indices = [
            (start + offset) % n_keys
            for offset in range(n_keys)
            if self._keys[(start + offset) % n_keys] not in dead
        ]
        if not candidate_indices:
            candidate_indices = [(start + offset) % n_keys for offset in range(n_keys)]

        last_429 = None
        last_response = None
        for index in candidate_indices:
            key = self._keys[index]
            request_headers = {**headers, "Authorization": f"Bearer {key}"}
            response = super()._post(url, request_headers, payload)
            last_response = response
            if response.status_code == 429:
                last_429 = response
                with self._key_lock:
                    if self._key_index == index:
                        self._key_index = (index + 1) % n_keys
                continue
            is_dead_key = (
                response.status_code in (401, 402, 403)
                or (
                    response.status_code == 400
                    and "api key" in (getattr(response, "text", "") or "").lower()
                )
            )
            if is_dead_key:
                with self._key_lock:
                    self._dead_keys.add(key)
                    if self._key_index == index:
                        self._key_index = (index + 1) % n_keys
                continue
            return response
        return last_429 if last_429 is not None else last_response
