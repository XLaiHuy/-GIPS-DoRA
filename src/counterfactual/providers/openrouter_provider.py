"""OpenRouter API Provider for multi-vendor and OOD evaluations."""

import logging
import os
from typing import Any, Dict, Optional

from .openai_provider import OpenAICompatibleProvider

logger = logging.getLogger("counterfactual_pipeline")


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter provider for Claude Haiku and open-source models."""

    def __init__(
        self,
        model_name: str = "anthropic/claude-3.5-haiku",
        api_model_name: Optional[str] = None,
        family: str = "openrouter",
        api_key: Optional[str] = None,
        rpm_limit: int = 20,
        timeout_sec: float = 60.0,
        request_overrides: Optional[Dict[str, Any]] = None,
    ):
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.api_model_name = (api_model_name or model_name).strip()
        self.request_overrides = dict(request_overrides or {})
        headers = {
            "HTTP-Referer": "https://github.com/gips-dora-vietnamese-nlp",
            "X-Title": "GIPS-DoRA Research Pipeline",
        }
        super().__init__(
            family=family,
            model_name=model_name,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            rpm_limit=rpm_limit,
            timeout_sec=timeout_sec,
            extra_headers=headers,
        )

    def _prepare_payload(self, payload: Dict[str, Any]) -> None:
        payload["model"] = self.api_model_name
        for key, value in self.request_overrides.items():
            payload.setdefault(key, value)
