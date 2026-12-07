"""Local vLLM OpenAI-compatible Inference Server Provider."""

import logging
import os
from typing import Any, Dict, Optional

import httpx

from .base import AuthenticationError, BaseProvider, IncompleteResponseError, ProviderRequestError

logger = logging.getLogger("counterfactual_pipeline")


class LocalVLLMProvider(BaseProvider):
    """Provider for self-hosted vLLM OpenAI-compatible server (`http://127.0.0.1:8000/v1`)."""

    def __init__(
        self,
        model_name: str,
        api_model_name: Optional[str] = None,
        family: str = "vllm",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        rpm_limit: int = 600,
        timeout_sec: float = 120.0,
        request_overrides: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(family=family, model_name=model_name, rpm_limit=rpm_limit)
        self.api_model_name = (api_model_name or model_name).strip()
        resolved_base = base_url or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        self.base_url = resolved_base.rstrip("/")
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "vllm-local")
        self.timeout_sec = timeout_sec
        self.request_overrides = dict(request_overrides or {})
        self._http_client = httpx.Client(
            timeout=self.timeout_sec,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=64),
        )

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: Dict[str, Any] = {
            "model": self.api_model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 0.95,
        }
        reserved = {"model", "messages", "temperature", "max_tokens", "top_p"}
        collision = reserved.intersection(self.request_overrides)
        if collision:
            raise ValueError(
                "vLLM request overrides cannot replace standard fields: "
                + ", ".join(sorted(collision))
            )
        payload.update(self.request_overrides)

        url = f"{self.base_url}/chat/completions"
        resp = self._http_client.post(url, headers=headers, json=payload)
        if resp.status_code in (401, 403):
            raise AuthenticationError(
                f"vLLM server [{self.api_model_name}] authentication failed HTTP {resp.status_code}: {resp.text}"
            )
        elif resp.status_code != 200:
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 409, 425, 429):
                raise ProviderRequestError(self.family, self.model_name, resp.status_code)
            raise RuntimeError(
                f"vLLM server [{self.api_model_name}] returned HTTP {resp.status_code}: {resp.text}"
            )

        data = resp.json()
        self.record_usage(data.get("usage"))
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"vLLM server returned no choices: {data}")

        choice = choices[0]
        content = choice.get("message", {}).get("content", "")
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length" or not isinstance(content, str) or not content.strip():
            raise IncompleteResponseError(
                model_name=self.model_name,
                finish_reason=str(finish_reason or "empty_content"),
                usage=data.get("usage"),
            )
        return content

    def close(self) -> None:
        self._http_client.close()
