"""OpenAI and OpenAI-compatible LLM Providers."""

import logging
import os
from typing import Any, Dict, Optional

import httpx

from .base import AuthenticationError, BaseProvider, ProviderRequestError

logger = logging.getLogger("counterfactual_pipeline")


class OpenAICompatibleProvider(BaseProvider):
    """Generic OpenAI-compatible REST API client."""

    def __init__(
        self,
        family: str = "openai_compatible",
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        rpm_limit: int = 30,
        timeout_sec: float = 60.0,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        super().__init__(family=family, model_name=model_name, rpm_limit=rpm_limit)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.extra_headers = extra_headers or {}
        self._use_max_completion_tokens = bool(
            self.family == "openai"
            and self.model_name.casefold().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        )
        self._requires_default_temperature = False
        self._http_client = httpx.Client(
            timeout=self.timeout_sec,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=16),
        )

    def _prepare_payload(self, payload: Dict[str, Any]) -> None:
        pass

    def _post(self, url, headers, payload):
        return self._http_client.post(url, headers=headers, json=payload)

    def _schema_unsupported(self, error: Dict[str, Any]) -> bool:
        return (
            error.get("code") == "unsupported_parameter"
            and error.get("param") == "response_format"
        )

    def _error_detail(self, detail: Any) -> str:
        return f": {detail}"

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        return self._call_api_with_response_format(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=None,
        )

    def _call_api_with_response_format(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, Any]],
    ) -> str:
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format
        if self.family == "openai" and self.model_name.casefold() == "gpt-6-luna":
            # Claim extraction and paraphrasing are bounded tasks; Luna supports
            # no-reasoning mode, avoiding hidden reasoning from consuming the
            # entire completion budget before any structured text is returned.
            payload["reasoning_effort"] = "none"
        if self._use_max_completion_tokens:
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        if self._requires_default_temperature:
            payload["temperature"] = 1.0
        self._prepare_payload(payload)

        url = f"{self.base_url}/chat/completions"
        resp = self._post(url, headers, payload)
        # Negotiate newer OpenAI model parameter rules once per provider. These
        # 400 responses are rejected before inference, so the corrected request
        # does not repeat a billable generation.
        for _ in range(4):
            if resp.status_code != 400:
                break
            try:
                body = resp.json()
            except ValueError:
                body = {}
            if isinstance(body, list) and body:
                body = body[0]
            error = body.get("error") if isinstance(body, dict) else None
            if not isinstance(error, dict):
                error = {}
            message = str(error.get("message", ""))
            if (
                self._schema_unsupported(error)
                and payload.get("response_format", {}).get("type") == "json_schema"
            ):
                logger.warning(
                    "[%s:%s] Structured JSON schema is unsupported; retrying with JSON mode",
                    self.family,
                    self.model_name,
                )
                payload["response_format"] = {"type": "json_object"}
                response_format = payload["response_format"]
                resp = self._post(url, headers, payload)
                continue
            if (
                error.get("code") == "unsupported_parameter"
                and error.get("param") == "max_tokens"
                and "max_completion_tokens" in message
                and "max_tokens" in payload
            ):
                self._use_max_completion_tokens = True
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                resp = self._post(url, headers, payload)
                continue
            if (
                error.get("code") == "unsupported_value"
                and error.get("param") == "temperature"
                and "Only the default" in message
                and payload.get("temperature") != 1.0
            ):
                self._requires_default_temperature = True
                payload["temperature"] = 1.0
                resp = self._post(url, headers, payload)
                continue
            break
        if resp.status_code in (401, 403):
            raise AuthenticationError(
                f"API [{self.family}:{self.model_name}] authentication failed HTTP {resp.status_code}"
                f"{self._error_detail(resp.text)}"
            )
        elif resp.status_code != 200:
            if 400 <= resp.status_code < 500 and resp.status_code not in (408, 409, 425, 429):
                logger.warning(
                    "[%s:%s] HTTP %s response body: %s",
                    self.family,
                    self.model_name,
                    resp.status_code,
                    resp.text[:400],
                )
                raise ProviderRequestError(self.family, self.model_name, resp.status_code)
            raise RuntimeError(
                f"API [{self.family}:{self.model_name}] returned HTTP {resp.status_code}"
                f"{self._error_detail(resp.text)}"
            )

        data = resp.json()
        self.record_usage(data.get("usage"))
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"API returned no choices{self._error_detail(data)}")
        if response_format and choices[0].get("finish_reason") == "length":
            raise RuntimeError("OpenAI JSON response was truncated at the completion token limit")

        content = choices[0].get("message", {}).get("content", "")
        return content

    def close(self) -> None:
        self._http_client.close()


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI API provider for models like gpt-6-luna or gpt-4o-mini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-6-luna",
        rpm_limit: int = 30,
        timeout_sec: float = 60.0,
    ):
        super().__init__(
            family="openai",
            model_name=model_name,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url="https://api.openai.com/v1",
            rpm_limit=rpm_limit,
            timeout_sec=timeout_sec,
        )
