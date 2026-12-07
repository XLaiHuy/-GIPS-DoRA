"""Tests for Model Router, Providers, Rate-Limiting, and Retry Logic."""

import time
import pytest

from src.counterfactual.providers.base import AuthenticationError, BaseProvider, ProviderRequestError
from src.counterfactual.providers.openai_provider import OpenAIProvider
from src.counterfactual.providers.openrouter_provider import OpenRouterProvider
from src.counterfactual.providers.wandb_provider import WandbProvider
from src.counterfactual.router import ModelRouter


def test_router_groups_classification():
    seen_models = ModelRouter.get_models_for_group("seen")
    assert "meta-llama/Llama-3.3-70B-Instruct" in seen_models
    assert "deepseek-ai/DeepSeek-V3.1" in seen_models
    assert "gpt-6-luna" in seen_models

    unseen_models = ModelRouter.get_models_for_group("unseen")
    assert "google/gemma-4-31B-it" in unseen_models
    assert "Qwen/Qwen3.8-27B" in unseen_models
    assert "anthropic/claude-3.5-haiku" in unseen_models

    extensible_models = ModelRouter.get_models_for_group("extensible")
    assert "THUDM/glm-5.3" in extensible_models
    assert "moonshotai/kimi-k2.6" in extensible_models
    assert "openai/gpt-oss-120b" in extensible_models

    all_models = ModelRouter.list_supported_models()
    assert len(all_models) >= 9


def test_rate_limiting_throttling():
    class DummyProvider(BaseProvider):
        def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
            return "ok"

    provider = DummyProvider(family="test", model_name="dummy", rpm_limit=60)
    # min_interval_sec should be 1.0s
    assert provider.min_interval_sec == 1.0

    t0 = time.time()
    provider.generate("sys", "user")
    provider.generate("sys", "user")
    t1 = time.time()
    elapsed = t1 - t0
    assert elapsed >= 0.95, f"Rate limiting did not throttle calls: elapsed={elapsed:.3f}s"


def test_exponential_backoff_retry_on_transient_failure():
    class FlakyProvider(BaseProvider):
        def __init__(self):
            super().__init__(
                family="flaky",
                model_name="flaky-v1",
                rpm_limit=1000,
                max_retries=3,
                base_backoff_sec=0.01,
            )
            self.attempts = 0

        def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
            self.attempts += 1
            if self.attempts < 3:
                raise RuntimeError("Transient 503 Service Unavailable")
            return "Success after retry"

    flaky = FlakyProvider()
    result = flaky.generate("sys", "user")
    assert result == "Success after retry"
    assert flaky.attempts == 3
    assert flaky.total_errors == 2


def test_immediate_abort_on_auth_failure():
    class AuthFailProvider(BaseProvider):
        def __init__(self):
            super().__init__(
                family="auth",
                model_name="auth-v1",
                rpm_limit=1000,
                max_retries=5,
                base_backoff_sec=0.01,
            )
            self.attempts = 0

        def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
            self.attempts += 1
            raise AuthenticationError("HTTP 401 Unauthorized: Invalid API Key")

    auth_provider = AuthFailProvider()
    with pytest.raises(AuthenticationError, match="401"):
        auth_provider.generate("sys", "user")

    # MUST NOT retry when auth fails
    assert auth_provider.attempts == 1, "Must immediately abort on 401/403 without retrying"


def test_provider_headers_and_endpoints():
    wandb = WandbProvider(
        api_key="test_wandb_key",
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        base_url="https://api.inference.wandb.ai/v1",
    )
    assert wandb.api_key == "test_wandb_key"
    assert wandb.base_url == "https://api.inference.wandb.ai/v1"

    openai = OpenAIProvider(
        api_key="test_openai_key",
        model_name="gpt-6-luna",
    )
    assert openai.api_key == "test_openai_key"

    openrouter = OpenRouterProvider(
        api_key="test_openrouter_key",
        model_name="anthropic/claude-3.5-haiku",
    )
    assert openrouter.api_key == "test_openrouter_key"
    assert "HTTP-Referer" in openrouter.extra_headers
    assert "X-Title" in openrouter.extra_headers


def test_qwen_router_sends_thinking_disabled_to_wandb(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "unit-wandb-key")
    provider = ModelRouter(strict=True).get_provider("Qwen/Qwen3.8-27B")

    class Response:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }

    class Client:
        payload = None

        def post(self, _url, *, headers, json):
            self.payload = json
            return Response()

    client = Client()
    real_client = provider._http_client
    provider._http_client = client
    try:
        assert provider._call_api("system", "user", 0.0, 32) == "ok"
        assert client.payload["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        provider._http_client = real_client
        provider.close()


def test_wandb_rejects_nonempty_truncated_completion():
    provider = WandbProvider(api_key="unit-wandb-key", model_name="Qwen/Qwen3.8-27B")

    class Response:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "partial but plausible text"}, "finish_reason": "length"}
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 32},
            }

    class Client:
        def post(self, *_args, **_kwargs):
            return Response()

        def close(self):
            pass

    provider._http_client = Client()
    with pytest.raises(RuntimeError, match="finish_reason=length") as error:
        provider._call_api("system", "user", 0.0, 32)

    assert "partial but plausible text" not in str(error.value)
    assert not hasattr(error.value, "content")
    assert error.value.usage == {"prompt_tokens": 120, "completion_tokens": 32}


def test_wandb_does_not_drop_unsupported_qwen_request_override(monkeypatch):
    provider = WandbProvider(
        model_name="Qwen/Qwen3.8-27B",
        api_key="unit-wandb-key",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    )
    captured = {}

    class Response:
        status_code = 400
        text = "unsupported chat_template_kwargs"

    class Client:
        calls = 0

        def post(self, _url, headers, json):
            self.calls += 1
            captured["headers"] = headers
            captured["payload"] = json
            return Response()

    client = Client()
    provider._http_client = client
    monkeypatch.setattr(BaseProvider, "_rate_limit_throttle", lambda _self: None)
    monkeypatch.setattr("src.counterfactual.providers.base.time.sleep", lambda _seconds: None)
    with pytest.raises(ProviderRequestError, match="HTTP 400") as error:
        provider.generate(
            system_prompt="system",
            user_prompt="user",
            temperature=0.2,
            max_tokens=100,
        )

    assert client.calls == 1
    assert "unsupported chat_template_kwargs" not in str(error.value)
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_openai_does_not_retry_non_transient_client_errors(monkeypatch):
    provider = OpenAIProvider(api_key="unit-openai-key", model_name="gpt-6-luna")

    class Response:
        status_code = 400
        text = "invalid request details"

        def json(self):
            return {"error": {"code": "invalid_request_error", "param": "unknown_option"}}

    class Client:
        calls = 0

        def post(self, *_args, **_kwargs):
            self.calls += 1
            return Response()

    client = Client()
    provider._http_client = client
    monkeypatch.setattr(BaseProvider, "_rate_limit_throttle", lambda _self: None)
    monkeypatch.setattr("src.counterfactual.providers.base.time.sleep", lambda _seconds: None)
    with pytest.raises(ProviderRequestError, match="HTTP 400") as error:
        provider.generate(
            system_prompt="system",
            user_prompt="user",
            temperature=0.2,
            max_tokens=100,
        )

    assert client.calls == 1
    assert "invalid request details" not in str(error.value)
