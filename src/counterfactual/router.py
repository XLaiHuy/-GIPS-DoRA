"""Model Router for GIPS-DoRA Counterfactual Generation.

Directs requests to:
- Train / Seen Group: Llama-3.3-70B (W&B), DeepSeek-V3.1 (W&B), GPT-6 Luna (OpenAI).
- Test / Unseen OOD Group: Gemma-4-31B-it (W&B), Qwen3.8-27B (W&B), Claude 3.5 Haiku (OpenRouter).
- Extensible W&B Inference: GLM-5.3, Kimi-K2.6, GPT-OSS-120B.
- MockLLMProvider: Activated when offline, in dry-run/testing mode, or forced via --mock.

Adheres strictly to the R4 Mock Auto-Disable Contract:
Mock provider is automatically disabled whenever valid real API credentials are configured.
"""

from dataclasses import dataclass, field
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when running inference/training in minimal GPU envs
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

from .providers.base import BaseProvider
from .providers.gemini_provider import GeminiProvider, gemini_key_pool
from .providers.mock_provider import MockLLMProvider
from .providers.nvidia_provider import NvidiaProvider
from .providers.openai_provider import OpenAIProvider
from .providers.openrouter_provider import OpenRouterProvider
from .providers.vllm_provider import LocalVLLMProvider
from .providers.wandb_provider import WandbProvider

logger = logging.getLogger("counterfactual_pipeline")


class MissingAPIKeyError(KeyError):
    """Raised when an API key is required in production mode but not provided."""
    pass


@dataclass
class ModelDescriptor:
    model_name: str
    provider_type: str  # 'wandb', 'nvidia', 'openai', 'openrouter', 'gemini', 'mock'
    family: str
    tier: str  # 'train_seen', 'test_unseen', 'extensible'
    default_rpm: int
    env_key_var: str
    api_endpoint: Optional[str] = None
    api_model_name: Optional[str] = None
    env_api_model_var: Optional[str] = None
    request_overrides: Dict[str, Any] = field(default_factory=dict)


MODEL_REGISTRY: Dict[str, ModelDescriptor] = {
    # Train / Seen Models
    "meta-llama/Llama-3.3-70B-Instruct": ModelDescriptor(
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        provider_type="wandb",
        family="wandb_llama",
        tier="train_seen",
        default_rpm=90,
        env_key_var="WANDB_API_KEY",
    ),
    "deepseek-ai/DeepSeek-V3.1": ModelDescriptor(
        model_name="deepseek-ai/DeepSeek-V3.1",
        provider_type="wandb",
        family="wandb_deepseek",
        tier="train_seen",
        default_rpm=30,
        env_key_var="WANDB_API_KEY",
    ),
    "deepseek-ai/DeepSeek-V4.1-Flash": ModelDescriptor(
        model_name="deepseek-ai/DeepSeek-V4.1-Flash",
        provider_type="wandb",
        family="wandb_deepseek",
        tier="train_seen",
        default_rpm=90,
        env_key_var="WANDB_API_KEY",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "gpt-6-luna": ModelDescriptor(
        model_name="gpt-6-luna",
        provider_type="openai",
        family="openai",
        tier="train_seen",
        default_rpm=180,
        env_key_var="OPENAI_API_KEY",
    ),
    "gpt-4o-mini": ModelDescriptor(
        model_name="gpt-4o-mini",
        provider_type="openai",
        family="openai",
        tier="train_seen",
        default_rpm=30,
        env_key_var="OPENAI_API_KEY",
    ),
    # Test / Unseen OOD Models
    "google/gemma-4-31B-it": ModelDescriptor(
        model_name="google/gemma-4-31B-it",
        provider_type="wandb",
        family="wandb_gemma",
        tier="test_unseen",
        default_rpm=90,
        env_key_var="WANDB_API_KEY",
    ),
    "Qwen/Qwen3.8-27B": ModelDescriptor(
        model_name="Qwen/Qwen3.8-27B",
        provider_type="wandb",
        family="wandb_qwen",
        tier="test_unseen",
        default_rpm=90,
        env_key_var="WANDB_API_KEY",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "anthropic/claude-3.5-haiku": ModelDescriptor(
        model_name="anthropic/claude-3.5-haiku",
        provider_type="openrouter",
        family="openrouter",
        tier="test_unseen",
        default_rpm=20,
        env_key_var="OPENROUTER_API_KEY",
    ),
    "anthropic/claude-haiku-5.5": ModelDescriptor(
        model_name="anthropic/claude-haiku-5.5",
        provider_type="openrouter",
        family="openrouter",
        tier="test_unseen",
        default_rpm=60,
        env_key_var="OPENROUTER_API_KEY",
        request_overrides={"reasoning": {"effort": "none"}},
    ),
    "gemini-3.5-flash-lite": ModelDescriptor(
        model_name="gemini-3.5-flash-lite",
        provider_type="gemini",
        family="gemini",
        tier="test_unseen",
        default_rpm=8,
        env_key_var="GEMINI_API_KEY",
    ),
    "MiniMaxAI/MiniMax-M3": ModelDescriptor(
        model_name="MiniMaxAI/MiniMax-M3",
        provider_type="wandb",
        family="wandb_minimax",
        tier="test_unseen",
        default_rpm=90,
        env_key_var="WANDB_API_KEY",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "mistralai/mistral-small-2603": ModelDescriptor(
        model_name="mistralai/mistral-small-2603",
        provider_type="openrouter",
        family="openrouter",
        tier="test_unseen",
        default_rpm=60,
        env_key_var="OPENROUTER_API_KEY",
    ),
    "moonshotai/Kimi-K2.6": ModelDescriptor(
        model_name="moonshotai/Kimi-K2.6",
        provider_type="openrouter",
        family="openrouter",
        tier="test_unseen",
        default_rpm=60,
        env_key_var="OPENROUTER_API_KEY",
        api_model_name="moonshotai/kimi-k2.6",
        request_overrides={"reasoning": {"effort": "none"}},
    ),
    "moonshotai/kimi-k3.1-pro": ModelDescriptor(
        model_name="moonshotai/kimi-k3.1-pro",
        provider_type="nvidia",
        family="nvidia_kimi",
        tier="test_unseen",
        default_rpm=22,
        env_key_var="NVIDIA_API_KEY",
        api_model_name="moonshotai/kimi-k3.1-pro",
        env_api_model_var="NVIDIA_KIMI_MODEL",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B": ModelDescriptor(
        model_name="nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
        provider_type="nvidia",
        family="nvidia_nemotron",
        tier="test_unseen",
        default_rpm=8,
        env_key_var="NVIDIA_API_KEY",
        api_model_name="nvidia/nemotron-3-ultra-550b-a55b",
        env_api_model_var="NVIDIA_NEMOTRON_MODEL",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "poolside/laguna-xs-2.1": ModelDescriptor(
        model_name="poolside/laguna-xs-2.1",
        provider_type="nvidia",
        family="nvidia_poolside",
        tier="train_seen",
        default_rpm=18,
        env_key_var="NVIDIA_API_KEY",
        api_model_name="poolside/laguna-xs-2.1",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "minimaxai/minimax-m3.1-flash": ModelDescriptor(
        model_name="minimaxai/minimax-m3.1-flash",
        provider_type="nvidia",
        family="nvidia_minimax",
        tier="train_seen",
        default_rpm=15,
        env_key_var="NVIDIA_API_KEY",
        api_model_name="minimaxai/minimax-m3.1-flash",
        request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
    ),
    # Self-Hosted GCP L4 vLLM Seen Models (5 Seen -> 9 Unseen full isolation)
    "THUDM/glm-4-9b-chat": ModelDescriptor(
        model_name="THUDM/glm-4-9b-chat",
        provider_type="vllm",
        family="vllm_glm",
        tier="train_seen",
        default_rpm=600,
        env_key_var="VLLM_BASE_URL",
        api_model_name="THUDM/glm-4-9b-chat",
    ),
    "microsoft/phi-4": ModelDescriptor(
        model_name="microsoft/phi-4",
        provider_type="vllm",
        family="vllm_phi",
        tier="train_seen",
        default_rpm=600,
        env_key_var="VLLM_BASE_URL",
        api_model_name="microsoft/phi-4",
    ),
    # Extensible W&B Inference Models
    "THUDM/glm-5.3": ModelDescriptor(
        model_name="THUDM/glm-5.3",
        provider_type="wandb",
        family="wandb_glm",
        tier="extensible",
        default_rpm=30,
        env_key_var="WANDB_API_KEY",
    ),
    "moonshotai/kimi-k2.6": ModelDescriptor(
        model_name="moonshotai/kimi-k2.6",
        provider_type="wandb",
        family="wandb_kimi",
        tier="extensible",
        default_rpm=30,
        env_key_var="WANDB_API_KEY",
    ),
    "openai/gpt-oss-120b": ModelDescriptor(
        model_name="openai/gpt-oss-120b",
        provider_type="wandb",
        family="wandb_gpt_oss",
        tier="extensible",
        default_rpm=30,
        env_key_var="WANDB_API_KEY",
    ),
}

for _gemini_model in ("gemini-3.8-flash", "gemini-2.5-flash"):
    MODEL_REGISTRY[_gemini_model] = ModelDescriptor(
        model_name=_gemini_model,
        provider_type="gemini",
        family="gemini",
        tier="extensible",
        default_rpm=15,
        env_key_var="GEMINI_API_KEY",
    )


def _is_valid_api_key(key: Optional[str]) -> bool:
    """Checks whether an API key string is present, non-empty, and not a dummy placeholder."""
    if not key:
        return False
    stripped = key.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if (
        lowered.startswith(("your_", "your-", "insert_", "replace_"))
        or lowered in {"placeholder", "changeme", "change_me", "[set]", "none", "null", "n/a"}
        or lowered.startswith("<your")
        or lowered.startswith(("${", "<", "example_", "dummy_", "test_"))
    ):
        return False
    return True


def _configured_api_retries() -> int:
    raw = os.getenv("MAX_API_RETRIES", "1")
    try:
        requested = int(raw)
    except ValueError as exc:
        raise ValueError("MAX_API_RETRIES must be an integer") from exc
    return max(0, min(requested, 1))


def resolve_provider(
    model_name: str,
    force_mock: bool = False,
    env_file: Optional[Path] = None,
    strict: bool = False,
    **kwargs,
) -> BaseProvider:
    """Resolve provider adhering to the R4 Auto-Disable Contract.

    1. If `force_mock=True` (or GIPS_TEST_MODE=1): return MockLLMProvider.
    2. Read API keys from os.environ and .env.
    3. Check the required API key for the requested model_name.
    4. If the key IS PRESENT and valid:
       -> Mock provider is AUTOMATICALLY DISABLED.
       -> Returns the registered live provider.
    5. If NO valid key is found:
       -> If strict=True: raise MissingAPIKeyError.
       -> Otherwise: log a warning and fall back to MockLLMProvider.
    """
    in_test_mode = bool(os.getenv("PYTEST_CURRENT_TEST") or os.getenv("GIPS_TEST_MODE") == "1")
    if env_file is not None:
        if not Path(env_file).is_file():
            raise FileNotFoundError(f"Environment file does not exist: {env_file}")
        load_dotenv(dotenv_path=env_file, override=False)
    elif not in_test_mode:
        # Load from default .env or configs/.env if present
        load_dotenv(override=False)
        if Path("configs/.env").exists():
            load_dotenv(dotenv_path=Path("configs/.env"), override=False)

    if force_mock or os.getenv("GIPS_TEST_MODE", "0") == "1":
        return MockLLMProvider(family="mock", model_name=model_name)

    descriptor = MODEL_REGISTRY.get(model_name)
    if not descriptor:
        # Default fallback descriptor for unknown model
        descriptor = ModelDescriptor(
            model_name=model_name,
            provider_type="wandb",
            family="wandb_generic",
            tier="extensible",
            default_rpm=30,
            env_key_var="WANDB_API_KEY",
        )

    env_var = descriptor.env_key_var
    api_key = os.getenv(env_var)
    credential_source = env_var
    if descriptor.provider_type == "gemini":
        api_key = next(iter(gemini_key_pool()), None)
        credential_source = "GEMINI_API_KEY or GEMINI_API_KEYS"

    if _is_valid_api_key(api_key):
        # R4 Auto-Disable: Valid key found, automatically disable mock and route to real provider!
        logger.info(f"Valid credential from {credential_source} detected. Mock provider auto-disabled for model: {model_name}")
        requested_rpm = kwargs.pop("rpm_limit", None)
        rpm = descriptor.default_rpm if requested_rpm is None else requested_rpm
        if not isinstance(rpm, int) or rpm < 1:
            raise ValueError("rpm_limit must be a positive integer")

        if descriptor.provider_type == "wandb":
            provider_kwargs = dict(kwargs)
            provider_kwargs.setdefault("request_overrides", descriptor.request_overrides)
            provider = WandbProvider(
                model_name=model_name,
                family=descriptor.family,
                api_key=api_key,
                rpm_limit=rpm,
                **provider_kwargs,
            )
        elif descriptor.provider_type == "nvidia":
            provider_kwargs = dict(kwargs)
            provider_kwargs.setdefault("request_overrides", descriptor.request_overrides)
            override_model = os.getenv(descriptor.env_api_model_var) if descriptor.env_api_model_var else None
            effective_api_model = (override_model or descriptor.api_model_name or model_name).strip()
            provider = NvidiaProvider(
                model_name=model_name,
                api_model_name=effective_api_model,
                family=descriptor.family,
                api_key=api_key,
                rpm_limit=rpm,
                **provider_kwargs,
            )
            provider.max_retries = max(7, _configured_api_retries())
            provider.base_backoff_sec = 6.0
        elif descriptor.provider_type == "openai":
            provider = OpenAIProvider(
                model_name=model_name,
                api_key=api_key,
                rpm_limit=rpm,
                **kwargs,
            )
        elif descriptor.provider_type == "openrouter":
            provider_kwargs = dict(kwargs)
            provider_kwargs.setdefault("request_overrides", descriptor.request_overrides)
            provider = OpenRouterProvider(
                model_name=model_name,
                api_model_name=descriptor.api_model_name,
                family=descriptor.family,
                api_key=api_key,
                rpm_limit=rpm,
                **provider_kwargs,
            )
        elif descriptor.provider_type == "gemini":
            provider = GeminiProvider(
                model_name=model_name, api_key=api_key, rpm_limit=rpm, **kwargs,
            )
            provider.max_retries = max(5, _configured_api_retries())
            provider.base_backoff_sec = 8.0
        elif descriptor.provider_type == "vllm":
            provider_kwargs = dict(kwargs)
            provider_kwargs.setdefault("request_overrides", descriptor.request_overrides)
            provider = LocalVLLMProvider(
                model_name=model_name,
                api_model_name=descriptor.api_model_name or model_name,
                family=descriptor.family,
                base_url=api_key,
                api_key=os.getenv("VLLM_API_KEY", "vllm-local"),
                rpm_limit=rpm,
                **provider_kwargs,
            )
            provider.max_retries = max(3, _configured_api_retries())
            provider.base_backoff_sec = 2.0
        else:
            raise ValueError(f"Unsupported provider type {descriptor.provider_type!r} for {model_name!r}")
        if descriptor.provider_type not in ("gemini", "nvidia", "vllm"):
            provider.max_retries = _configured_api_retries()
        key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        if descriptor.provider_type in ("wandb", "vllm"):
            provider.rate_limit_key = f"{descriptor.provider_type}:{model_name}:{key_hash}"
        else:
            provider.rate_limit_key = f"{descriptor.provider_type}:{key_hash}"
        return provider

    # No valid API key found
    if strict or os.getenv("GIPS_PRODUCTION", "0") == "1":
        raise MissingAPIKeyError(
            f"Missing required API key '{credential_source}' for model '{model_name}'. "
            f"Please configure '{credential_source}' in .env or run with --mock for dry-run testing."
        )

    logger.warning(
        f"API key '{credential_source}' not configured; falling back to MockLLMProvider for '{model_name}'"
    )
    return MockLLMProvider(family=f"{descriptor.provider_type}_mock", model_name=model_name)


class ModelRouter:
    """Resolves model specifications and instantiates appropriate providers."""

    MODEL_CATALOG = {
        name: {"provider": desc.provider_type, "split_group": desc.tier}
        for name, desc in MODEL_REGISTRY.items()
    }

    def __init__(self, force_mock: bool = False, strict: bool = False, env_file: Optional[Path] = None):
        self.force_mock = force_mock or (os.getenv("GIPS_TEST_MODE", "0") == "1")
        self.strict = strict
        self.env_file = env_file

    def get_provider(self, model_name: str, force_mock: Optional[bool] = None, **kwargs) -> BaseProvider:
        """Instantiates provider for given model name adhering to R4 Auto-Disable Contract."""
        effective_mock = self.force_mock if force_mock is None else force_mock
        return resolve_provider(
            model_name=model_name,
            force_mock=effective_mock,
            env_file=self.env_file,
            strict=self.strict,
            **kwargs,
        )

    @classmethod
    def get_models_for_group(cls, group: str) -> List[str]:
        """Returns list of model names belonging to a specified group ('seen', 'unseen', 'extensible', 'all')."""
        group_lower = group.lower()
        if group_lower in ("seen", "train", "train_seen"):
            return [
                m for m, desc in MODEL_REGISTRY.items()
                if desc.tier == "train_seen"
            ]
        elif group_lower in ("unseen", "test", "test_unseen", "ood"):
            return [
                m for m, desc in MODEL_REGISTRY.items()
                if desc.tier == "test_unseen"
            ]
        elif group_lower in ("extensible", "other"):
            return [
                m for m, desc in MODEL_REGISTRY.items()
                if desc.tier == "extensible"
            ]
        elif group_lower in ("all", "*"):
            return list(MODEL_REGISTRY.keys())
        else:
            if group in MODEL_REGISTRY:
                return [group]
            raise ValueError(f"Unknown model group or name: '{group}'")

    @classmethod
    def list_supported_models(cls) -> List[str]:
        """Lists all registered model technical names."""
        return list(MODEL_REGISTRY.keys())

    @classmethod
    def get_model_descriptor(cls, model_name: str) -> Optional[ModelDescriptor]:
        """Retrieves descriptor for a specific model."""
        return MODEL_REGISTRY.get(model_name)
