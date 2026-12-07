"""Tests for R4 Mock Auto-Disable Contract."""

import json
import os
import subprocess
import sys
import pytest

from src.counterfactual.providers.mock_provider import MockLLMProvider
from src.counterfactual.providers.openai_provider import OpenAIProvider
from src.counterfactual.providers.openrouter_provider import OpenRouterProvider
from src.counterfactual.providers.wandb_provider import WandbProvider
from src.counterfactual.router import MissingAPIKeyError, ModelRouter, resolve_provider


def test_mock_enabled_when_no_keys(monkeypatch):
    """When no API keys are present and not in strict production mode, falls back to Mock."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GIPS_PRODUCTION", raising=False)

    provider = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)
    assert isinstance(provider, MockLLMProvider)


def test_mock_auto_disabled_when_wandb_key_configured(monkeypatch):
    """When WANDB_API_KEY is configured, Mock provider MUST be automatically disabled."""
    monkeypatch.setenv("WANDB_API_KEY", "valid_wandb_test_key_12345")
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    provider = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=False)
    assert not isinstance(provider, MockLLMProvider), "Mock provider must be auto-disabled when API key is set!"
    assert isinstance(provider, WandbProvider)
    assert provider.api_key == "valid_wandb_test_key_12345"


def test_mock_auto_disabled_when_openai_key_configured(monkeypatch):
    """When OPENAI_API_KEY is configured, Mock provider MUST be automatically disabled."""
    monkeypatch.setenv("OPENAI_API_KEY", "valid_openai_test_key_12345")
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    provider = resolve_provider("gpt-6-luna", force_mock=False)
    assert not isinstance(provider, MockLLMProvider), "Mock provider must be auto-disabled when API key is set!"
    assert isinstance(provider, OpenAIProvider)
    assert provider.api_key == "valid_openai_test_key_12345"


def test_mock_auto_disabled_when_openrouter_key_configured(monkeypatch):
    """When OPENROUTER_API_KEY is configured, Mock provider MUST be automatically disabled."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "valid_openrouter_test_key_12345")
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    provider = resolve_provider("anthropic/claude-3.5-haiku", force_mock=False)
    assert not isinstance(provider, MockLLMProvider), "Mock provider must be auto-disabled when API key is set!"
    assert isinstance(provider, OpenRouterProvider)
    assert provider.api_key == "valid_openrouter_test_key_12345"


def test_force_mock_overrides_configured_keys(monkeypatch):
    """Explicit force_mock=True forces MockLLMProvider even if all keys are present."""
    monkeypatch.setenv("WANDB_API_KEY", "valid_wandb_test_key_12345")
    monkeypatch.setenv("OPENAI_API_KEY", "valid_openai_test_key_12345")
    monkeypatch.setenv("OPENROUTER_API_KEY", "valid_openrouter_test_key_12345")

    provider = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=True)
    assert isinstance(provider, MockLLMProvider)

    router = ModelRouter(force_mock=True)
    provider_from_router = router.get_provider("meta-llama/Llama-3.3-70B-Instruct")
    assert isinstance(provider_from_router, MockLLMProvider)


def test_missing_key_in_strict_production_mode_raises_error(monkeypatch):
    """In production mode, missing required API key raises MissingAPIKeyError."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    with pytest.raises(MissingAPIKeyError, match="WANDB_API_KEY"):
        resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=False, strict=True)


# ==============================================================================
# Recommendation 1: Rejection of Placeholder Keys
# ==============================================================================

@pytest.mark.parametrize(
    "placeholder_key",
    [
        "your_wandb_api_key_here",
        "your_openai_api_key_here",
        "placeholder",
        "   ",
        "",
    ],
)
def test_placeholder_and_empty_keys_rejected(monkeypatch, placeholder_key):
    """Placeholder, whitespace, and empty keys are rejected by _is_valid_api_key."""
    monkeypatch.setenv("WANDB_API_KEY", placeholder_key)
    monkeypatch.setenv("OPENAI_API_KEY", placeholder_key)
    monkeypatch.delenv("GIPS_PRODUCTION", raising=False)
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    # In lenient mode, rejected key falls back to MockLLMProvider
    provider_wb = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)
    assert isinstance(provider_wb, MockLLMProvider)
    assert provider_wb.family == "wandb_mock"

    provider_oa = resolve_provider("gpt-6-luna", strict=False)
    assert isinstance(provider_oa, MockLLMProvider)
    assert provider_oa.family == "openai_mock"

    # In strict mode, rejected key raises MissingAPIKeyError
    with pytest.raises(MissingAPIKeyError, match="WANDB_API_KEY"):
        resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=True)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        resolve_provider("gpt-6-luna", strict=True)


# ==============================================================================
# Recommendation 2: Heterogeneous / Mixed Credential Permutations
# ==============================================================================

def test_mixed_credential_permutations(monkeypatch):
    """When only WANDB_API_KEY is valid, W&B models route to real provider while OpenAI models fallback or raise."""
    monkeypatch.setenv("WANDB_API_KEY", "valid_wandb_key_prod_abc123")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GIPS_PRODUCTION", raising=False)
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    # W&B model auto-disables mock and resolves to WandbProvider
    wb_provider = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)
    assert isinstance(wb_provider, WandbProvider)
    assert wb_provider.family == "wandb_llama"
    assert wb_provider.api_key == "valid_wandb_key_prod_abc123"

    # DeepSeek model also uses W&B Inference key
    ds_provider = resolve_provider("deepseek-ai/DeepSeek-V3.1", strict=False)
    assert isinstance(ds_provider, WandbProvider)
    assert ds_provider.family == "wandb_deepseek"

    # OpenAI model in lenient mode falls back to MockLLMProvider with family="openai_mock"
    oa_provider = resolve_provider("gpt-6-luna", strict=False)
    assert isinstance(oa_provider, MockLLMProvider)
    assert oa_provider.family == "openai_mock"

    # OpenAI model in strict mode raises MissingAPIKeyError
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        resolve_provider("gpt-6-luna", strict=True)


# ==============================================================================
# Recommendation 3: GIPS_PRODUCTION=1 Enforcement and GIPS_TEST_MODE=1 Override
# ==============================================================================

def test_gips_production_env_var_enforces_strict_mode(monkeypatch):
    """GIPS_PRODUCTION=1 enforces strict mode, raising MissingAPIKeyError even when strict=False."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("GIPS_PRODUCTION", "1")
    monkeypatch.setenv("GIPS_TEST_MODE", "0")

    with pytest.raises(MissingAPIKeyError, match="WANDB_API_KEY"):
        resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        resolve_provider("gpt-6-luna", strict=False)


def test_gips_test_mode_env_var_forces_mock(monkeypatch):
    """GIPS_TEST_MODE=1 overrides all configured keys, forcing MockLLMProvider."""
    monkeypatch.setenv("WANDB_API_KEY", "valid_wandb_key_12345")
    monkeypatch.setenv("OPENAI_API_KEY", "valid_openai_key_12345")
    monkeypatch.setenv("OPENROUTER_API_KEY", "valid_openrouter_key_12345")
    monkeypatch.setenv("GIPS_TEST_MODE", "1")

    # Regardless of force_mock parameter, GIPS_TEST_MODE=1 forces mock with family="mock"
    provider_wb = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=False)
    assert isinstance(provider_wb, MockLLMProvider)
    assert provider_wb.family == "mock"

    provider_oa = resolve_provider("gpt-6-luna", force_mock=False)
    assert isinstance(provider_oa, MockLLMProvider)
    assert provider_oa.family == "mock"

    provider_or = resolve_provider("anthropic/claude-3.5-haiku", force_mock=False)
    assert isinstance(provider_or, MockLLMProvider)
    assert provider_or.family == "mock"


# ==============================================================================
# Recommendation 4: CLI Invocation Adherence to Auto-Disable Contract
# ==============================================================================

def test_cli_invocation_adheres_to_auto_disable_contract(tmp_path):
    """CLI execution with --mock forces MockLLMProvider even if live keys are present in env."""
    cmd = [
        sys.executable,
        "scripts/run_counterfactual_gen.py",
        "--split",
        "dev",
        "--mock",
        "--max-samples",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    env = os.environ.copy()
    env["WANDB_API_KEY"] = "sk-wandb-fake-key-for-test-0123456789"
    env["GIPS_TEST_MODE"] = "0"
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"CLI stderr: {res.stderr}"

    records_file = tmp_path / "counterfactual_records.jsonl"
    assert records_file.exists()
    records = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) > 0
    for r in records:
        assert r["generator_family"] == "mock"


def test_cli_invocation_strict_production_mode_aborts_without_key(tmp_path):
    """CLI execution under GIPS_PRODUCTION=1 aborts with exit code 1 if required key is missing."""
    cmd = [
        sys.executable,
        "scripts/run_counterfactual_gen.py",
        "--split",
        "dev",
        "--max-samples",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    env = os.environ.copy()
    env.pop("WANDB_API_KEY", None)
    env["WANDB_API_KEY"] = ""
    env["GIPS_PRODUCTION"] = "1"
    env["GIPS_TEST_MODE"] = "0"
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert res.returncode == 1
    assert "MissingAPIKeyError" in res.stderr
    assert "WANDB_API_KEY" in res.stderr
