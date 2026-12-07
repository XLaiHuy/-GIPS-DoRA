"""Adversarial Challenge Test Suite for Milestone 17.

Author: challenger_m17_2 (Empirical Challenger)
Target: Model Router, R4 Mock Auto-Disable Contract, Checkpoint Resilience,
        Network Error Handling, Rate Limiting, and Clean Corpus Preservation.
"""

import hashlib
import json
from pathlib import Path
import stat
import time
from unittest.mock import patch

import pytest

from src.counterfactual import (
    AuthenticationError,
    BaseProvider,
    CounterfactualEngine,
    MissingAPIKeyError,
    MockLLMProvider,
    ModelRouter,
    OpenAIProvider,
    OpenRouterProvider,
    WandbProvider,
    make_checkpoint_key,
    resolve_provider,
    validate_counterfactual_record,
)
from src.counterfactual.router import _is_valid_api_key


# ============================================================================
# Section 1: R4 Mock Auto-Disable Contract Adversarial Probes
# ============================================================================

class TestMockAutoDisableContractAdversarial:
    """Stress tests and adversarial probes for the R4 Mock Auto-Disable Contract."""

    def test_probe1_mock_active_when_no_keys_in_test_mode(self, monkeypatch):
        """Probe 1: In test mode without API keys, mock provider must be active."""
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.setenv("GIPS_PRODUCTION", "0")

        # 1a. Test via resolve_provider
        prov_wandb = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)
        assert isinstance(prov_wandb, MockLLMProvider), f"Expected MockLLMProvider, got {type(prov_wandb)}"

        prov_openai = resolve_provider("gpt-6-luna", strict=False)
        assert isinstance(prov_openai, MockLLMProvider), f"Expected MockLLMProvider, got {type(prov_openai)}"

        prov_openrouter = resolve_provider("anthropic/claude-3.5-haiku", strict=False)
        assert isinstance(prov_openrouter, MockLLMProvider), f"Expected MockLLMProvider, got {type(prov_openrouter)}"

        # 1b. Test via ModelRouter instance
        router = ModelRouter(force_mock=False, strict=False)
        p = router.get_provider("deepseek-ai/DeepSeek-V3.1")
        assert isinstance(p, MockLLMProvider)

    def test_probe2_real_provider_strictly_selected_when_valid_key_present(self, monkeypatch):
        """Probe 2: When a valid key is set, mock provider is strictly auto-disabled."""
        monkeypatch.setenv("WANDB_API_KEY", "wb_live_test_key_xyz890")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-live-test-key-abc123")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-live-test-key-def456")
        monkeypatch.setenv("GIPS_PRODUCTION", "0")
        monkeypatch.delenv("GIPS_TEST_MODE", raising=False)

        # Wandb models should auto-disable mock and return WandbProvider
        p_llama = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=False)
        assert isinstance(p_llama, WandbProvider), f"Mock was NOT auto-disabled! Got: {type(p_llama)}"
        assert not isinstance(p_llama, MockLLMProvider)
        assert p_llama.api_key == "wb_live_test_key_xyz890"

        p_deepseek = resolve_provider("deepseek-ai/DeepSeek-V3.1", force_mock=False)
        assert isinstance(p_deepseek, WandbProvider)
        assert not isinstance(p_deepseek, MockLLMProvider)

        p_gemma = resolve_provider("google/gemma-4-31B-it", force_mock=False)
        assert isinstance(p_gemma, WandbProvider)

        # OpenAI models should auto-disable mock and return OpenAIProvider
        p_openai = resolve_provider("gpt-6-luna", force_mock=False)
        assert isinstance(p_openai, OpenAIProvider), f"Mock was NOT auto-disabled! Got: {type(p_openai)}"
        assert not isinstance(p_openai, MockLLMProvider)
        assert p_openai.api_key == "sk-proj-live-test-key-abc123"

        # OpenRouter models should auto-disable mock and return OpenRouterProvider
        p_openrouter = resolve_provider("anthropic/claude-3.5-haiku", force_mock=False)
        assert isinstance(p_openrouter, OpenRouterProvider), f"Mock was NOT auto-disabled! Got: {type(p_openrouter)}"
        assert not isinstance(p_openrouter, MockLLMProvider)
        assert p_openrouter.api_key == "sk-or-v1-live-test-key-def456"

    def test_probe3_force_mock_strictly_overrides_real_keys(self, monkeypatch):
        """Probe 3: When force_mock=True or --mock flag used, mock provider is forced even with real keys."""
        monkeypatch.setenv("WANDB_API_KEY", "wb_live_test_key_xyz890")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-live-test-key-abc123")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-live-test-key-def456")

        p_forced_llama = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=True)
        assert isinstance(p_forced_llama, MockLLMProvider)

        p_forced_openai = resolve_provider("gpt-6-luna", force_mock=True)
        assert isinstance(p_forced_openai, MockLLMProvider)

        # Via ModelRouter
        router = ModelRouter(force_mock=True)
        p = router.get_provider("anthropic/claude-3.5-haiku")
        assert isinstance(p, MockLLMProvider)

        # Via GIPS_TEST_MODE env var
        monkeypatch.setenv("GIPS_TEST_MODE", "1")
        p_env_mock = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", force_mock=False)
        assert isinstance(p_env_mock, MockLLMProvider)

    def test_probe4_missing_key_in_production_mode_raises_error(self, monkeypatch):
        """Probe 4: In production mode without API keys, MissingAPIKeyError is raised immediately."""
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("GIPS_TEST_MODE", raising=False)

        # 4a. Via strict=True
        with pytest.raises(MissingAPIKeyError) as exc_info:
            resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=True)
        assert "WANDB_API_KEY" in str(exc_info.value)

        with pytest.raises(MissingAPIKeyError) as exc_info:
            resolve_provider("gpt-6-luna", strict=True)
        assert "OPENAI_API_KEY" in str(exc_info.value)

        with pytest.raises(MissingAPIKeyError) as exc_info:
            resolve_provider("anthropic/claude-3.5-haiku", strict=True)
        assert "OPENROUTER_API_KEY" in str(exc_info.value)

        # 4b. Via GIPS_PRODUCTION=1
        monkeypatch.setenv("GIPS_PRODUCTION", "1")
        with pytest.raises(MissingAPIKeyError):
            resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)

    def test_probe5_placeholder_and_empty_keys_rejected(self, monkeypatch):
        """Probe 5 (Adversarial): Placeholder, empty, and whitespace keys must be treated as invalid."""
        assert not _is_valid_api_key(None)
        assert not _is_valid_api_key("")
        assert not _is_valid_api_key("   ")
        assert not _is_valid_api_key("your_api_key_here")
        assert not _is_valid_api_key("your_wandb_api_key")
        assert not _is_valid_api_key("placeholder")

        # Now test through resolve_provider
        monkeypatch.setenv("WANDB_API_KEY", "your_wandb_api_key_placeholder")
        monkeypatch.delenv("GIPS_TEST_MODE", raising=False)

        # In strict mode, must raise MissingAPIKeyError
        with pytest.raises(MissingAPIKeyError):
            resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=True)

        # In non-strict mode, must fall back to Mock provider
        monkeypatch.delenv("GIPS_PRODUCTION", raising=False)
        p = resolve_provider("meta-llama/Llama-3.3-70B-Instruct", strict=False)
        assert isinstance(p, MockLLMProvider)

    def test_probe6_unknown_model_group_raises_value_error(self):
        """Probe 6: ModelRouter.get_models_for_group rejects invalid groups."""
        with pytest.raises(ValueError) as exc:
            ModelRouter.get_models_for_group("invalid_group_xyz")
        assert "Unknown model group" in str(exc.value)

    def test_probe7_all_registry_models_resolvable(self, monkeypatch):
        """Probe 7: Verify all registered models can be resolved and have valid descriptors."""
        monkeypatch.delenv("GIPS_PRODUCTION", raising=False)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        all_models = ModelRouter.list_supported_models()
        assert len(all_models) >= 10, f"Expected at least 10 models, found {len(all_models)}"

        for model in all_models:
            desc = ModelRouter.get_model_descriptor(model)
            assert desc is not None
            assert desc.provider_type in ("wandb", "openai", "openrouter")
            assert desc.tier in ("train_seen", "test_unseen", "extensible")
            assert desc.default_rpm > 0
            assert desc.env_key_var in ("WANDB_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")

            # In test mode, should resolve to MockLLMProvider without error
            p = resolve_provider(model, force_mock=True)
            assert isinstance(p, MockLLMProvider)


# ============================================================================
# Section 2: Crash Resilience, Corrupted Trailing Lines & Duplicate Prevention
# ============================================================================

class TestCrashResilienceAndResumeAdversarial:
    """Stress tests checkpointing resilience under mid-process crashes and file corruption."""

    def _create_sample_chunks(self, count: int = 10):
        chunks = []
        for i in range(1, count + 1):
            chunks.append({
                "chunk_id": f"chunk_adv_{i:04d}",
                "document_id": f"doc_{(i % 3) + 1:03d}",
                "split": "train",
                "topic_cluster": "artificial_intelligence",
                "thesis_title": "Nghiên cứu mô hình ngôn ngữ lớn cho tiếng Việt",
                "text": (
                    f"Đây là câu thứ nhất của đoạn văn mẫu {i}. "
                    f"Mô hình học máy Deep Learning đạt hiệu quả cao với độ chính xác 98.5%. "
                    f"Kết quả thử nghiệm thực tế chứng minh phương pháp đề xuất vượt trội so với baseline."
                ),
            })
        return chunks

    def test_corrupted_trailing_lines_recovery(self, tmp_path):
        """Verify that _load_completed_keys safely ignores corrupted trailing lines."""
        engine = CounterfactualEngine(
            router=ModelRouter(force_mock=True),
            checkpoint_dir=tmp_path / "checkpoints",
        )
        test_file = tmp_path / "corrupted_test.jsonl"

        # 1. Write 3 valid records
        valid_records = [
            {
                "record_id": f"cf_p_chunk_{i}_light",
                "source_passage_id": f"chunk_{i}",
                "intervention_type": "p_light",
                "generator_family": "mock",
                "model_name": "meta-llama/Llama-3.3-70B-Instruct",
            }
            for i in range(1, 4)
        ]
        with open(test_file, "w", encoding="utf-8") as f:
            for r in valid_records:
                f.write(json.dumps(r) + "\n")

        # 2. Append truncated JSON (simulating sudden kill mid-write)
        with open(test_file, "a", encoding="utf-8") as f:
            f.write(
                '{"record_id": "cf_p_chunk_4_light", "source_passage_id": "chunk_4", '
                '"intervention_type": "p_light", "partial_json": true\n'
            )

        # 3. Append random binary/garbage text
        with open(test_file, "a", encoding="utf-8") as f:
            f.write("GARBAGE_LINE_NOT_A_JSON_OBJECT_###!!!@@@\n")

        # 4. Append empty lines and whitespace lines
        with open(test_file, "a", encoding="utf-8") as f:
            f.write("\n   \n\t\n")

        # 5. Append another valid record
        valid_records.append({
            "record_id": "cf_p_chunk_5_light",
            "source_passage_id": "chunk_5",
            "intervention_type": "p_light",
            "generator_family": "mock",
            "model_name": "meta-llama/Llama-3.3-70B-Instruct",
        })
        with open(test_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(valid_records[-1]) + "\n")

        # Test loading
        completed = engine._load_completed_keys(test_file)

        # Chunks 1, 2, 3, and 5 must be recognized as completed
        for i in [1, 2, 3, 5]:
            expected_key = make_checkpoint_key(
                f"chunk_{i}", "p_light", "mock", "meta-llama/Llama-3.3-70B-Instruct"
            )
            assert expected_key in completed, f"Missing completed key for chunk_{i}"
            assert f"chunk_{i}:p_light" not in completed

        # Corrupted chunk 4 must NOT be recognized as completed
        corrupted_key = make_checkpoint_key(
            "chunk_4", "p_light", "mock", "meta-llama/Llama-3.3-70B-Instruct"
        )
        assert corrupted_key not in completed, "Corrupted record was improperly treated as completed!"

    def test_partial_batch_interruption_and_duplicate_prevention(self, tmp_path):
        """Simulate mid-process interruption, resume, and verify zero duplicates."""
        chunks = self._create_sample_chunks(10)
        output_file = tmp_path / "counterfactual_resilience.jsonl"
        ckpt_dir = tmp_path / "checkpoints"

        engine = CounterfactualEngine(
            router=ModelRouter(force_mock=True),
            checkpoint_dir=ckpt_dir,
        )
        model = "meta-llama/Llama-3.3-70B-Instruct"

        # --- Phase 1: Process first 4 chunks only (simulating partial run before interruption) ---
        res1 = engine.run_batch_generation(
            chunks=chunks,
            model_name=model,
            tasks=["p_light", "g_independent"],
            output_path=output_file,
            max_samples=4,
        )
        assert len(res1) == 8, f"Expected 4 chunks * 2 tasks = 8 records, got {len(res1)}"
        assert output_file.exists()

        # Check line count in output file
        with open(output_file, "r", encoding="utf-8") as f:
            lines_p1 = [line.strip() for line in f if line.strip()]
        assert len(lines_p1) == 8

        # --- Phase 2: Resume process with all 10 chunks ---
        res2 = engine.run_batch_generation(
            chunks=chunks,
            model_name=model,
            tasks=["p_light", "g_independent"],
            output_path=output_file,
            max_samples=10,
        )
        # Should only generate the remaining 6 chunks * 2 tasks = 12 records
        assert len(res2) == 12, f"Expected 12 new records on resume, got {len(res2)}"

        # Total lines in output file must be exactly 8 + 12 = 20
        with open(output_file, "r", encoding="utf-8") as f:
            lines_p2 = [line.strip() for line in f if line.strip()]
        assert len(lines_p2) == 20

        # --- Phase 3: Verify Zero Duplicates ---
        records = [json.loads(line) for line in lines_p2]
        record_ids = [r["record_id"] for r in records]
        assert len(record_ids) == len(set(record_ids)), (
            f"Duplicate records found! Total: {len(record_ids)}, Unique: {len(set(record_ids))}"
        )

        # Checkpoint keys uniqueness
        checkpoint_keys = [
            f"{r['source_passage_id']}_{r['intervention_type']}"
            for r in records
        ]
        assert len(checkpoint_keys) == len(set(checkpoint_keys)), "Duplicate passage_intervention keys found!"

        # --- Phase 4: Run third time (full resume on completed dataset) ---
        res3 = engine.run_batch_generation(
            chunks=chunks,
            model_name=model,
            tasks=["p_light", "g_independent"],
            output_path=output_file,
            max_samples=10,
        )
        assert len(res3) == 0, f"Expected 0 new records on fully completed batch, got {len(res3)}"

        # Output file must remain unchanged
        with open(output_file, "r", encoding="utf-8") as f:
            lines_p3 = [line.strip() for line in f if line.strip()]
        assert len(lines_p3) == 20

    def test_all_generated_records_conform_to_schema(self, tmp_path):
        """Verify that every record generated through batch engine strictly conforms to schema."""
        chunks = self._create_sample_chunks(3)
        output_file = tmp_path / "schema_check.jsonl"
        engine = CounterfactualEngine(
            router=ModelRouter(force_mock=True),
            checkpoint_dir=tmp_path / "checkpoints",
        )
        records = engine.run_batch_generation(
            chunks=chunks,
            model_name="deepseek-ai/DeepSeek-V3.1",
            tasks=["p_light", "p_medium", "p_heavy", "g_independent"],
            output_path=output_file,
        )
        assert len(records) == 12  # 3 chunks * 4 tasks

        for rec in records:
            assert validate_counterfactual_record(rec) is True
            assert rec["label_type"] in ("P", "G")
            assert rec["label_id"] in (1, 2)
            assert len(rec["sentences"]) > 0
            for s in rec["sentences"]:
                assert s["label_id"] == rec["label_id"]


# ============================================================================
# Section 3: Network Errors, Exponential Backoff, Jitter & Rate Limiting
# ============================================================================

class TestNetworkErrorsAndRateLimitingAdversarial:
    """Stress tests BaseProvider retry loop under simulated HTTP errors."""

    def test_http_429_retry_with_exponential_backoff(self):
        """Mock HTTP 429: verify exponential backoff with jitter and max retries."""
        sleep_durations = []
        current_time = 100000.0

        def simulated_time():
            return current_time

        def simulated_sleep(s):
            nonlocal current_time
            sleep_durations.append(s)
            current_time += s

        class HTTP429MockProvider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                raise RuntimeError("HTTP 429: Rate limit exceeded. Please retry later.")

        provider = HTTP429MockProvider(
            family="test_429",
            model_name="mock-429",
            rpm_limit=1000,
            max_retries=3,
            base_backoff_sec=1.0,
            max_backoff_sec=10.0,
        )

        with patch("time.time", side_effect=simulated_time):
            with patch("time.sleep", side_effect=simulated_sleep):
                with pytest.raises(RuntimeError) as exc_info:
                    provider.generate(system_prompt="sys", user_prompt="usr")

        assert "Exceeded max retries (3)" in str(exc_info.value)
        # Total attempts: 1 initial call + 3 retries = 4 total calls
        assert provider.total_calls == 4
        assert provider.total_errors == 4

        # Verify backoff sleeps occurred exactly 3 times
        assert len(sleep_durations) == 3
        # Expected backoffs:
        # Retry 1: base * 2^0 + [0, 1] = 1.0 + jitter -> [1.0, 2.0]
        # Retry 2: base * 2^1 + [0, 1] = 2.0 + jitter -> [2.0, 3.0]
        # Retry 3: base * 2^2 + [0, 1] = 4.0 + jitter -> [4.0, 5.0]
        assert 1.0 <= sleep_durations[0] <= 2.0, f"Retry 1 sleep {sleep_durations[0]} not in [1.0, 2.0]"
        assert 2.0 <= sleep_durations[1] <= 3.0, f"Retry 2 sleep {sleep_durations[1]} not in [2.0, 3.0]"
        assert 4.0 <= sleep_durations[2] <= 5.0, f"Retry 3 sleep {sleep_durations[2]} not in [4.0, 5.0]"

    def test_http_503_transient_failure_and_recovery(self):
        """Mock HTTP 503: verify recovery after transient failure."""
        attempts = 0
        sleep_durations = []
        current_time = 100000.0

        def simulated_time():
            return current_time

        def simulated_sleep(s):
            nonlocal current_time
            sleep_durations.append(s)
            current_time += s

        class HTTP503TransientProvider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                nonlocal attempts
                attempts += 1
                if attempts < 3:
                    raise RuntimeError("HTTP 503 Service Unavailable: upstream overloaded.")
                return "Phản thực nghiệm thành công sau retry!"

        provider = HTTP503TransientProvider(
            family="test_503",
            model_name="mock-503",
            rpm_limit=1000,
            max_retries=5,
            base_backoff_sec=0.5,
        )

        with patch("time.time", side_effect=simulated_time):
            with patch("time.sleep", side_effect=simulated_sleep):
                result = provider.generate(system_prompt="sys", user_prompt="usr")

        assert result == "Phản thực nghiệm thành công sau retry!"
        assert attempts == 3
        assert provider.total_calls == 3
        assert provider.total_errors == 2
        assert len(sleep_durations) == 2
        # Backoff 1: 0.5 * 2^0 + [0, 1] = [0.5, 1.5]
        # Backoff 2: 0.5 * 2^1 + [0, 1] = [1.0, 2.0]
        assert 0.5 <= sleep_durations[0] <= 1.5
        assert 1.0 <= sleep_durations[1] <= 2.0

    def test_http_401_immediate_abort_no_retry(self):
        """Mock HTTP 401: verify immediate abort with AuthenticationError and 0 retries."""
        attempts = 0

        class HTTP401Provider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                nonlocal attempts
                attempts += 1
                raise RuntimeError("HTTP 401 Unauthorized: Invalid API Key provided.")

        provider = HTTP401Provider(
            family="test_401",
            model_name="mock-401",
            rpm_limit=1000,
            max_retries=5,
        )

        with patch("time.sleep") as mock_sleep:
            with pytest.raises(AuthenticationError) as exc_info:
                provider.generate(system_prompt="sys", user_prompt="usr")

            # Must abort immediately on attempt 1 without sleeping or retrying
            assert attempts == 1
            assert provider.total_calls == 1
            mock_sleep.assert_not_called()
            assert "Authentication failed" in str(exc_info.value)

    def test_http_403_immediate_abort_no_retry(self):
        """Mock HTTP 403: verify immediate abort on Forbidden access."""
        attempts = 0

        class HTTP403Provider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                nonlocal attempts
                attempts += 1
                raise RuntimeError("HTTP 403 Forbidden: Insufficient permissions for model.")

        provider = HTTP403Provider(
            family="test_403",
            model_name="mock-403",
            rpm_limit=1000,
            max_retries=5,
        )

        with patch("time.sleep") as mock_sleep:
            with pytest.raises(AuthenticationError):
                provider.generate(system_prompt="sys", user_prompt="usr")

            assert attempts == 1
            assert provider.total_calls == 1
            mock_sleep.assert_not_called()

    def test_empty_string_response_triggers_retry(self):
        """Verify empty string or whitespace response is rejected and retried."""
        attempts = 0

        class EmptyResponseProvider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    return ""
                elif attempts == 2:
                    return "   \n\t  "
                return "Hợp lệ rồi!"

        provider = EmptyResponseProvider(
            family="test_empty",
            model_name="mock-empty",
            rpm_limit=1000,
            max_retries=3,
            base_backoff_sec=0.01,
        )

        with patch("time.sleep"):
            result = provider.generate(system_prompt="sys", user_prompt="usr")

        assert result == "Hợp lệ rồi!"
        assert attempts == 3
        assert provider.total_calls == 3
        assert provider.total_errors == 2

    def test_rpm_interval_throttling_enforcement(self):
        """Verify elapsed time between consecutive calls adheres to RPM limit."""
        class FastProvider(BaseProvider):
            def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
                return "Response"

        # 60 RPM -> 1.0 second min interval
        provider = FastProvider(
            family="test_throttle",
            model_name="mock-throttle",
            rpm_limit=60,
        )

        sleep_calls = []
        with patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)):
            # First call: last_call_time = 0, no throttle sleep
            provider.generate("sys", "usr")

            # Simulate fast successive call right after 0.2s
            provider.last_call_time = time.time()
            # Immediately call again
            provider._rate_limit_throttle()

            # Should sleep ~ (1.0 - elapsed)
            assert len(sleep_calls) >= 1
            assert 0.8 <= sleep_calls[-1] <= 1.05


# ============================================================================
# Section 4: Clean Corpus Preservation Invariant
# ============================================================================

class TestCleanCorpusPreservationAdversarial:
    """Verifies that human_corpus_v2/chunks_all.jsonl.gz is strictly read-only and unaltered."""

    CORPUS_PATH = Path("human_corpus_v2/chunks_all.jsonl.gz")
    EXPECTED_SIZE = 41473442
    EXPECTED_SHA256 = "64e0cf1381dcc45f31435b7d874a9331e608012c859352a1ec11100b05af7965"

    def test_corpus_exists_and_size_exact(self):
        assert self.CORPUS_PATH.exists(), f"Missing clean corpus at {self.CORPUS_PATH}"
        assert self.CORPUS_PATH.is_file(), f"{self.CORPUS_PATH} is not a file"
        assert self.CORPUS_PATH.stat().st_size == self.EXPECTED_SIZE, (
            f"Corpus size changed! Expected {self.EXPECTED_SIZE}, got {self.CORPUS_PATH.stat().st_size}"
        )

    def test_corpus_permissions_read_only_0o444(self):
        mode = stat.S_IMODE(self.CORPUS_PATH.stat().st_mode)
        assert mode == 0o444, f"Corpus permissions violation! Expected 0o444, got {oct(mode)}"

        # Verify no write bit set for user, group, or other
        assert not (mode & stat.S_IWUSR), "Write bit set for owner/user!"
        assert not (mode & stat.S_IWGRP), "Write bit set for group!"
        assert not (mode & stat.S_IWOTH), "Write bit set for other!"

    def test_corpus_sha256_unaltered(self):
        hasher = hashlib.sha256()
        with open(self.CORPUS_PATH, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        assert actual_hash == self.EXPECTED_SHA256, (
            f"Corpus SHA-256 integrity compromised! Expected {self.EXPECTED_SHA256}, got {actual_hash}"
        )

    def test_corpus_write_attempt_raises_permission_error(self):
        """Attempting to open clean corpus in write/append mode must be blocked by OS."""
        with pytest.raises(PermissionError):
            with open(self.CORPUS_PATH, "ab") as f:
                f.write(b"ATTEMPTED_TAMPERING")
