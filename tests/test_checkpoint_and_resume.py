"""Tests for Continuous Checkpointing and Resume Idempotence."""

import json
from pathlib import Path

from src.counterfactual.engine import CounterfactualEngine, make_checkpoint_key
from src.counterfactual.providers.mock_provider import MockLLMProvider
from src.counterfactual.router import ModelRouter


class CountingMockProvider(MockLLMProvider):
    def __init__(self, family="mock", model_name="mock-counting"):
        super().__init__(family=family, model_name=model_name)
        self.call_count = 0

    def _call_api(self, system_prompt, user_prompt, temperature, max_tokens):
        self.call_count += 1
        return super()._call_api(system_prompt, user_prompt, temperature, max_tokens)


def test_continuous_flush_and_resume_skip(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoints"
    out_file = tmp_path / "counterfactual_records.jsonl"

    counting_provider = CountingMockProvider(family="counting_mock", model_name="test-model")
    router = ModelRouter(force_mock=True)
    # Monkey patch get_provider to return our counting provider
    router.get_provider = lambda name, **kwargs: counting_provider

    engine = CounterfactualEngine(router=router, checkpoint_dir=ckpt_dir)

    dummy_chunks = [
        {
            "chunk_id": f"chunk_chk_{i:03d}",
            "document_id": f"doc_chk_{i // 2:03d}",
            "text": f"Đoạn văn thử nghiệm số {i} với các thông số kỹ thuật CNTT.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }
        for i in range(5)
    ]

    # Run 1: process 5 chunks for p_light
    res1 = engine.run_batch_generation(
        chunks=dummy_chunks,
        model_name="test-model",
        tasks=["p_light"],
        split_name="train",
        output_path=out_file,
    )
    assert len(res1) == 5
    assert counting_provider.call_count == 5

    # Verify primary output file was flushed and contains 5 lines
    assert out_file.exists()
    with open(out_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    assert len(lines) == 5

    # Run 2: resume same batch with same chunks and tasks
    # Because all 5 chunks are already completed, call_count should NOT increase!
    res2 = engine.run_batch_generation(
        chunks=dummy_chunks,
        model_name="test-model",
        tasks=["p_light"],
        split_name="train",
        output_path=out_file,
    )
    assert len(res2) == 0, "All completed records must be skipped upon resume"
    assert counting_provider.call_count == 5, "No new API calls should be made for completed records"

    # Verify output file still has exactly 5 lines (no duplicate writes)
    with open(out_file, "r", encoding="utf-8") as f:
        lines_after = [line.strip() for line in f if line.strip()]
    assert len(lines_after) == 5


def test_checkpoint_key_uniqueness():
    key1 = make_checkpoint_key("chunk_01", "p_light", "wandb_llama", "meta-llama/Llama-3.3-70B-Instruct")
    key2 = make_checkpoint_key("chunk_01", "p_medium", "wandb_llama", "meta-llama/Llama-3.3-70B-Instruct")
    key3 = make_checkpoint_key("chunk_01", "p_light", "openai", "gpt-6-luna")

    assert key1 != key2, "Different interventions must have different keys"
    assert key1 != key3, "Different models must have different keys"


def test_multi_model_checkpoint_isolation(tmp_path: Path):
    """Verifies that running Model A followed by Model B on the same passage generates
    records for BOTH models without collision, and rerunning either model skips only that model.
    """
    out_file = tmp_path / "records.jsonl"
    engine = CounterfactualEngine(router=ModelRouter(force_mock=True), checkpoint_dir=tmp_path / "ckpts")
    chunks = [
        {
            "chunk_id": "chunk_m_001",
            "document_id": "doc_m_001",
            "text": "Đoạn văn thử nghiệm đa mô hình xử lý phân tán.",
            "split": "dev",
            "topic_cluster": "distributed_systems",
        }
    ]

    # Model 1
    res1 = engine.run_batch_generation(
        chunks=chunks,
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        tasks=["p_light"],
        split_name="dev",
        output_path=out_file,
    )
    assert len(res1) == 1, "Model 1 should generate 1 record"

    # Model 2 on same output file
    res2 = engine.run_batch_generation(
        chunks=chunks,
        model_name="deepseek-ai/DeepSeek-V3.1",
        tasks=["p_light"],
        split_name="dev",
        output_path=out_file,
    )
    assert len(res2) == 1, "Model 2 must not be skipped by Model 1's records!"

    # Rerun Model 1: must be skipped (0 new records)
    res1_rerun = engine.run_batch_generation(
        chunks=chunks,
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        tasks=["p_light"],
        split_name="dev",
        output_path=out_file,
    )
    assert len(res1_rerun) == 0, "Model 1 should be skipped on rerun"

    # Rerun Model 2: must be skipped (0 new records)
    res2_rerun = engine.run_batch_generation(
        chunks=chunks,
        model_name="deepseek-ai/DeepSeek-V3.1",
        tasks=["p_light"],
        split_name="dev",
        output_path=out_file,
    )
    assert len(res2_rerun) == 0, "Model 2 should be skipped on rerun"

    # Verify total records in file is 2
    with open(out_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert len(records) == 2
    models_in_file = {r["model_name"] for r in records}
    assert models_in_file == {"meta-llama/Llama-3.3-70B-Instruct", "deepseek-ai/DeepSeek-V3.1"}


def test_claim_skeleton_cache_uses_full_provenance_key(tmp_path: Path):
    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    cache = ClaimSkeletonCache(tmp_path / "claims.sqlite3")
    key = {
        "chunk_id": "chunk-1",
        "source_sha256": "source-a",
        "extractor_model": "model-a",
        "semantic_version": "semantic-v1",
        "prompt_version": "prompt-v1",
    }
    skeleton = {"core_claims": [{"subject": "WSN", "object": "dữ liệu"}]}
    cache.put(**key, skeleton=skeleton)

    assert cache.get(**key) == skeleton
    for changed in (
        {**key, "chunk_id": "chunk-2"},
        {**key, "source_sha256": "source-b"},
        {**key, "extractor_model": "model-b"},
        {**key, "semantic_version": "semantic-v2"},
        {**key, "prompt_version": "prompt-v2"},
    ):
        assert cache.get(**changed) is None


def test_claim_skeleton_cache_single_flight_for_concurrent_miss(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    cache = ClaimSkeletonCache(tmp_path / "claims.sqlite3")
    key = {
        "chunk_id": "shared-chunk",
        "source_sha256": "source-hash",
        "extractor_model": "gpt-6-luna",
        "semantic_version": "semantic-v1",
        "prompt_version": "prompt-v1",
    }
    calls = 0
    calls_lock = threading.Lock()
    skeleton = {"core_claims": [{"claim_id": "fact-1"}]}

    def build_skeleton():
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.02)
        return skeleton

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _index: cache.get_or_create(**key, factory=build_skeleton),
                range(2),
            )
        )

    assert results == [skeleton, skeleton]
    assert calls == 1
