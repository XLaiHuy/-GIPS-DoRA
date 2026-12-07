"""Regression coverage for the Stage 2 and model-contract repairs."""

import numpy as np
import pytest

import src.counterfactual.router as router_module
from src.counterfactual.engine import (
    CounterfactualEngine,
    make_counterfactual_record_id,
)
from src.counterfactual.router import ModelRouter
from src.models.dora import GIPSDoRALinear
from src.models.gips import compute_consensus_subspace


def test_record_ids_are_unique_across_models():
    first = make_counterfactual_record_id("passage-1", "g_independent", "mock", "model-a")
    second = make_counterfactual_record_id("passage-1", "g_independent", "mock", "model-b")
    assert first != second


def test_p_light_uses_canonical_source_sentences():
    chunk = {
        "chunk_id": "passage-1",
        "document_id": "document-1",
        "split": "train",
        "text": "A sentence. A second sentence.",
        "sentences": [{"text": "Canonical source sentence."}],
    }
    record = CounterfactualEngine(router=ModelRouter(force_mock=True)).generate_polish_record(
        chunk,
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        level="light",
    )
    assert record["sentence_count"] == 1
    assert record["sentences"][0]["text"] == "Canonical source sentence."


def test_router_uses_default_rpm_when_override_is_none(monkeypatch):
    captured = {}

    class CapturingProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("GIPS_TEST_MODE", "0")
    monkeypatch.setenv("WANDB_API_KEY", "local-test-credential")
    monkeypatch.setattr(router_module, "WandbProvider", CapturingProvider)
    provider = router_module.resolve_provider(
        "meta-llama/Llama-3.3-70B-Instruct",
        strict=True,
        rpm_limit=None,
    )
    assert captured["rpm_limit"] == router_module.MODEL_REGISTRY["meta-llama/Llama-3.3-70B-Instruct"].default_rpm
    assert provider.max_retries <= 1


def test_gips_basis_and_rank_fail_closed():
    with pytest.raises(ValueError, match="a_gips must be supplied"):
        GIPSDoRALinear(in_features=8, out_features=8, rank=2)
    with pytest.raises(ValueError, match="cannot support rank"):
        compute_consensus_subspace({"small": np.ones((2, 8))}, rank=3)
