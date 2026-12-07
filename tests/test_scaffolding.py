"""Scaffolding and Interface Verification Test Suite.

Tests that all 5 packages in src/ can be imported cleanly, classes instantiate,
and basic methods return expected types and maintain contract invariants.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.dataset import (
    CorpusStatsCollector,
    DatasetSplitter,
    DocumentLevelSplitter,
    SplitAssignment,
    SplitConfig,
    SplitExporter,
    SplitStats,
    VerificationResult,
    ZeroLeakageVerifier,
)
from src.counterfactual import (
    AcademicCleaner,
    BaseLLMProvider,
    BaseProvider,
    BatchOrchestrator,
    CounterfactualEngine,
    MockLLMProvider,
    ModelRouter,
    SemanticSkeletonExtractor,
    build_generation_prompt,
    build_polish_prompt,
)
from src.alignment import (
    CompositeFilterPipeline,
    FormatIntegrityGate,
    GateStatus,
    LengthRatioFilter,
    LengthRatioGate,
    QualityGateProtocol,
    QualityGateResult,
    SemanticFidelityGate,
    SemanticSimilarityFilter,
    SentenceAligner,
    SplitIsolationGate,
)
from src.models import (
    BaseAdapter,
    BaseDetectorModel,
    BiSentenceTransformer,
    DetectorOutput,
    GIPSDoRADetector,
    GIPSDoRALinear,
    GIPSSubspaceComputer,
    LinearChainCRF,
    PairDiffExtractor,
    SentenceAttentionPooling,
    compute_consensus_subspace,
)
from src.evaluation import (
    BinaryAUROCMetric,
    BoundarySegmentationMetric,
    EvaluationReporter,
    EvaluationSample,
    MetricProtocol,
    MulticlassClassificationMetrics,
    evaluate_boundary_segmentation,
    evaluate_detection_metrics,
    evaluate_slice_performance,
)


# ------------------------------------------------------------------------------
# 1. Dataset Package (Stage 1)
# ------------------------------------------------------------------------------

def test_dataset_package_instantiation():
    config = SplitConfig(seed=42)
    splitter = DatasetSplitter(config=config)
    assert isinstance(splitter, DocumentLevelSplitter)

    # Deterministic partitioning test with sample document IDs
    sample_docs = [f"doc_{i:03d}" for i in range(10)]
    assignment = splitter.partition_documents(sample_docs)

    assert isinstance(assignment, SplitAssignment)
    assert len(assignment.train_doc_ids) == 8
    assert len(assignment.dev_doc_ids) == 1
    assert len(assignment.test_doc_ids) == 1

    # Zero leakage assertion
    assert ZeroLeakageVerifier.verify_split_assignment(assignment)


def test_split_stats_distribution():
    sample_values = [50.0, 100.0, 150.0, 200.0, 250.0]
    dist = CorpusStatsCollector.compute_distribution(sample_values)
    assert dist["min"] == 50.0
    assert dist["max"] == 250.0
    assert dist["mean"] == 150.0
    assert dist["median"] == 150.0


# ------------------------------------------------------------------------------
# 2. Counterfactual Package (Stage 2)
# ------------------------------------------------------------------------------

def test_counterfactual_package_instantiation():
    router = ModelRouter(force_mock=True)
    provider = router.get_provider("meta-llama/Llama-3.3-70B-Instruct")
    assert isinstance(provider, BaseProvider)
    assert isinstance(provider, MockLLMProvider)

    engine = CounterfactualEngine(router=router)
    dummy_chunk = {
        "chunk_id": "chunk_001",
        "document_id": "doc_001",
        "text": "Kiến trúc hệ thống phần mềm dựa trên nền tảng microservices mang lại nhiều ưu điểm vượt trội.",
        "split": "train",
        "topic_cluster": "software_engineering",
    }

    # Polish generation test
    polish_rec = engine.generate_polish_record(
        dummy_chunk,
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        level="light",
    )
    assert polish_rec["record_id"].startswith("chunk_001_p_light_mock_meta-llama-Llama-3.3-70B-Instruct_")
    assert polish_rec["label_id"] == 1
    assert "sentences" in polish_rec
    assert len(polish_rec["sentences"]) > 0

    # Generation generation test
    gen_rec = engine.generate_generation_record(dummy_chunk, model_name="meta-llama/Llama-3.3-70B-Instruct")
    assert gen_rec["record_id"].startswith("chunk_001_g_independent_mock_meta-llama-Llama-3.3-70B-Instruct_")
    assert gen_rec["label_id"] == 2
    assert "semantic_skeleton" in gen_rec
    other_model_rec = engine.generate_generation_record(
        dummy_chunk, model_name="deepseek-ai/DeepSeek-V3.1"
    )
    assert other_model_rec["record_id"] != gen_rec["record_id"]


# ------------------------------------------------------------------------------
# 3. Alignment Package (Stage 3)
# ------------------------------------------------------------------------------

def test_alignment_package_instantiation():
    length_filter = LengthRatioFilter(min_ratio=0.5, max_ratio=2.0)
    assert isinstance(length_filter, LengthRatioGate)

    # Test length ratio evaluation
    src_text = "Đây là câu nguồn của tài liệu luận văn học thuật tiếng Việt."
    cf_good = "Đây là câu sau khi hiệu đính của tài liệu luận văn tiếng Việt."
    res_pass = length_filter.evaluate(src_text, cf_good)
    assert res_pass.passed

    # Test extreme deviation
    cf_short = "Quá ngắn."
    res_fail = length_filter.evaluate(src_text, cf_short)
    assert not res_fail.passed

    # Test semantic similarity filter
    sim_filter = SemanticSimilarityFilter(min_similarity=0.80)
    assert isinstance(sim_filter, SemanticFidelityGate)
    sim_res = sim_filter.evaluate(src_text, cf_good, intervention_type="p_medium")
    assert isinstance(sim_res, QualityGateResult)

    # Test sentence aligner
    aligner = SentenceAligner()
    sents = aligner.split_sentences("Câu thứ nhất được viết hoàn chỉnh. Câu thứ hai tiếp nối luận điểm kỹ thuật!")
    assert len(sents) == 2


# ------------------------------------------------------------------------------
# 4. Models Package (Stage 4)
# ------------------------------------------------------------------------------

def test_models_package_instantiation():
    hidden_dim = 64
    rank = 8
    basis = torch.linalg.qr(torch.randn(hidden_dim, rank), mode="reduced").Q
    dora = GIPSDoRALinear(
        in_features=hidden_dim,
        out_features=hidden_dim,
        rank=rank,
        a_gips=basis,
    )
    assert isinstance(dora, BaseAdapter)
    assert torch.count_nonzero(dora.B).item() == 0

    # PyTorch forward computation
    x = torch.randn(2, 10, hidden_dim)
    out = dora(x)
    assert out.shape == (2, 10, hidden_dim)

    # PairDiff and consensus subspace
    extractor = PairDiffExtractor()
    h = np.random.randn(5, hidden_dim)
    g = np.random.randn(5, hidden_dim)
    diff = extractor.extract_diff_matrix(h, g)
    assert diff.shape == (5, hidden_dim)

    diff_matrices = {
        "model_a": np.random.randn(20, hidden_dim),
        "model_b": np.random.randn(20, hidden_dim),
    }
    q_gips = compute_consensus_subspace(diff_matrices, rank=rank)
    assert q_gips.shape == (hidden_dim, rank)

    # End-to-end detector module
    detector = GIPSDoRADetector(hidden_dim=hidden_dim, rank=rank, num_tags=3, a_gips=basis)
    assert isinstance(detector, BaseDetectorModel)
    with pytest.raises(NotImplementedError, match="token embeddings"):
        detector.predict_passage(["Câu thứ nhất.", "Câu thứ hai."])
    pred_res = detector.predict_embeddings(
        torch.randn(1, 4, hidden_dim), [[(0, 2), (2, 4)]]
    )
    assert "predictions" in pred_res
    assert "ai_ratio_g" in pred_res


# ------------------------------------------------------------------------------
# 5. Evaluation Package (Stage 5)
# ------------------------------------------------------------------------------

def test_evaluation_package_instantiation():
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 1, 2]
    scores = [0.1, 0.9, 0.8, 0.2, 0.85, 0.95]

    det_metrics = evaluate_detection_metrics(y_true, y_pred, y_scores=scores)
    assert "macro_f1" in det_metrics
    assert "accuracy" in det_metrics
    assert "auroc" in det_metrics
    assert 0.0 <= det_metrics["macro_f1"] <= 1.0

    # Boundary segmentation evaluation
    y_true_seqs = [[0, 0, 1, 1, 2]]
    y_pred_seqs = [[0, 0, 1, 2, 2]]
    bound_metrics = evaluate_boundary_segmentation(y_true_seqs, y_pred_seqs)
    assert "exact_boundary_f1" in bound_metrics
    assert "slack_boundary_f1" in bound_metrics

    # Sliced analysis evaluation
    sample = EvaluationSample(
        sample_id="s1",
        document_id="d1",
        split="test",
        topic="ai",
        generator_family="llama",
        intervention_type="p_medium",
        sentence_texts=["Câu 1", "Câu 2"],
        sentence_lengths=[10, 12],
        true_labels=[0, 1],
        predicted_labels=[0, 1],
        probabilities=[[0.9, 0.1, 0.0], [0.1, 0.8, 0.1]],
    )
    slice_res = evaluate_slice_performance([sample], slice_key="generator_family")
    assert "llama" in slice_res
    assert "macro_f1" in slice_res["llama"]


# ------------------------------------------------------------------------------
# 6. Configurations (.env.example)
# ------------------------------------------------------------------------------

def test_env_example_configuration():
    env_file = Path("configs/.env.example")
    assert env_file.exists(), "configs/.env.example must exist"
    content = env_file.read_text(encoding="utf-8")
    assert "WANDB_API_KEY" in content
    assert "OPENAI_API_KEY" in content
    assert "OPENROUTER_API_KEY" in content
    assert "DEFAULT_TRAIN_MODEL" in content
    assert "DEFAULT_TEST_MODEL" in content


def test_all_public_symbols_exported_and_defined():
    # Stage 1 symbols
    assert issubclass(SplitStats, CorpusStatsCollector)
    assert hasattr(SplitExporter, "export_splits")
    assert hasattr(VerificationResult, "__annotations__")
    with pytest.raises(ValueError, match="empty"):
        DatasetSplitter().partition_documents([])

    # Stage 2 symbols
    assert hasattr(AcademicCleaner, "clean_markdown")
    assert issubclass(BaseLLMProvider, BaseProvider)
    assert issubclass(BatchOrchestrator, CounterfactualEngine)
    assert hasattr(SemanticSkeletonExtractor, "extract_skeleton")
    sys_p, user_p, p_hash = build_polish_prompt("Test", level="medium")
    assert len(p_hash) == 16
    sys_g, user_g, g_hash = build_generation_prompt({})
    assert len(g_hash) == 16

    # Stage 3 symbols
    assert isinstance(LengthRatioGate(), QualityGateProtocol)
    assert isinstance(GateStatus.PASSED, str)
    assert hasattr(CompositeFilterPipeline, "evaluate_all")
    assert hasattr(FormatIntegrityGate, "evaluate")
    assert hasattr(SplitIsolationGate, "evaluate")

    # Stage 4 symbols
    assert hasattr(BiSentenceTransformer, "forward")
    assert hasattr(DetectorOutput, "__annotations__")
    assert hasattr(GIPSSubspaceComputer, "compute_consensus")
    assert hasattr(LinearChainCRF, "decode")
    assert hasattr(SentenceAttentionPooling, "forward")

    # Stage 5 symbols
    assert isinstance(MulticlassClassificationMetrics(), MetricProtocol)
    assert isinstance(BinaryAUROCMetric(), MetricProtocol)
    assert isinstance(BoundarySegmentationMetric(), MetricProtocol)
    assert hasattr(EvaluationReporter, "format_markdown_table")
