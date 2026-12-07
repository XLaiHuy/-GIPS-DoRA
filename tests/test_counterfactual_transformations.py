"""Tests for Stage 2 Counterfactual Transformations (P-light, P-medium, P-heavy, G-independent)."""

import pytest

from src.counterfactual.aligner import clean_llm_markdown, segment_sentences
from src.counterfactual.engine import CounterfactualEngine
from src.counterfactual.prompts import (
    PROMPT_TEMPLATE_VERSION,
    build_generation_prompt,
    build_polish_prompt,
    compute_prompt_hash,
)
from src.counterfactual.router import ModelRouter
from src.counterfactual.skeleton import SemanticSkeletonExtractor


@pytest.fixture
def sample_chunk():
    return {
        "chunk_id": "chunk_test_001",
        "document_id": "doc_test_100",
        "text": (
            "Hệ thống cơ sở dữ liệu phân tán cung cấp khả năng mở rộng cao. "
            "Chúng tôi đã tối ưu hóa các câu truy vấn SQL bằng cách sử dụng chỉ mục B-tree. "
            "Kết quả thực nghiệm trên tập dữ liệu benchmark cho thấy thời gian phản hồi giảm 35.5%."
        ),
        "split": "train",
        "topic_cluster": "software_engineering",
        "thesis_title": "Tối ưu hóa cơ sở dữ liệu phân tán trong điện toán đám mây",
        "section_heading": "Chương 3: Thực nghiệm và Đánh giá",
    }


def test_prompt_hashing():
    sys_p = "System prompt test"
    user_p = "User prompt test"
    h1 = compute_prompt_hash(sys_p, user_p)
    h2 = compute_prompt_hash(sys_p, user_p)

    assert len(h1) == 16, "Prompt hash must be exactly 16 hex characters"
    assert h1 == h2, "Prompt hash must be deterministic"
    assert PROMPT_TEMPLATE_VERSION == "counterfactual-v3.4"


def test_polish_prompt_empty_text_raises_error():
    with pytest.raises(ValueError, match="empty"):
        build_polish_prompt("", level="light")
    with pytest.raises(ValueError, match="empty"):
        build_polish_prompt("   ", level="medium")


def test_generation_prompt_invalid_skeleton_raises_error():
    with pytest.raises(ValueError, match="valid dictionary"):
        build_generation_prompt(None)


def test_p_light_preserves_sentence_count(sample_chunk):
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    human_sentences = segment_sentences(sample_chunk["text"])
    expected_count = len(human_sentences)
    assert expected_count == 3

    rec = engine.generate_polish_record(
        sample_chunk,
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        level="light",
    )

    assert rec["intervention_type"] == "p_light"
    assert rec["label_type"] == "P"
    assert rec["label_id"] == 1
    assert rec["sentence_count"] == expected_count, (
        f"P-light must preserve sentence count 1:1. Expected {expected_count}, got {rec['sentence_count']}"
    )
    assert len(rec["sentences"]) == expected_count


def test_p_medium_and_p_heavy_transformations(sample_chunk):
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    for level in ["medium", "heavy"]:
        rec = engine.generate_polish_record(
            sample_chunk,
            model_name="deepseek-ai/DeepSeek-V3.1",
            level=level,
        )
        assert rec["intervention_type"] == f"p_{level}"
        assert rec["label_type"] == "P"
        assert rec["label_id"] == 1
        assert len(rec["text"]) > 0
        assert len(rec["sentences"]) > 0
        assert rec["prompt_template_version"] == "counterfactual-v3.4"
        assert len(rec["prompt_hash"]) == 16


def test_g_independent_zero_surface_leakage(sample_chunk):
    """Verifies that G-independent generation prompt contains NO verbatim human text."""
    extractor = SemanticSkeletonExtractor()
    skeleton = extractor.extract_skeleton(sample_chunk)
    skeleton["core_claims"] = [
        {
            "claim_id": "fact_001",
            "source_sentence_index": 0,
            "subject": "Hệ thống cơ sở dữ liệu phân tán",
            "relation": "has_property",
            "object": "khả năng mở rộng cao",
            "polarity": "affirmed",
            "qualifiers": [],
            "entities": [],
            "numeric_constraints": [],
        },
        {
            "claim_id": "fact_002",
            "source_sentence_index": 1,
            "subject": "chỉ mục B-tree",
            "relation": "used_for",
            "object": "các câu truy vấn SQL",
            "polarity": "affirmed",
            "qualifiers": [{"kind": "manner", "value": "tối ưu hóa"}],
            "entities": ["SQL", "B-tree"],
            "numeric_constraints": [],
        },
        {
            "claim_id": "fact_003",
            "source_sentence_index": 2,
            "subject": "thời gian phản hồi",
            "relation": "has_property",
            "object": "giảm 35.5%",
            "polarity": "affirmed",
            "qualifiers": [{"kind": "scope", "value": "trên tập dữ liệu benchmark"}],
            "entities": ["benchmark"],
            "numeric_constraints": ["35.5%"],
        },
    ]

    sys_p, user_p, g_hash = build_generation_prompt(skeleton)

    # The exact human text must NOT appear in the user prompt
    assert sample_chunk["text"] not in user_p, "Zero Surface Leakage violation: verbatim human text leaked into prompt!"

    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router, skeleton_extractor=extractor)
    rec = engine.generate_generation_record(
        sample_chunk,
        model_name="google/gemma-4-31B-it",
    )

    assert rec["intervention_type"] == "g_independent"
    assert rec["label_type"] == "G"
    assert rec["label_id"] == 2
    assert "semantic_skeleton" in rec
    assert rec["semantic_skeleton"]["source_passage_id"] == sample_chunk["chunk_id"]


def test_aligner_abbreviations_and_cleaner():
    # Abbreviation preserving test
    text_with_abbrev = (
        "Nghiên cứu do PGS. TS. Nguyễn Văn A thực hiện tại TP.HCM vào năm 2024. "
        "Các công cụ như PyTorch, TensorFlow, v.v. được sử dụng để tối ưu hóa mô hình."
    )
    sentences = segment_sentences(text_with_abbrev)
    assert len(sentences) == 2, f"Expected 2 sentences, got {len(sentences)}: {sentences}"
    assert "TP.HCM" in sentences[0]
    assert "v.v." in sentences[1]

    # Markdown code fence cleaning test
    dirty_markdown = "```markdown\n\"Đây là đoạn văn học thuật đã làm sạch.\"\n```"
    cleaned = clean_llm_markdown(dirty_markdown)
    assert cleaned == "Đây là đoạn văn học thuật đã làm sạch."
