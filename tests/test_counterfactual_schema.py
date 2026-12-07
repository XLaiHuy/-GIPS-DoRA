"""Tests for Counterfactual JSON Schema Conformity and Split Isolation."""

import json
from pathlib import Path
import jsonschema
import pytest

from src.counterfactual.engine import CounterfactualEngine, validate_counterfactual_record
from src.counterfactual.router import ModelRouter
from src.counterfactual.skeleton import SemanticSkeletonExtractor


@pytest.fixture
def schemas():
    schema_dir = Path("src/counterfactual/schemas")
    if not schema_dir.exists():
        schema_dir = Path("counterfactual_pipeline/schemas")

    with open(schema_dir / "counterfactual_record.schema.json", "r", encoding="utf-8") as f:
        cf_schema = json.load(f)

    with open(schema_dir / "semantic_skeleton.schema.json", "r", encoding="utf-8") as f:
        sk_schema = json.load(f)

    return {"record": cf_schema, "skeleton": sk_schema}


@pytest.fixture
def sample_chunk():
    return {
        "chunk_id": "chunk_schema_test_01",
        "document_id": "doc_schema_test_01",
        "text": (
            "Mô hình mạng nơ-ron học sâu tích hợp kiến trúc ResNet-50 và cơ chế Self-Attention "
            "giúp nâng cao độ chính xác nhận dạng đạt 94.8% trên tập dữ liệu kiểm thử. "
            "Thời gian xử lý mỗi khung hình đạt 12.5ms với batch size 32."
        ),
        "split": "dev",
        "topic_cluster": "artificial_intelligence",
        "thesis_title": "Nghiên cứu thị giác máy tính trong xe tự hành",
        "section_heading": "4.2 Đánh giá thực nghiệm",
    }


def test_semantic_skeleton_schema_conformity(schemas, sample_chunk):
    extractor = SemanticSkeletonExtractor()
    skeleton = extractor.extract_skeleton(sample_chunk)

    # Validate against semantic_skeleton.schema.json
    jsonschema.validate(instance=skeleton, schema=schemas["skeleton"])
    assert skeleton["source_passage_id"] == sample_chunk["chunk_id"]
    assert skeleton["source_document_id"] == sample_chunk["document_id"]
    assert skeleton["target_length_bucket"] in ["64-127", "128-255", "256-512", ">512"]
    assert len(skeleton["key_entities"]) > 0


def test_polish_record_schema_conformity(schemas, sample_chunk):
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    for level in ["light", "medium", "heavy"]:
        rec = engine.generate_polish_record(
            sample_chunk,
            model_name="meta-llama/Llama-3.3-70B-Instruct",
            level=level,
        )

        # Validate with engine helper
        assert validate_counterfactual_record(rec) is True

        # Validate with jsonschema library directly
        jsonschema.validate(instance=rec, schema=schemas["record"])

        # Check critical invariants
        assert rec["split"] == sample_chunk["split"], "Split leakage: split was modified!"
        assert rec["source_document_id"] == sample_chunk["document_id"]
        assert rec["label_type"] == "P"
        assert rec["label_id"] == 1


def test_generation_record_schema_conformity(schemas, sample_chunk):
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    rec = engine.generate_generation_record(
        sample_chunk,
        model_name="deepseek-ai/DeepSeek-V3.1",
    )

    # Validate with engine helper
    assert validate_counterfactual_record(rec) is True

    # Validate with jsonschema library directly
    jsonschema.validate(instance=rec, schema=schemas["record"])

    # Check critical invariants
    assert rec["split"] == sample_chunk["split"]
    assert rec["source_document_id"] == sample_chunk["document_id"]
    assert rec["label_type"] == "G"
    assert rec["label_id"] == 2
    assert "semantic_skeleton" in rec


def test_split_isolation_invariance():
    """Confirms that counterfactual records strictly inherit split and document IDs."""
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    for split in ["train", "dev", "test"]:
        dummy = {
            "chunk_id": f"chunk_iso_{split}",
            "document_id": f"doc_iso_{split}",
            "text": "Kiểm thử cách ly phân chia tập dữ liệu không rò rỉ thông tin.",
            "split": split,
            "topic_cluster": "cybersecurity",
        }
        rec_p = engine.generate_polish_record(dummy, model_name="gpt-6-luna", level="medium")
        rec_g = engine.generate_generation_record(dummy, model_name="gpt-6-luna")

        assert rec_p["split"] == split
        assert rec_p["source_document_id"] == f"doc_iso_{split}"
        assert rec_g["split"] == split
        assert rec_g["source_document_id"] == f"doc_iso_{split}"
