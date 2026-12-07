"""Stage 1 Zero-Leakage Dataset Splitting Test Suite.

Verifies:
1. Generation and existence of train.jsonl.gz, dev.jsonl.gz, test.jsonl.gz, and stats.json.
2. Strict Zero-Leakage: pairwise document ID intersections are strictly empty (0).
3. Strict Chunk Disjointness: pairwise chunk ID intersections are strictly empty (0).
4. Chunk count preservation: exactly 28,635 clean chunks across 427 theses (Train=22,428, Dev=3,113, Test=3,094).
5. Record JSON schema compliance: passage_id / chunk_id, document_id, text, sentences, approx_tokens.
6. Statistical report consistency: stats.json matches ground truth distributions.
7. Manifest SHA-256 integrity checksums.
8. Verifier API and deliberate violation detection.
9. Deterministic reproducibility with seed 42.
10. CLI execution with --verify-only.
"""

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set

import pytest

from src.dataset import (
    DocumentLevelSplitter,
    SplitConfig,
    VerificationResult,
    ZeroLeakageVerifier,
)

SPLITS_DIR = Path("data/splits")
TRAIN_FILE = SPLITS_DIR / "train.jsonl.gz"
DEV_FILE = SPLITS_DIR / "dev.jsonl.gz"
TEST_FILE = SPLITS_DIR / "test.jsonl.gz"
STATS_FILE = SPLITS_DIR / "stats.json"
MANIFEST_FILE = SPLITS_DIR / "manifest.json"


def _read_jsonl_gz(path: Path) -> List[Dict]:
    """Helper to read all records from a gzipped JSONL file."""
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _compute_sha256(path: Path) -> str:
    """Helper to compute SHA256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------
# 1. Output File Existence & Non-emptiness
# ------------------------------------------------------------------------------

def test_stage1_split_files_exist():
    assert SPLITS_DIR.exists(), f"Splits directory {SPLITS_DIR} does not exist"
    for file_path in [TRAIN_FILE, DEV_FILE, TEST_FILE, STATS_FILE, MANIFEST_FILE]:
        assert file_path.exists(), f"Expected split artifact missing: {file_path}"
        assert file_path.is_file(), f"{file_path} is not a regular file"
        assert file_path.stat().st_size > 0, f"{file_path} is empty (0 bytes)"


# ------------------------------------------------------------------------------
# 2. Strict Zero-Leakage: Disjoint Document ID Sets
# ------------------------------------------------------------------------------

def test_stage1_zero_leakage_document_disjointness():
    train_records = _read_jsonl_gz(TRAIN_FILE)
    dev_records = _read_jsonl_gz(DEV_FILE)
    test_records = _read_jsonl_gz(TEST_FILE)

    train_docs: Set[str] = {r["document_id"] for r in train_records}
    dev_docs: Set[str] = {r["document_id"] for r in dev_records}
    test_docs: Set[str] = {r["document_id"] for r in test_records}

    # Strict mathematical disjointness
    train_dev_overlap = train_docs.intersection(dev_docs)
    train_test_overlap = train_docs.intersection(test_docs)
    dev_test_overlap = dev_docs.intersection(test_docs)

    assert len(train_dev_overlap) == 0, (
        f"Train and Dev share {len(train_dev_overlap)} documents: {train_dev_overlap}"
    )
    assert len(train_test_overlap) == 0, (
        f"Train and Test share {len(train_test_overlap)} documents: {train_test_overlap}"
    )
    assert len(dev_test_overlap) == 0, (
        f"Dev and Test share {len(dev_test_overlap)} documents: {dev_test_overlap}"
    )

    # Active document counts
    assert len(train_docs) == 334, f"Expected 334 active train docs, got {len(train_docs)}"
    assert len(dev_docs) == 42, f"Expected 42 active dev docs, got {len(dev_docs)}"
    assert len(test_docs) == 42, f"Expected 42 active test docs, got {len(test_docs)}"
    assert len(train_docs) + len(dev_docs) + len(test_docs) == 418


# ------------------------------------------------------------------------------
# 3. Strict Chunk Disjointness
# ------------------------------------------------------------------------------

def test_stage1_zero_leakage_chunk_disjointness():
    train_records = _read_jsonl_gz(TRAIN_FILE)
    dev_records = _read_jsonl_gz(DEV_FILE)
    test_records = _read_jsonl_gz(TEST_FILE)

    train_chunks: Set[str] = {r["chunk_id"] for r in train_records}
    dev_chunks: Set[str] = {r["chunk_id"] for r in dev_records}
    test_chunks: Set[str] = {r["chunk_id"] for r in test_records}

    assert len(train_chunks.intersection(dev_chunks)) == 0, "Train and Dev share chunks!"
    assert len(train_chunks.intersection(test_chunks)) == 0, "Train and Test share chunks!"
    assert len(dev_chunks.intersection(test_chunks)) == 0, "Dev and Test share chunks!"


# ------------------------------------------------------------------------------
# 4. Total Chunk Count Preservation
# ------------------------------------------------------------------------------

def test_stage1_exact_chunk_counts():
    train_records = _read_jsonl_gz(TRAIN_FILE)
    dev_records = _read_jsonl_gz(DEV_FILE)
    test_records = _read_jsonl_gz(TEST_FILE)

    assert len(train_records) == 22428, f"Expected 22,428 train chunks, got {len(train_records)}"
    assert len(dev_records) == 3113, f"Expected 3,113 dev chunks, got {len(dev_records)}"
    assert len(test_records) == 3094, f"Expected 3,094 test chunks, got {len(test_records)}"

    total_chunks = len(train_records) + len(dev_records) + len(test_records)
    assert total_chunks == 28635, f"Expected total 28,635 chunks, got {total_chunks}"


# ------------------------------------------------------------------------------
# 5. Record JSON Schema Compliance & Required Fields
# ------------------------------------------------------------------------------

def test_stage1_chunk_record_schema():
    expected_splits = [
        (TRAIN_FILE, "train"),
        (DEV_FILE, "dev"),
        (TEST_FILE, "test"),
    ]

    for file_path, split_name in expected_splits:
        records = _read_jsonl_gz(file_path)
        # Spot check first 100 and last 100 records for fast yet rigorous verification
        check_samples = records[:100] + records[-100:]
        for rec in check_samples:
            # 1. passage_id / chunk_id
            assert "chunk_id" in rec and rec["chunk_id"].startswith("chunk_")
            assert "passage_id" in rec and rec["passage_id"] == rec["chunk_id"]

            # 2. document_id
            assert "document_id" in rec and len(rec["document_id"]) == 64

            # 3. text
            assert "text" in rec and isinstance(rec["text"], str) and len(rec["text"].strip()) > 0

            # 4. sentences / sentence_ids
            assert "sentence_ids" in rec and isinstance(rec["sentence_ids"], list) and len(rec["sentence_ids"]) > 0
            assert "sentences" in rec and isinstance(rec["sentences"], list)

            # 5. approx_tokens
            assert "approx_tokens" in rec and isinstance(rec["approx_tokens"], int) and rec["approx_tokens"] >= 30

            # 6. split tag
            assert rec.get("split") == split_name

            # 7. provenance status & ready
            assert isinstance(rec.get("ready"), bool)
            assert "pdf_sha256" in rec
            assert "text_sha256" in rec


# ------------------------------------------------------------------------------
# 6. stats.json Consistency
# ------------------------------------------------------------------------------

def test_stage1_stats_json_consistency():
    with open(STATS_FILE, "r", encoding="utf-8") as f:
        stats = json.load(f)

    summary = stats["dataset_summary"]
    assert summary["total_chunks"] == 28635
    assert summary["total_documents_catalog"] == 427
    assert summary["total_documents_active"] == 418
    assert summary["total_sentences"] == 81154
    assert summary["total_tokens"] == 3310210
    assert summary["split_seed"] == 42
    assert summary["zero_leakage_verified"] is True

    # Splits detail
    tr = stats["splits"]["train"]
    dv = stats["splits"]["dev"]
    ts = stats["splits"]["test"]

    assert tr["chunk_count"] == 22428
    assert dv["chunk_count"] == 3113
    assert ts["chunk_count"] == 3094

    assert tr["document_count"] == 341
    assert dv["document_count"] == 43
    assert ts["document_count"] == 43

    assert tr["active_document_count"] == 334
    assert dv["active_document_count"] == 42
    assert ts["active_document_count"] == 42

    assert tr["sentence_count"] == 63525
    assert dv["sentence_count"] == 8946
    assert ts["sentence_count"] == 8683

    assert tr["token_count"] == 2567147
    assert dv["token_count"] == 362826
    assert ts["token_count"] == 380237

    # Top-level summary blocks
    assert stats["documents"]["train"] == 341
    assert stats["documents"]["dev"] == 43
    assert stats["documents"]["test"] == 43
    assert stats["documents"]["total"] == 427

    assert stats["chunks"]["train"] == 22428
    assert stats["chunks"]["dev"] == 3113
    assert stats["chunks"]["test"] == 3094
    assert stats["chunks"]["total"] == 28635

    assert stats["sentences"]["total"] == 81154
    assert stats["tokens"]["total"] == 3310210

    # Leakage audit section
    audit = stats["leakage_audit"]
    assert audit["doc_overlap_train_dev"] == 0
    assert audit["doc_overlap_train_test"] == 0
    assert audit["doc_overlap_dev_test"] == 0
    assert audit["chunk_overlap_train_dev"] == 0
    assert audit["chunk_overlap_train_test"] == 0
    assert audit["chunk_overlap_dev_test"] == 0


# ------------------------------------------------------------------------------
# 7. manifest.json SHA-256 Integrity
# ------------------------------------------------------------------------------

def test_stage1_manifest_sha256_integrity():
    with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files_info = manifest["files"]
    for fname in ["train.jsonl.gz", "dev.jsonl.gz", "test.jsonl.gz"]:
        target_path = SPLITS_DIR / fname
        assert fname in files_info
        expected_sha = files_info[fname]["sha256"]
        actual_sha = _compute_sha256(target_path)
        assert actual_sha == expected_sha, f"SHA256 mismatch for {fname}"
        assert target_path.stat().st_size == files_info[fname]["bytes"]


# ------------------------------------------------------------------------------
# 8. Verifier API Verification
# ------------------------------------------------------------------------------

def test_stage1_zero_leakage_verifier_api():
    result = ZeroLeakageVerifier.verify(
        output_dir=SPLITS_DIR,
        expected_total_chunks=28635,
        assert_on_failure=True,
    )
    assert isinstance(result, VerificationResult)
    assert result.is_zero_leakage is True
    assert bool(result) is True
    assert result.train_dev_doc_overlap == 0
    assert result.train_test_doc_overlap == 0
    assert result.dev_test_doc_overlap == 0
    assert result.total_chunks_observed == 28635


# ------------------------------------------------------------------------------
# 9. Verifier Rejection of Artificial Leakage
# ------------------------------------------------------------------------------

def test_stage1_zero_leakage_verifier_detects_violation():
    # Deliberately construct an overlapping partition
    leaked_splits = {
        "train": [{"chunk_id": "c1", "document_id": "doc_shared"}],
        "dev": [{"chunk_id": "c2", "document_id": "doc_shared"}],
        "test": [{"chunk_id": "c3", "document_id": "doc_clean"}],
    }

    with pytest.raises(AssertionError, match="Train/Dev document overlap"):
        ZeroLeakageVerifier.verify(splits=leaked_splits, expected_total_chunks=3, assert_on_failure=True)

    # Chunk ID collision
    chunk_collision_splits = {
        "train": [{"chunk_id": "c_dup", "document_id": "doc_1"}],
        "dev": [{"chunk_id": "c_dup", "document_id": "doc_2"}],
        "test": [{"chunk_id": "c3", "document_id": "doc_3"}],
    }

    with pytest.raises(AssertionError, match="Train/Dev chunk overlap"):
        ZeroLeakageVerifier.verify(splits=chunk_collision_splits, expected_total_chunks=3, assert_on_failure=True)


# ------------------------------------------------------------------------------
# 10. DocumentLevelSplitter Deterministic Reproducibility
# ------------------------------------------------------------------------------

def test_stage1_document_level_splitter_reproducibility():
    doc_ids = [f"thesis_{i:04d}" for i in range(100)]
    splitter_a = DocumentLevelSplitter(config=SplitConfig(seed=42))
    splitter_b = DocumentLevelSplitter(config=SplitConfig(seed=42))

    assign_a = splitter_a.partition_documents(doc_ids)
    assign_b = splitter_b.partition_documents(doc_ids)

    assert assign_a.train_doc_ids == assign_b.train_doc_ids
    assert assign_a.dev_doc_ids == assign_b.dev_doc_ids
    assert assign_a.test_doc_ids == assign_b.test_doc_ids


# ------------------------------------------------------------------------------
# 11. CLI --verify-only Execution
# ------------------------------------------------------------------------------

def test_stage1_cli_verify_only():
    cmd = [
        sys.executable,
        "scripts/split_dataset.py",
        "--output-dir",
        str(SPLITS_DIR),
        "--verify-only",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"CLI verify-only failed: {proc.stderr}"
    assert "Zero-Leakage Status: PASSED" in proc.stdout


# ------------------------------------------------------------------------------
# 12. SplitConfig Ratio Sum Validation
# ------------------------------------------------------------------------------

def test_stage1_split_config_ratio_sum_validation():
    # Valid configurations summing to 1.0
    config_default = SplitConfig(train_ratio=0.80, dev_ratio=0.10, test_ratio=0.10)
    assert config_default.train_ratio == 0.80

    config_custom = SplitConfig(train_ratio=0.70, dev_ratio=0.15, test_ratio=0.15)
    assert config_custom.train_ratio == 0.70

    # Invalid sum (> 1.0)
    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        SplitConfig(train_ratio=0.80, dev_ratio=0.15, test_ratio=0.15)

    # Invalid sum (< 1.0)
    with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
        SplitConfig(train_ratio=0.70, dev_ratio=0.10, test_ratio=0.10)


# ------------------------------------------------------------------------------
# 13. Dynamic Custom Ratio Partitioning
# ------------------------------------------------------------------------------

def test_stage1_custom_ratios_partitioning():
    # Canonical 427 document corpus with default ratios -> 341 / 43 / 43
    doc_ids_427 = [f"thesis_{i:04d}" for i in range(427)]
    splitter_default = DocumentLevelSplitter(train_ratio=0.80, dev_ratio=0.10, test_ratio=0.10)
    assign_default = splitter_default.partition_documents(doc_ids_427)
    assert len(assign_default.train_doc_ids) == 341
    assert len(assign_default.dev_doc_ids) == 43
    assert len(assign_default.test_doc_ids) == 43

    # Canonical 427 document corpus with custom ratios (0.7, 0.15, 0.15) -> 299 / 64 / 64
    splitter_custom = DocumentLevelSplitter(train_ratio=0.70, dev_ratio=0.15, test_ratio=0.15)
    assign_custom = splitter_custom.partition_documents(doc_ids_427)
    assert len(assign_custom.train_doc_ids) == 299
    assert len(assign_custom.dev_doc_ids) == 64
    assert len(assign_custom.test_doc_ids) == 64

    # Strict zero-leakage check on custom split
    assert len(assign_custom.train_doc_ids.intersection(assign_custom.dev_doc_ids)) == 0
    assert len(assign_custom.train_doc_ids.intersection(assign_custom.test_doc_ids)) == 0
    assert len(assign_custom.dev_doc_ids.intersection(assign_custom.test_doc_ids)) == 0
    total_custom = (
        len(assign_custom.train_doc_ids) + len(assign_custom.dev_doc_ids) + len(assign_custom.test_doc_ids)
    )
    assert total_custom == 427


# ------------------------------------------------------------------------------
# 14. Verifier Empty Directory & Missing File Handling
# ------------------------------------------------------------------------------

def test_stage1_verifier_empty_directory_handling(tmp_path):
    empty_dir = tmp_path / "empty_splits"
    empty_dir.mkdir()

    # Empty directory with assert_on_failure=True raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Missing required split file"):
        ZeroLeakageVerifier.verify(output_dir=empty_dir, assert_on_failure=True)

    # Empty directory with assert_on_failure=False returns is_zero_leakage=False
    result_empty = ZeroLeakageVerifier.verify(output_dir=empty_dir, assert_on_failure=False)
    assert result_empty.is_zero_leakage is False
    assert bool(result_empty) is False

    # Non-existent directory handling
    non_existent_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="Output directory does not exist"):
        ZeroLeakageVerifier.verify(output_dir=non_existent_dir, assert_on_failure=True)

    result_non_existent = ZeroLeakageVerifier.verify(output_dir=non_existent_dir, assert_on_failure=False)
    assert result_non_existent.is_zero_leakage is False
