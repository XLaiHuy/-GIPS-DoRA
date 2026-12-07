"""Tier 4: CLI Integration and End-to-End Pipeline Tests."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import jsonschema
import pytest


@pytest.mark.tier4
def test_stage1_cli_help():
    """Subprocess python3 scripts/split_dataset.py --help returns 0 and displays required arguments."""
    res = subprocess.run(
        [sys.executable, "scripts/split_dataset.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--verify-only" in res.stdout
    assert "--seed" in res.stdout


@pytest.mark.tier4
def test_stage2_cli_help():
    """Subprocess python3 scripts/run_counterfactual_gen.py --help returns 0 and displays required arguments."""
    res = subprocess.run(
        [sys.executable, "scripts/run_counterfactual_gen.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0
    assert "--mock" in res.stdout
    assert "--split" in res.stdout
    assert "--group" in res.stdout


@pytest.mark.tier4
def test_stage2_cli_mock_dry_run(tmp_path):
    """Subprocess execution of run_counterfactual_gen with --mock generates 8 valid records."""
    cmd = [
        sys.executable,
        "scripts/run_counterfactual_gen.py",
        "--split",
        "dev",
        "--mock",
        "--max-samples",
        "2",
        "--output-dir",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI execution failed with stderr: {res.stderr}"

    records_file = tmp_path / "counterfactual_records.jsonl"
    assert records_file.exists(), f"Expected unified output file not found: {records_file}"

    records = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 8, f"Expected 8 records (2 chunks * 4 tasks), found {len(records)}"

    # Validate against counterfactual_record.schema.json
    schema_path = Path("src/counterfactual/schemas/counterfactual_record.schema.json")
    if not schema_path.exists():
        schema_path = Path("counterfactual_pipeline/schemas/counterfactual_record.schema.json")
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    for rec in records:
        jsonschema.validate(instance=rec, schema=schema)
        assert rec["generator_family"] == "mock"
        assert rec["split"] == "dev"


@pytest.mark.tier4
def test_stage2_cli_model_group_mock(tmp_path):
    """Subprocess execution with --group seen --mock dispatches all 4 seen models."""
    cmd = [
        sys.executable,
        "scripts/run_counterfactual_gen.py",
        "--split",
        "dev",
        "--group",
        "seen",
        "--mock",
        "--max-samples",
        "1",
        "--output-dir",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI execution failed with stderr: {res.stderr}"

    records_file = tmp_path / "counterfactual_records.jsonl"
    assert records_file.exists(), f"Unified output file not found: {records_file}"

    records = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 4 models * 1 sample * 4 tasks = 16 records
    assert len(records) == 16, f"Expected 16 records across 4 seen models, found {len(records)}"

    models_in_records = {rec["generator_model"] for rec in records}
    expected_models = {
        "meta-llama/Llama-3.3-70B-Instruct",
        "deepseek-ai/DeepSeek-V3.1",
        "gpt-6-luna",
        "gpt-4o-mini",
    }
    assert models_in_records == expected_models

    # Verify per-model partition files were created
    for model_name in expected_models:
        safe_name = model_name.replace("/", "_").replace(":", "_")
        model_file = tmp_path / f"counterfactual_dev_{safe_name}.jsonl"
        assert model_file.exists(), f"Model partition file missing: {model_file}"
        model_records = [
            json.loads(line) for line in model_file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        assert len(model_records) == 4


@pytest.mark.tier4
def test_e2e_cli_pipeline_chain(tmp_path):
    """End-to-end chained pipeline execution: split with custom ratios, then run counterfactual gen on dev split."""
    # Step 0: Extract real chunks across multiple documents to create a representative mini corpus
    sample_corpus_path = tmp_path / "sample_corpus.jsonl.gz"
    chunks = []
    seen_docs = {}
    with gzip.open("human_corpus_v2/chunks_all.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            did = c["document_id"]
            if seen_docs.get(did, 0) < 2:
                chunks.append(c)
                seen_docs[did] = seen_docs.get(did, 0) + 1
            if len(seen_docs) >= 10 and len(chunks) >= 20:
                break

    with gzip.open(sample_corpus_path, "wt", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Step 1: Run dataset splitter with custom ratio via CLI
    splits_dir = tmp_path / "custom_splits"
    split_cmd = [
        sys.executable,
        "scripts/split_dataset.py",
        "--input",
        str(sample_corpus_path),
        "--output-dir",
        str(splits_dir),
        "--train-ratio",
        "0.70",
        "--dev-ratio",
        "0.15",
        "--test-ratio",
        "0.15",
        "--seed",
        "123",
    ]
    split_res = subprocess.run(split_cmd, capture_output=True, text=True)
    assert split_res.returncode == 0, f"Splitter CLI failed with stderr: {split_res.stderr}"

    assert (splits_dir / "train.jsonl.gz").exists()
    assert (splits_dir / "dev.jsonl.gz").exists()
    assert (splits_dir / "test.jsonl.gz").exists()
    assert (splits_dir / "stats.json").exists()
    assert (splits_dir / "manifest.json").exists()

    # Step 2: Run counterfactual gen on the generated dev split in mock mode via CLI
    cf_dir = tmp_path / "counterfactual_out"
    cf_cmd = [
        sys.executable,
        "scripts/run_counterfactual_gen.py",
        "--splits-dir",
        str(splits_dir),
        "--split",
        "dev",
        "--mock",
        "--max-samples",
        "1",
        "--output-dir",
        str(cf_dir),
    ]
    cf_res = subprocess.run(cf_cmd, capture_output=True, text=True)
    assert cf_res.returncode == 0, f"Counterfactual gen CLI failed with stderr: {cf_res.stderr}"

    cf_records_file = cf_dir / "counterfactual_records.jsonl"
    assert cf_records_file.exists()
    cf_records = [json.loads(line) for line in cf_records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cf_records) == 4  # 1 sample * 4 tasks
    for r in cf_records:
        assert r["split"] == "dev"
        assert r["generator_family"] == "mock"
