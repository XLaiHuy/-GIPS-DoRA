"""Regression & integrity tests for paper-ready release artifacts and Kaggle split-directory loading."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import pytest

from src.training.gips_pipeline import (
    CLAIM_EXTRACTOR_VERSION,
    PROMPT_TEMPLATE_VERSION,
    expand_jsonl_paths,
    load_split_examples,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_gz_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_expand_jsonl_paths_and_directory_parity(tmp_path: Path) -> None:
    human_dir = tmp_path / "human"
    for sp, doc_id, pid in (
        ("train", "doc_tr", "h_tr_1"),
        ("dev", "doc_dv", "h_dv_1"),
        ("test", "doc_te", "h_te_1"),
    ):
        _write_gz_jsonl(
            human_dir / f"{sp}.jsonl.gz",
            [{
                "chunk_id": pid,
                "document_id": doc_id,
                "split": sp,
                "text": "Câu một trình bày giả thuyết. Câu hai phân tích kết quả thực nghiệm.",
                "sentences": [
                    "Câu một trình bày giả thuyết.",
                    "Câu hai phân tích kết quả thực nghiệm.",
                ],
            }],
        )

    cf_rows = []
    for sp, doc_id, model, pid, lid_str in (
        ("train", "doc_tr", "gpt-6-luna", "h_tr_1", "P"),
        ("train", "doc_tr", "gpt-6-luna", "h_tr_1", "G"),
        ("dev", "doc_dv", "gpt-6-luna", "h_dv_1", "P"),
        ("dev", "doc_dv", "gpt-6-luna", "h_dv_1", "G"),
        ("test", "doc_te", "gemini-3.5-flash-lite", "h_te_1", "P"),
        ("test", "doc_te", "gemini-3.5-flash-lite", "h_te_1", "G"),
    ):
        rec = {
            "record_id": f"cf_{sp}_{lid_str.lower()}",
            "split": sp,
            "source_passage_id": pid,
            "source_document_id": doc_id,
            "model_name": model,
            "label_type": lid_str,
            "label_id": 1 if lid_str == "P" else 2,
            "intervention_type": "p_medium" if lid_str == "P" else "g_independent",
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "text": "Câu một diễn đạt lại giả thuyết. Câu hai trình bày lại kết quả thực nghiệm.",
            "sentences": [
                "Câu một diễn đạt lại giả thuyết.",
                "Câu hai trình bày lại kết quả thực nghiệm.",
            ],
        }
        if lid_str == "G":
            rec["claim_extractor_version"] = CLAIM_EXTRACTOR_VERSION
        cf_rows.append(rec)

    single_cf = tmp_path / "all_cf.jsonl"
    _write_jsonl(single_cf, cf_rows)

    cf_split_dir = tmp_path / "counterfactual"
    cf_by_split: dict[str, list[dict]] = {}
    for row in cf_rows:
        cf_by_split.setdefault(row["split"], []).append(row)
    for sp, rows in cf_by_split.items():
        _write_jsonl(cf_split_dir / f"{sp}.jsonl", rows)

    expanded = expand_jsonl_paths([cf_split_dir])
    assert [p.name for p in expanded] == ["train.jsonl", "dev.jsonl", "test.jsonl"]

    ex_single, man_single = load_split_examples(
        human_dir,
        [single_cf],
        train_generator_models=["gpt-6-luna"],
        test_generator_models=["gemini-3.5-flash-lite"],
    )
    ex_dir, man_dir = load_split_examples(
        human_dir,
        [cf_split_dir],
        train_generator_models=["gpt-6-luna"],
        test_generator_models=["gemini-3.5-flash-lite"],
    )
    assert man_single["class_counts"] == man_dir["class_counts"]
    for sp in ("train", "dev", "test"):
        assert sorted(x.passage_id for x in ex_single[sp]) == sorted(x.passage_id for x in ex_dir[sp])


def test_results_and_checkpoint_manifests_consistency() -> None:
    eval_dir = REPO_ROOT / "results" / "eval_summaries"
    summaries = sorted(eval_dir.glob("*.summary.json"))
    assert len(summaries) == 38

    stats = json.loads((REPO_ROOT / "results" / "manifests" / "PAPER_FINAL_STATS.json").read_text(encoding="utf-8"))
    assert stats["n_discovered_runs"] == 38

    manifest = json.loads((REPO_ROOT / "checkpoints" / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["total_checkpoints"] == 35
    assert manifest["flagship_count"] == 6

    readme_txt = (REPO_ROOT / "checkpoints" / "README.md").read_text(encoding="utf-8")
    docs_ckpt_txt = (REPO_ROOT / "docs" / "CHECKPOINTS.md").read_text(encoding="utf-8")
    for entry in manifest["checkpoints"]:
        assert len(entry["sha256"]) == 64
        if entry["is_flagship"]:
            assert entry["sha256"][:16] in readme_txt
            assert f"{entry['size_bytes']:,}" in readme_txt
            assert entry["sha256"] in docs_ckpt_txt


def test_architecture_diagrams_pass_vector_audit() -> None:
    import scripts.build_paper_diagrams as bpd

    assert len(bpd.DIAGRAMS) == 4
    for stem, spec in bpd.DIAGRAMS.items():
        svg_path = bpd.ARCH_DIR / f"{stem}.svg"
        pdf_path = bpd.ARCH_DIR / f"{stem}.pdf"
        png_path = bpd.ARCH_DIR / f"{stem}.png"
        assert svg_path.is_file(), f"Missing diagram SVG: {svg_path}"
        assert pdf_path.is_file(), f"Missing diagram PDF: {pdf_path}"
        assert png_path.is_file(), f"Missing diagram PNG: {png_path}"
        res = bpd.verify_pdf(pdf_path, spec["required_terms"])
        assert res["status"] == "PASS"
        assert res["drawings"] > 120
        assert res["max_overlap_pt2"] <= 0.3


def test_international_github_release_files_and_readme_links() -> None:
    license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_txt
    data_license_txt = (REPO_ROOT / "LICENSE-DATA.md").read_text(encoding="utf-8")
    assert "CC-BY-NC-SA-4.0" in data_license_txt

    cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "cff-version: 1.2.0" in cff_txt
    assert "XLaiHuy" in cff_txt

    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "build_paper_diagrams.py --verify-only" in ci_txt
    assert "test_paper_release_packaging.py" in ci_txt

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # Verify all relative markdown/image links resolve to real workspace files
    links = re.findall(r'(?:href|src)="([^"]+)"|\]\(([^)]+)\)', readme_txt)
    for a, b in links:
        target = (a or b).split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (REPO_ROOT / target).resolve()
        assert resolved.exists(), f"Broken relative link in README.md: {target}"


def test_kaggle_sanitizer_and_zero_pii_bundle() -> None:
    import scripts.build_kaggle_bundles as bkb

    raw_h = {
        "chunk_id": "doc1_c0",
        "passage_id": "legacy_p0",
        "document_id": "abc" * 21 + "a",
        "split": "train",
        "text": "Câu kiểm thử sạch.",
        "sentences": ["Câu kiểm thử sạch."],
        "sentence_count": 1,
        "approx_tokens": 5,
        "bbox": [0, 0, 100, 100],
        "pdf_sha256": "deadbeef",
        "run_id": "internal_run",
    }
    clean_h = bkb.sanitize_human_record(raw_h)
    assert clean_h["passage_id"] == "doc1_c0"
    assert not (set(clean_h.keys()) & bkb.FORBIDDEN_SANITIZED_KEYS)

    raw_cf = {
        "record_id": "cf_1",
        "source_passage_id": "doc1_c0",
        "source_document_id": raw_h["document_id"],
        "split": "train",
        "label_type": "G",
        "label_id": 2,
        "intervention_type": "g_independent",
        "model_name": "gpt-6-luna",
        "generator_family": "gpt-6-luna",
        "provider_family": "openai_compat",
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
        "prompt_hash": "1234",
        "retry_attempts": 1,
        "text": "Câu sinh độc lập.",
        "sentences": ["Câu sinh độc lập."],
        "sentence_count": 1,
        "approx_tokens": 5,
    }
    clean_cf = bkb.sanitize_counterfactual_record(raw_cf)
    assert not (set(clean_cf.keys()) & bkb.FORBIDDEN_SANITIZED_KEYS)

    # When Kaggle dataset bundle exists locally, run full Zero-PII & Kaggle 10/10 audit
    if (bkb.DATASET_BUNDLE / "dataset-metadata.json").is_file():
        report = bkb._audit_zero_pii_and_metadata()
        assert report["zero_pii_audit"] == "PASS"
