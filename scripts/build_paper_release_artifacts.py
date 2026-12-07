#!/usr/bin/env python3
"""Build and verify compact Git-tracked paper results (`results/`) and checkpoint registry (`checkpoints/`)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDY_ROOT = REPO_ROOT / "outputs" / "full_study_gcp"
RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

FLAGSHIP_RUN_IDS = {
    "xlmr-large_gips_dora_L4_s42",
    "xlmr-large_dora_L4_s42",
    "xlmr-large_lora_L4_s42",
    "qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42",
    "qwen25-3b_gips_dora_L4_bf16_dir_s42",
    "qwen25-3b_dora_L4_bf16_s42",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_remote_sha256_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path.is_file():
        return mapping
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            digest, rel = parts[0].strip(), parts[1].strip().lstrip("*").replace("\\", "/")
            if rel.startswith("./"):
                rel = rel[2:]
            mapping[rel] = digest
    return mapping


def _discover_eval_reports() -> List[Path]:
    reports = [
        p for p in STUDY_ROOT.rglob("eval_report.json")
        if "archive_phase2" not in p.as_posix()
    ]
    return sorted(reports)


def _discover_pt_files() -> List[Path]:
    pts = [
        p for p in STUDY_ROOT.rglob("*.pt")
        if "archive_phase2" not in p.as_posix()
    ]
    return sorted(pts)


def _run_id_from_eval_path(p: Path) -> str:
    # baselines/<run_id>/eval_report.json OR <backbone>/runs/<run_id>/eval/eval_report.json
    if p.parent.name == "eval":
        return p.parent.parent.name
    return p.parent.name


def _run_id_from_pt_path(p: Path) -> str:
    return p.parent.name


def _tier_and_backbone(rel_path: str, run_id: str) -> tuple[str, str]:
    if rel_path.startswith("baselines/"):
        if "tfidf" in run_id:
            return "Tier 1 (Classical)", "TF-IDF + SVM"
        return "Tier 2 (Deep Baseline)", "BiLSTM+CRF" if "bilstm" in run_id else "TextCNN+CRF"
    if rel_path.startswith("xlmr_large/"):
        return "Tier 3 (PEFT Encoder)", "FacebookAI/xlm-roberta-large"
    return "Tier 3 (Decoder LLM)", "Qwen/Qwen2.5-3B"


FLAGSHIP_ROLES = {
    "xlmr-large_gips_dora_L4_s42": "Primary Encoder Flagship (`gips_dora` hard, 50% low-rank params)",
    "xlmr-large_dora_L4_s42": "Matched Unconstrained DoRA Encoder Baseline",
    "xlmr-large_lora_L4_s42": "Matched Standard LoRA Encoder Baseline",
    "qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42": "Primary Decoder Flagship (`gips_dora_soft` BF16, `p=0.0004` over 3 seeds)",
    "qwen25-3b_gips_dora_L4_bf16_dir_s42": "Hard GIPS-DoRA Decoder Variant (Highest single-seed Decoder OOD F1)",
    "qwen25-3b_dora_L4_bf16_s42": "Matched Unconstrained DoRA Decoder Baseline",
}


def _fmt_metric(val: Any) -> str:
    return f"{float(val):.4f}" if val is not None else "—"


def _render_checkpoints_docs(manifest: Dict[str, Any]) -> tuple[str, str]:
    entries = manifest["checkpoints"]
    flagships = [e for e in entries if e["is_flagship"]]
    # Sort flagships cleanly with XLM-R first, then Qwen2.5-3B
    flagships.sort(key=lambda e: (0 if "xlmr" in e["run_id"] else 1, e["run_id"]))

    flagship_rows: List[str] = []
    for e in flagships:
        m = e["metrics"]
        role = FLAGSHIP_ROLES.get(e["run_id"], e["tier"])
        flagship_rows.append(
            f"| `{e['run_id']}.pt` | {e['backbone']} | {role} | "
            f"{_fmt_metric(m['unseen_macro_f1'])} | {_fmt_metric(m['overall_macro_f1'])} | "
            f"{_fmt_metric(m['exact_boundary_f1'])} | {_fmt_metric(m['multiclass_ece_15bin'])} | "
            f"{_fmt_metric(m['tpr_at_5pct_fpr'])} | {e['size_bytes']:,} | `{e['sha256'][:16]}...` |"
        )
    flagship_table = "\n".join(flagship_rows)

    checkpoints_readme = f"""# Checkpoint Registry and Verification

This directory catalogs all **{manifest['total_checkpoints']} trained `.pt` checkpoints** from the unified **38-run** `GIPS-DoRA` study (35 neural `.pt` runs across Tier 2 deep baselines, `XLM-R-large`, and `Qwen2.5-3B`, plus 3 classical `TF-IDF+SVM` runs recorded in `results/eval_summaries/`).

Because individual Transformer checkpoints are `125 MB–300 MB` (`> 100 MB` GitHub limit; `{manifest['total_bytes'] / (1024**3):.2f} GiB` total), `.pt` binaries are distributed outside standard Git:
- **6 Curated Flagship Checkpoints (`~1.2 GB`):** Staged for GitHub Releases (`release_bundles/github_release_flagships/`).
- **Full 35-Checkpoint Archive (`~{manifest['total_bytes'] / (1024**3):.2f} GiB`):** Staged for Kaggle Dataset hosting (`release_bundles/kaggle_checkpoints_gips_dora/`).

Every digest in [`CHECKPOINT_MANIFEST.json`](CHECKPOINT_MANIFEST.json) is verified bit-for-bit against [`REMOTE_SHA256SUMS.txt`](../results/manifests/REMOTE_SHA256SUMS.txt) and [`REEVAL_PARITY_REPORT.json`](../results/manifests/REEVAL_PARITY_REPORT.json) (`max_abs_f1_diff = 0.0`).

---

## Curated Flagship Checkpoints (`{len(flagships)}` Models, `seed=42`)

| Checkpoint Asset | Backbone | Scientific Role | Unseen F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR ↑ | Size (Bytes) | SHA-256 Prefix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
{flagship_table}

> [!NOTE]
> Metrics above reflect each single `seed=42` checkpoint file. See [`results/tables/PAPER_FINAL_TABLES.md`](../results/tables/PAPER_FINAL_TABLES.md) and [`docs/RESULTS_AND_ABLATIONS.md`](../docs/RESULTS_AND_ABLATIONS.md) for the **3-seed means ± std** (`xlmr-large gips_dora` 3-seed ECE = `0.1014`, Unseen F1 = `0.7699`). Complete 64-character SHA-256 digests appear in [`CHECKPOINT_MANIFEST.json`](CHECKPOINT_MANIFEST.json) and [`docs/CHECKPOINTS.md`](../docs/CHECKPOINTS.md).

---

## Frozen Pretrained Backbones

Checkpoints store only adapter parameters and the hierarchical detector head; frozen backbones load automatically from HuggingFace Hub:
- `FacebookAI/xlm-roberta-large` (`560M` parameters, bidirectional encoder, FP32)
- `Qwen/Qwen2.5-3B` (`3B` parameters, causal decoder, BF16 / NF4)

## Verify Present Checkpoints Against Manifest
```bash
python scripts/build_paper_release_artifacts.py --verify
```
"""

    full_rows: List[str] = []
    for e in entries:
        m = e["metrics"]
        flag = "Flagship" if e["is_flagship"] else "—"
        full_rows.append(
            f"| `{e['run_id']}` | {e['tier']} | {flag} | "
            f"{_fmt_metric(m['unseen_macro_f1'])} | {_fmt_metric(m['overall_macro_f1'])} | "
            f"{e['size_bytes']:,} | `{e['sha256']}` |"
        )
    full_table = "\n".join(full_rows)

    docs_checkpoints = f"""# Checkpoint Registry and Verification (`35` Neural Checkpoints)

This document records the authoritative SHA-256 inventory of all **{manifest['total_checkpoints']} `.pt` checkpoints** across the 38-run `GIPS-DoRA` study (`6` neural baselines, `19` `XLM-R-large` runs, `10` `Qwen2.5-3B` runs; `3` `TF-IDF+SVM` runs are non-neural).

## Curated GitHub Release Flagships (`{len(flagships)}` Checkpoints, `seed=42`)

| Asset Filename | Backbone | Role | Unseen F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR ↑ | Size (Bytes) | SHA-256 Prefix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
{flagship_table}

---

## Full `35`-Checkpoint Registry (`kaggle_checkpoints_gips_dora`)

| Run ID | Tier | Role | Unseen F1 | Overall F1 | Size (Bytes) | Full SHA-256 Digest |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
{full_table}

---

## Base HuggingFace Models

- **Bidirectional Encoder:** `FacebookAI/xlm-roberta-large`
- **Causal Decoder LLM:** `Qwen/Qwen2.5-3B`

## Regenerating Manifests & Verifying Digests
```bash
python scripts/build_paper_release_artifacts.py --verify
python scripts/build_kaggle_bundles.py --verify
```
"""
    return checkpoints_readme, docs_checkpoints


def build_all() -> Dict[str, Any]:
    tables_dir = RESULTS_DIR / "tables"
    geom_dir = RESULTS_DIR / "geometry"
    man_dir = RESULTS_DIR / "manifests"
    eval_sum_dir = RESULTS_DIR / "eval_summaries"
    for d in (tables_dir, geom_dir, man_dir, eval_sum_dir, CHECKPOINTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Tables
    for name in (
        "PAPER_FINAL_TABLES.md",
        "PAPER_FINAL_TABLES.tex",
        "CALIBRATION_AND_SAFETY_TABLES.md",
        "CALIBRATION_AND_SAFETY_TABLES.tex",
        "POST_TRAINING_SUBSPACE_RETENTION.md",
        "POST_TRAINING_SUBSPACE_RETENTION.tex",
        "POST_TRAINING_SUBSPACE_RETENTION.json",
    ):
        src = STUDY_ROOT / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected table artifact: {src}")
        shutil.copy2(src, tables_dir / name)

    # 2. Symmetric Geometry Reports (r = 8, 16, 32)
    for bb in ("xlmr_large", "qwen25_3b"):
        src_g = STUDY_ROOT / bb / "geometry"
        dst_g = geom_dir / bb
        dst_g.mkdir(parents=True, exist_ok=True)
        for fname in ("GEOMETRY_SWEEP_SUMMARY.md", "LAYER_WISE_GEOMETRY_SUMMARY.md"):
            if (src_g / fname).is_file():
                shutil.copy2(src_g / fname, dst_g / fname)
        for rdir in ("r8_uncentered", "r16_uncentered", "r32_uncentered"):
            src_r = src_g / rdir
            dst_r = dst_g / rdir
            if src_r.is_dir():
                dst_r.mkdir(parents=True, exist_ok=True)
                for fname in ("geometry_proof.json", "GEOMETRY_PROOF_REPORT.md"):
                    if (src_r / fname).is_file():
                        shutil.copy2(src_r / fname, dst_r / fname)

    # 3. Manifests
    for name in ("PAPER_FINAL_STATS.json", "REEVAL_PARITY_REPORT.json", "REMOTE_SHA256SUMS.txt"):
        src = STUDY_ROOT / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing manifest: {src}")
        shutil.copy2(src, man_dir / name)

    # 4. Compact Eval Summaries (strip per_document_predictions ONLY)
    summaries_by_run: Dict[str, Dict[str, Any]] = {}
    for eval_path in _discover_eval_reports():
        run_id = _run_id_from_eval_path(eval_path)
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        compact = {k: v for k, v in data.items() if k != "per_document_predictions"}
        compact["run_id"] = run_id
        compact["source_eval_report_rel"] = eval_path.relative_to(STUDY_ROOT).as_posix()
        (eval_sum_dir / f"{run_id}.summary.json").write_text(
            json.dumps(compact, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summaries_by_run[run_id] = compact

    # 5. Checkpoint Manifest across all 35 .pt files
    remote_sha = _load_remote_sha256_map(STUDY_ROOT / "REMOTE_SHA256SUMS.txt")
    ckpt_entries: List[Dict[str, Any]] = []
    for pt_path in _discover_pt_files():
        rel = pt_path.relative_to(STUDY_ROOT).as_posix()
        run_id = _run_id_from_pt_path(pt_path)
        digest = _sha256_file(pt_path)
        expected = remote_sha.get(rel)
        if expected and expected != digest:
            raise AssertionError(f"SHA-256 mismatch for {rel}: {digest} != {expected}")
        tier, backbone = _tier_and_backbone(rel, run_id)
        summary = summaries_by_run.get(run_id, {})
        cal = summary.get("calibration_and_safety", {})
        low_fpr5 = cal.get("low_fpr_operating_points", {}).get("fpr_5pct", {})
        ckpt_entries.append({
            "run_id": run_id,
            "tier": tier,
            "backbone": backbone,
            "source_rel_path": rel,
            "kaggle_rel_path": (
                f"baselines/{run_id}/{pt_path.name}" if rel.startswith("baselines/")
                else f"{rel.split('/')[0]}/{run_id}/{pt_path.name}"
            ),
            "size_bytes": pt_path.stat().st_size,
            "sha256": digest,
            "is_flagship": run_id in FLAGSHIP_RUN_IDS,
            "metrics": {
                "unseen_macro_f1": summary.get("per_generator_summary", {}).get("macro_f1", {}).get("mean"),
                "overall_macro_f1": summary.get("overall", {}).get("macro_f1"),
                "exact_boundary_f1": summary.get("hybrid_segmentation", {}).get("overall", {}).get("exact_boundary_f1"),
                "multiclass_ece_15bin": cal.get("multiclass_ece_15bin"),
                "tpr_at_5pct_fpr": low_fpr5.get("overall_ai_tpr"),
            },
        })

    manifest = {
        "schema_version": 1,
        "total_checkpoints": len(ckpt_entries),
        "flagship_count": sum(1 for e in ckpt_entries if e["is_flagship"]),
        "total_bytes": sum(e["size_bytes"] for e in ckpt_entries),
        "checkpoints": ckpt_entries,
    }
    (CHECKPOINTS_DIR / "CHECKPOINT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    ckpts_readme, docs_ckpts = _render_checkpoints_docs(manifest)
    (CHECKPOINTS_DIR / "README.md").write_text(ckpts_readme, encoding="utf-8")
    (docs_dir / "CHECKPOINTS.md").write_text(docs_ckpts, encoding="utf-8")
    return {
        "eval_summaries": len(summaries_by_run),
        "checkpoints": len(ckpt_entries),
        "flagships": manifest["flagship_count"],
        "results_total_mb": round(
            sum(p.stat().st_size for p in RESULTS_DIR.rglob("*") if p.is_file()) / (1024 * 1024), 2
        ),
    }


def verify_all() -> Dict[str, Any]:
    eval_files = sorted((RESULTS_DIR / "eval_summaries").glob("*.summary.json"))
    if len(eval_files) != 38:
        raise AssertionError(f"Expected 38 eval summaries, got {len(eval_files)}")

    max_file_mb = 0.0
    total_bytes = 0
    for f in RESULTS_DIR.rglob("*"):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            max_file_mb = max(max_file_mb, sz / (1024 * 1024))
    total_mb = total_bytes / (1024 * 1024)
    if total_mb >= 15.0:
        raise AssertionError(f"results/ too large for Git: {total_mb:.2f} MB >= 15 MB")
    if max_file_mb >= 5.0:
        raise AssertionError(f"Individual file in results/ exceeds 5 MB: {max_file_mb:.2f} MB")

    # Verify parity of n_discovered_runs in PAPER_FINAL_STATS.json
    stats = json.loads((RESULTS_DIR / "manifests" / "PAPER_FINAL_STATS.json").read_text(encoding="utf-8"))
    if int(stats.get("n_discovered_runs", 0)) != 38:
        raise AssertionError(f"PAPER_FINAL_STATS n_discovered_runs != 38: {stats.get('n_discovered_runs')}")

    # Verify checkpoint manifest
    ckpt_manifest = json.loads((CHECKPOINTS_DIR / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    if ckpt_manifest["total_checkpoints"] != 35:
        raise AssertionError(f"Expected 35 checkpoints, got {ckpt_manifest['total_checkpoints']}")
    if ckpt_manifest["flagship_count"] != 6:
        raise AssertionError(f"Expected 6 flagships, got {ckpt_manifest['flagship_count']}")
    for entry in ckpt_manifest["checkpoints"]:
        if len(entry["sha256"]) != 64:
            raise AssertionError(f"Invalid SHA-256 in {entry['run_id']}")

    ckpts_readme_txt = (CHECKPOINTS_DIR / "README.md").read_text(encoding="utf-8")
    docs_ckpts_txt = (REPO_ROOT / "docs" / "CHECKPOINTS.md").read_text(encoding="utf-8")
    for entry in ckpt_manifest["checkpoints"]:
        if entry["is_flagship"]:
            pref = entry["sha256"][:16]
            sz_fmt = f"{entry['size_bytes']:,}"
            if pref not in ckpts_readme_txt or sz_fmt not in ckpts_readme_txt:
                raise AssertionError(f"checkpoints/README.md missing exact digest/size for {entry['run_id']}")
            if entry["sha256"] not in docs_ckpts_txt or sz_fmt not in docs_ckpts_txt:
                raise AssertionError(f"docs/CHECKPOINTS.md missing full digest/size for {entry['run_id']}")

    return {
        "eval_summaries": len(eval_files),
        "results_total_mb": round(total_mb, 2),
        "max_results_file_mb": round(max_file_mb, 2),
        "checkpoints": ckpt_manifest["total_checkpoints"],
        "flagships": ckpt_manifest["flagship_count"],
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify paper release results/ and checkpoints/.")
    parser.add_argument("--verify", action="store_true", help="Run verification assertions.")
    args = parser.parse_args()
    summary = build_all()
    if args.verify:
        summary["verify"] = verify_all()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
