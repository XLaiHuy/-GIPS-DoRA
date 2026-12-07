#!/usr/bin/env python3
"""Bit-exact Delta-Checkpoint packager & re-evaluator for Phase 2B calibration_and_safety closure."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_detector import build_eval_report, evaluate_checkpoint, render_eval_markdown  # noqa: E402
from src.models.baselines import (  # noqa: E402
    SentenceBiLSTMCRFDetector,
    SentenceTextCNNDetector,
    SentenceTfidfSvmDetector,
    SimpleVocab,
    predict_neural_baseline,
)
from src.training.gips_pipeline import _stratified_subsample, load_split_examples  # noqa: E402

LOGGER = logging.getLogger("phase2b_delta_checkpoints")

FROZEN_BACKBONE_BASE_SUFFIXES = (".weight", ".bias")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_frozen_backbone_base_key(key: str) -> bool:
    """True only for frozen HF backbone Linear weights/biases & NF4 quant metadata.

    NEVER called on checkpoint['model_state_dict'] because detector's dora_proj uses base_layer=None.
    """
    return key.endswith(FROZEN_BACKBONE_BASE_SUFFIXES) or (".weight." in key)


def strip_peft_checkpoint_to_delta(
    ckpt: Mapping[str, Any],
    *,
    original_sha256: Optional[str] = None,
    original_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Strip frozen backbone tensors from encoder_adapter_state_dict while preserving model_state_dict 100%."""
    delta: Dict[str, Any] = {}
    for k, v in ckpt.items():
        if k == "encoder_adapter_state_dict" and isinstance(v, dict):
            delta[k] = {ek: ev for ek, ev in v.items() if not is_frozen_backbone_base_key(str(ek))}
        else:
            delta[k] = v
    if original_sha256:
        delta["_original_checkpoint_sha256"] = str(original_sha256)
    if original_label:
        delta["_original_checkpoint_label"] = str(original_label)
    return delta


def pack_study_deltas(*, study_root: Path, output_tar: Path) -> Dict[str, Any]:
    """Pack all 23 PEFT checkpoints as delta .pt + 6 baseline_ckpt.pt + manifests + XLM-R bases into a tar.gz."""
    staging = output_tar.parent / f".tmp_{output_tar.stem}_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    manifest_records: List[Dict[str, Any]] = []
    # 1) Baselines (9 runs: 3 tfidf_svm + 6 neural baseline_ckpt.pt)
    for manifest_path in sorted((study_root / "baselines").glob("*/train_manifest.json")):
        run_dir = manifest_path.parent
        rel_dir = run_dir.relative_to(study_root)
        dst_dir = staging / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, dst_dir / "train_manifest.json")
        ckpt_path = run_dir / "baseline_ckpt.pt"
        if ckpt_path.is_file():
            shutil.copy2(ckpt_path, dst_dir / "baseline_ckpt.pt")
        eval_path = run_dir / "eval_report.json"
        if eval_path.is_file():
            rep = json.loads(eval_path.read_text(encoding="utf-8"))
            manifest_records.append({
                "kind": "baseline",
                "rel_run_dir": rel_dir.as_posix(),
                "run_id": run_dir.name,
                "original_overall_macro_f1": float(rep["overall"]["macro_f1"]),
                "original_unseen_mean_macro_f1": float(rep["per_generator_summary"]["macro_f1"]["mean"]),
                "original_checkpoint_sha256": _sha256_file(ckpt_path) if ckpt_path.is_file() else None,
            })

    # 2) PEFT runs (XLM-R + Qwen)
    for tier_name in ("xlmr_large", "qwen25_3b"):
        tier_dir = study_root / tier_name
        if not tier_dir.is_dir():
            continue
        for ckpt_path in sorted(tier_dir.glob("runs/*/checkpoint.pt")):
            run_dir = ckpt_path.parent
            rel_dir = run_dir.relative_to(study_root)
            dst_dir = staging / rel_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            manifest_src = run_dir / "training_manifest.json"
            if manifest_src.is_file():
                shutil.copy2(manifest_src, dst_dir / "training_manifest.json")
            orig_sha = _sha256_file(ckpt_path)
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            delta_ckpt = strip_peft_checkpoint_to_delta(
                raw_ckpt,
                original_sha256=orig_sha,
                original_label=f"{rel_dir.as_posix()}/checkpoint.pt",
            )
            torch.save(delta_ckpt, dst_dir / "checkpoint.pt")
            eval_path = run_dir / "eval" / "eval_report.json"
            rep = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else {}
            cfg = raw_ckpt.get("config", {})
            manifest_records.append({
                "kind": "peft",
                "tier": tier_name,
                "rel_run_dir": rel_dir.as_posix(),
                "run_id": run_dir.name,
                "encoder_model": str(raw_ckpt.get("encoder_model") or cfg.get("encoder_model") or ""),
                "quantization": str(cfg.get("quantization", "none")),
                "adapt_backbone_layers": int(cfg.get("adapt_backbone_layers", 0)),
                "original_overall_macro_f1": float(rep.get("overall", {}).get("macro_f1", 0.0)),
                "original_unseen_mean_macro_f1": float(rep.get("per_generator_summary", {}).get("macro_f1", {}).get("mean", 0.0)),
                "original_checkpoint_sha256": orig_sha,
            })

    # 3) XLM-R frozen module_bases so s43/s44 reuse the exact s42 GIPS subspace
    xlmr_bases = study_root / "xlmr_large" / "geometry" / "module_bases_r16_uncentered_dir_none.npz"
    if xlmr_bases.is_file():
        dst_bases = staging / "xlmr_large" / "geometry" / xlmr_bases.name
        dst_bases.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(xlmr_bases, dst_bases)

    delta_manifest = {
        "schema_version": 1,
        "study_root": str(study_root),
        "n_runs": len(manifest_records),
        "runs": manifest_records,
    }
    (staging / "DELTA_MANIFEST.json").write_text(
        json.dumps(delta_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    output_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = output_tar.with_name(f"{output_tar.name}.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for p in sorted(staging.rglob("*")):
            tf.add(p, arcname=p.relative_to(staging).as_posix(), recursive=False)
    tmp_tar.replace(output_tar)
    shutil.rmtree(staging, ignore_errors=True)
    return {
        "output_tar": str(output_tar),
        "tar_size_mb": round(output_tar.stat().st_size / (1024 * 1024), 2),
        "n_runs": len(manifest_records),
    }


def _reeval_baselines(
    *,
    delta_root: Path,
    out_study_root: Path,
    plan_path: Path,
    human_splits_dir: Path,
    counterfactual_file: Path,
    hybrid_file: Path,
    device: str,
    parity_rows: List[Dict[str, Any]],
    orig_by_rel: Mapping[str, Dict[str, Any]],
) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seen_models = list(plan["seen_models"])
    unseen_models = list(plan["unseen_models"])
    test_allowed = [*unseen_models, *list(plan.get("cross_version_models", []))]
    allowed_by_split = (
        {"train": seen_models, "dev": seen_models, "test": test_allowed}
        if "dedup" in counterfactual_file.name
        else None
    )

    train_dev_splits, _ = load_split_examples(
        human_splits_dir,
        [counterfactual_file],
        hybrid_files=[hybrid_file],
        evaluate_test=False,
        train_generator_models=seen_models,
        test_generator_models=None,
        allowed_models_by_split=allowed_by_split,
    )
    test_splits, test_manifest = load_split_examples(
        human_splits_dir,
        [counterfactual_file],
        hybrid_files=[hybrid_file],
        evaluate_test=True,
        train_generator_models=seen_models,
        test_generator_models=test_allowed,
        allowed_models_by_split=allowed_by_split,
    )
    train_ex = _stratified_subsample(train_dev_splits["train"], None, 42)
    dev_ex = _stratified_subsample(train_dev_splits["dev"], None, 42)
    test_ex = _stratified_subsample(test_splits["test"], None, 42)
    resolved_dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))

    out_base = out_study_root / "baselines"
    out_base.mkdir(parents=True, exist_ok=True)
    grouped_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for manifest_src in sorted((delta_root / "baselines").glob("*/train_manifest.json")):
        src_dir = manifest_src.parent
        run_id = src_dir.name
        manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
        model_name = str(manifest["model"])
        seed = int(manifest["seed"])
        out_dir = out_base / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        if model_name == "tfidf_svm":
            det = SentenceTfidfSvmDetector(seed=seed)
            det.fit(train_ex, dev_ex)
            samples, pats, ratios = det.predict_samples(test_ex)
            prob_mode = "calibrated_svm"
        else:
            ckpt_src = src_dir / "baseline_ckpt.pt"
            ckpt = torch.load(ckpt_src, map_location="cpu", weights_only=False)
            vocab = SimpleVocab(dict(ckpt["vocab"]))
            arch = str(ckpt.get("arch") or model_name)
            if arch == "textcnn":
                nn_model: torch.nn.Module = SentenceTextCNNDetector(len(vocab)).to(resolved_dev)
            elif arch == "bilstm_crf":
                nn_model = SentenceBiLSTMCRFDetector(len(vocab)).to(resolved_dev)
            else:
                raise ValueError(f"Unsupported baseline arch in ckpt: {arch!r}")
            nn_model.load_state_dict(ckpt["model"])
            samples, pats, ratios = predict_neural_baseline(
                nn_model,
                test_ex,
                vocab,
                batch_size=64,
                device=resolved_dev,
            )
            prob_mode = "crf_marginals"

        shutil.copy2(manifest_src, out_dir / "train_manifest.json")
        report = build_eval_report(
            samples=samples,
            sample_patterns=pats,
            sample_pred_ratios=ratios,
            checkpoint_label=run_id,
            split="test",
            encoder_model=model_name,
            truncated_count=0,
            data_manifest=test_manifest,
            sample_source_ids={ex.passage_id: ex.source_passage_id for ex in test_ex},
            probability_mode=prob_mode,
            total_split_sentences=sum(len(ex.sentences) for ex in test_ex),
        )
        (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "eval_report.md").write_text(render_eval_markdown(report), encoding="utf-8")

        rel_key = f"baselines/{run_id}"
        orig_f1 = orig_by_rel.get(rel_key, {}).get("original_overall_macro_f1")
        new_f1 = float(report["overall"]["macro_f1"])
        diff = abs(new_f1 - float(orig_f1)) if orig_f1 is not None else 0.0
        parity_rows.append({"run": rel_key, "orig_macro_f1": orig_f1, "new_macro_f1": new_f1, "abs_diff": diff})
        LOGGER.info("Baseline %s re-eval: Macro-F1=%.6f (abs_diff=%.6g)", run_id, new_f1, diff)

        ov = report.get("overall", {})
        gs = report.get("per_generator_summary", {})
        hy = report.get("hybrid_segmentation", {}).get("overall", {})
        grouped_rows[model_name].append({
            "seed": seed,
            "unseen_mean_macro_f1": gs.get("macro_f1", {}).get("mean", 0.0),
            "overall_macro_f1": ov.get("macro_f1", 0.0),
            "overall_auroc": ov.get("auroc", 0.0),
            "hybrid_exact_boundary_f1": hy.get("exact_boundary_f1", 0.0),
            "hybrid_slack_boundary_f1": hy.get("slack_boundary_f1", 0.0),
            "hybrid_windowdiff": hy.get("windowdiff", 0.0),
            "hybrid_ai_ratio_g_mae": hy.get("ai_ratio_g_mae", 0.0),
        })

    # Write updated BASELINES_SUMMARY.{json,md}
    summary_groups = []
    md_lines = [
        "# Classical & Deep Learning Baselines Summary",
        "",
        "| Model | Seeds | Unseen Mean F1 | Overall F1 | AUROC | Exact Bnd F1 | Slack Bnd F1 | WindowDiff | AI-Ratio (G) MAE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    metric_keys = (
        "unseen_mean_macro_f1",
        "overall_macro_f1",
        "overall_auroc",
        "hybrid_exact_boundary_f1",
        "hybrid_slack_boundary_f1",
        "hybrid_windowdiff",
        "hybrid_ai_ratio_g_mae",
    )
    for model_name in ("tfidf_svm", "textcnn", "bilstm_crf"):
        rows = grouped_rows.get(model_name, [])
        if not rows:
            continue
        entry: Dict[str, Any] = {"model": model_name, "n_seeds": len(rows), "metrics": {}}
        for mk in metric_keys:
            vals = [float(r[mk]) for r in rows]
            entry["metrics"][mk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        summary_groups.append(entry)

        def _fmt(k: str) -> str:
            it = entry["metrics"][k]
            return f"{it['mean']:.4f} ± {it['std']:.4f}" if it["std"] > 0 else f"{it['mean']:.4f}"

        md_lines.append(
            f"| `{model_name}` | {len(rows)} | {_fmt('unseen_mean_macro_f1')} | {_fmt('overall_macro_f1')} | "
            f"{_fmt('overall_auroc')} | {_fmt('hybrid_exact_boundary_f1')} | {_fmt('hybrid_slack_boundary_f1')} | "
            f"{_fmt('hybrid_windowdiff')} | {_fmt('hybrid_ai_ratio_g_mae')} |"
        )
    (out_base / "BASELINES_SUMMARY.json").write_text(json.dumps({"groups": summary_groups}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_base / "BASELINES_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def reeval_study_from_deltas(
    *,
    delta_root: Path,
    out_study_root: Path,
    plan_path: Path,
    human_splits_dir: Path,
    counterfactual_file: Path,
    hybrid_file: Path,
    prefix_cache_dir: Optional[Path],
    device: str,
    max_abs_diff: float = 5e-4,
) -> Dict[str, Any]:
    """Re-evaluate all baselines + packed PEFT delta checkpoints to emit calibration_and_safety."""
    delta_manifest = json.loads((delta_root / "DELTA_MANIFEST.json").read_text(encoding="utf-8"))
    orig_by_rel = {r["rel_run_dir"]: r for r in delta_manifest["runs"]}
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    unseen_models = list(plan["unseen_models"])
    parity_rows: List[Dict[str, Any]] = []

    # 1) Baselines
    _reeval_baselines(
        delta_root=delta_root,
        out_study_root=out_study_root,
        plan_path=plan_path,
        human_splits_dir=human_splits_dir,
        counterfactual_file=counterfactual_file,
        hybrid_file=hybrid_file,
        device=device,
        parity_rows=parity_rows,
        orig_by_rel=orig_by_rel,
    )

    # 2) PEFT delta checkpoints grouped by (tier, quantization) so test prefix cache is built at most once per group
    peft_runs = [r for r in delta_manifest["runs"] if r["kind"] == "peft"]
    phase_groups = [
        ("xlmr_large", "none", 64, False),
        ("qwen25_3b", "bf16", 32, True),
        ("qwen25_3b", "nf4", 32, True),
    ]
    for tier, quant, eval_bs, clear_cache_before in phase_groups:
        group_runs = [r for r in peft_runs if r["tier"] == tier and r["quantization"] == quant]
        if not group_runs:
            continue
        if clear_cache_before and prefix_cache_dir is not None and prefix_cache_dir.is_dir():
            for child in prefix_cache_dir.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
        for item in group_runs:
            rel_dir = item["rel_run_dir"]
            src_run_dir = delta_root / rel_dir
            out_run_dir = out_study_root / rel_dir
            eval_dir = out_run_dir / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            src_manifest = src_run_dir / "training_manifest.json"
            if src_manifest.is_file():
                shutil.copy2(src_manifest, out_run_dir / "training_manifest.json")

            use_cache = prefix_cache_dir if int(item.get("adapt_backbone_layers", 0)) > 0 else None
            report = evaluate_checkpoint(
                checkpoint_path=src_run_dir / "checkpoint.pt",
                human_splits_dir=human_splits_dir,
                counterfactual_files=[counterfactual_file],
                hybrid_files=[hybrid_file],
                split="test",
                generator_models=unseen_models,
                batch_size=eval_bs,
                device=device,
                drop_truncated_sentences=True,
                amp_mode="auto",
                prefix_cache_dir=use_cache,
            )
            (eval_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (eval_dir / "EVAL_REPORT.md").write_text(render_eval_markdown(report), encoding="utf-8")

            orig_f1 = float(item["original_overall_macro_f1"])
            new_f1 = float(report["overall"]["macro_f1"])
            diff = abs(new_f1 - orig_f1)
            parity_rows.append({"run": rel_dir, "orig_macro_f1": orig_f1, "new_macro_f1": new_f1, "abs_diff": diff})
            LOGGER.info("PEFT %s re-eval: Macro-F1=%.6f (orig=%.6f, diff=%.6g)", rel_dir, new_f1, orig_f1, diff)

    if prefix_cache_dir is not None and prefix_cache_dir.is_dir():
        for child in prefix_cache_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)

    worst_diff = max((float(r["abs_diff"]) for r in parity_rows), default=0.0)
    parity_report = {
        "n_runs_checked": len(parity_rows),
        "max_abs_f1_diff": worst_diff,
        "tolerance": float(max_abs_diff),
        "passed": bool(worst_diff <= max_abs_diff),
        "runs": parity_rows,
    }
    (out_study_root / "REEVAL_PARITY_REPORT.json").write_text(
        json.dumps(parity_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not parity_report["passed"]:
        raise RuntimeError(f"Delta checkpoint re-eval parity failed: max_abs_f1_diff={worst_diff:.6g} > {max_abs_diff}")
    return parity_report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack delta checkpoints & baseline checkpoints locally")
    p_pack.add_argument("--study-root", type=Path, required=True)
    p_pack.add_argument("--output-tar", type=Path, required=True)

    p_eval = sub.add_parser("reeval", help="Re-evaluate baselines & delta checkpoints for calibration_and_safety")
    p_eval.add_argument("--delta-root", type=Path, required=True)
    p_eval.add_argument("--out-study-root", type=Path, required=True)
    p_eval.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    p_eval.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    p_eval.add_argument("--counterfactual-file", type=Path, default=Path("data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl"))
    p_eval.add_argument("--hybrid-file", type=Path, default=Path("data/hybrid_stage2_v4/hybrid_sequences.jsonl"))
    p_eval.add_argument("--prefix-cache-dir", type=Path, default=None)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--max-abs-diff", type=float, default=5e-4)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    if args.cmd == "pack":
        res = pack_study_deltas(study_root=args.study_root, output_tar=args.output_tar)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "reeval":
        res = reeval_study_from_deltas(
            delta_root=args.delta_root,
            out_study_root=args.out_study_root,
            plan_path=args.plan,
            human_splits_dir=args.human_splits_dir,
            counterfactual_file=args.counterfactual_file,
            hybrid_file=args.hybrid_file,
            prefix_cache_dir=args.prefix_cache_dir,
            device=args.device,
            max_abs_diff=args.max_abs_diff,
        )
        print(json.dumps({"max_abs_f1_diff": res["max_abs_f1_diff"], "passed": res["passed"], "n_runs": res["n_runs_checked"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
