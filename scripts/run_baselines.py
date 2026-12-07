#!/usr/bin/env python3
"""Run classical & deep learning baselines (TF-IDF+SVM, TextCNN, BiLSTM-CRF) under Stage 5 metrics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_detector import build_eval_report, render_eval_markdown  # noqa: E402
from src.models.baselines import (  # noqa: E402
    SentenceTfidfSvmDetector,
    predict_neural_baseline,
    train_neural_baseline,
)
from src.training.gips_pipeline import _stratified_subsample, load_split_examples  # noqa: E402

LOGGER = logging.getLogger("run_baselines")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tfidf_svm", "textcnn", "bilstm_crf"],
        choices=["tfidf_svm", "textcnn", "bilstm_crf"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument(
        "--counterfactual-files",
        type=Path,
        nargs="+",
        default=[Path("data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl")],
    )
    parser.add_argument(
        "--hybrid-files",
        type=Path,
        nargs="*",
        default=[Path("data/hybrid_stage2_v4/hybrid_sequences.jsonl")],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--balance-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use inverse-frequency sample weights for TextCNN+CRF and BiLSTM-CRF (default: True)",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    seen_models = list(plan["seen_models"])
    unseen_models = list(plan["unseen_models"])
    test_allowed = [*unseen_models, *list(plan.get("cross_version_models", []))]
    allowed_by_split = (
        {"train": seen_models, "dev": seen_models, "test": test_allowed}
        if any("dedup" in p.name for p in args.counterfactual_files)
        else None
    )

    # Load train/dev strictly from seen_models and test strictly from unseen_models
    train_dev_splits, _ = load_split_examples(
        args.human_splits_dir,
        args.counterfactual_files,
        hybrid_files=args.hybrid_files,
        evaluate_test=False,
        train_generator_models=seen_models,
        test_generator_models=None,
        allowed_models_by_split=allowed_by_split,
    )
    test_splits, test_manifest = load_split_examples(
        args.human_splits_dir,
        args.counterfactual_files,
        hybrid_files=args.hybrid_files,
        evaluate_test=True,
        train_generator_models=seen_models,
        test_generator_models=test_allowed,
        allowed_models_by_split=allowed_by_split,
    )
    sub_seed = int(args.seeds[0]) if args.seeds else 42
    train_ex = _stratified_subsample(train_dev_splits["train"], args.max_train_examples, sub_seed)
    dev_ex = _stratified_subsample(train_dev_splits["dev"], args.max_dev_examples, sub_seed)
    test_ex = _stratified_subsample(test_splits["test"], args.max_test_examples, sub_seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for model_name in args.models:
        for seed in args.seeds:
            run_id = f"{model_name}_s{seed}"
            run_dir = args.output_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            report_path = run_dir / "eval_report.json"

            manifest_path = run_dir / "train_manifest.json"
            existing_valid = False
            if report_path.is_file() and manifest_path.is_file():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    if model_name == "tfidf_svm":
                        existing_valid = bool(report.get("evaluation_protocol_version", 1) >= 2)
                    else:
                        existing_valid = (
                            bool(manifest.get("balance_classes")) == bool(args.balance_classes)
                            and manifest.get("probability_mode") == "crf_marginals"
                            and report.get("probability_mode") == "crf_marginals"
                        )
                except Exception:
                    existing_valid = False

            if existing_valid:
                LOGGER.info("Skipping completed baseline: %s", run_id)
            else:
                LOGGER.info("Running baseline %s (train=%d, dev=%d, test=%d)", run_id, len(train_ex), len(dev_ex), len(test_ex))
                if model_name == "tfidf_svm":
                    det = SentenceTfidfSvmDetector(seed=seed)
                    manifest = det.fit(train_ex, dev_ex)
                    manifest["probability_mode"] = "calibrated_svm"
                    samples, pats, ratios = det.predict_samples(test_ex)
                else:
                    nn_model, vocab, manifest = train_neural_baseline(
                        arch=model_name,
                        train_examples=train_ex,
                        dev_examples=dev_ex,
                        seed=seed,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        patience=args.patience,
                        device=args.device,
                        balance_classes=args.balance_classes,
                    )
                    dev_obj = next(nn_model.parameters()).device
                    samples, pats, ratios = predict_neural_baseline(
                        nn_model,
                        test_ex,
                        vocab,
                        batch_size=args.batch_size,
                        device=dev_obj,
                    )
                    torch.save({"model": nn_model.state_dict(), "vocab": vocab.token_to_id, "arch": model_name}, run_dir / "baseline_ckpt.pt")

                manifest_path.write_text(
                    json.dumps({"model": model_name, "seed": seed, **manifest}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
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
                    probability_mode="calibrated_svm" if model_name == "tfidf_svm" else "crf_marginals",
                    total_split_sentences=sum(len(ex.sentences) for ex in test_ex),
                )
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                (run_dir / "eval_report.md").write_text(render_eval_markdown(report), encoding="utf-8")

            ov = report.get("overall", {})
            gs = report.get("per_generator_summary", {})
            hy = report.get("hybrid_segmentation", {}).get("overall", {})
            grouped_rows[model_name].append({
                "seed": seed,
                "best_dev_macro_f1": manifest.get("best_dev_macro_f1", 0.0),
                "unseen_mean_macro_f1": gs.get("macro_f1", {}).get("mean", 0.0),
                "overall_macro_f1": ov.get("macro_f1", 0.0),
                "overall_auroc": ov.get("auroc", 0.0),
                "hybrid_exact_boundary_f1": hy.get("exact_boundary_f1", 0.0),
                "hybrid_slack_boundary_f1": hy.get("slack_boundary_f1", 0.0),
                "hybrid_windowdiff": hy.get("windowdiff", 0.0),
                "hybrid_ai_ratio_g_mae": hy.get("ai_ratio_g_mae", 0.0),
            })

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
    for model_name in args.models:
        rows = grouped_rows[model_name]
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
    (args.output_dir / "BASELINES_SUMMARY.json").write_text(
        json.dumps({"groups": summary_groups}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "BASELINES_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print((args.output_dir / "BASELINES_SUMMARY.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
