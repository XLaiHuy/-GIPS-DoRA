#!/usr/bin/env python3
"""Aggregate 3-tier Full Study reports (Baselines, XLM-RoBERTa-large, Qwen2.5-3B) into Markdown, LaTeX, and Bootstrap stats."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


PATTERN_ORDER = ("H-P-H", "H-G-H", "H-P-G-H", "H-P", "P-H", "H-G", "G-H")
TIER_ORDER = ("p_light", "p_medium", "p_heavy", "g_independent")


def _confusion_vector(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """Return flattened 3x3 confusion counts for classes {0, 1, 2}."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have identical length ({len(y_true)} != {len(y_pred)})")
    mat = np.zeros((3, 3), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        yi, pi = int(yt), int(yp)
        if 0 <= yi < 3 and 0 <= pi < 3:
            mat[yi, pi] += 1
    return mat.reshape(9)


def _macro_f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """Vectorized 3-class Macro-F1 matching sklearn f1_score(average='macro', zero_division=0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(np.float64)
    support = cm.sum(axis=-1).astype(np.float64)
    pred_cnt = cm.sum(axis=-2).astype(np.float64)
    fp = pred_cnt - tp
    fn = support - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    active = (support + pred_cnt) > 0.0
    n_active = np.maximum(active.sum(axis=-1), 1.0)
    return (f1 * active).sum(axis=-1) / n_active


def _exact_bnd_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Vectorized Exact Boundary F1 from [..., 3] array of (tp, pred, true)."""
    tp = counts[..., 0].astype(np.float64)
    pred = counts[..., 1].astype(np.float64)
    true = counts[..., 2].astype(np.float64)
    denom = pred + true
    return np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 1.0)


def _format_adapter_display(grp: Mapping[str, Any]) -> str:
    mode = str(grp["adapter_mode"])
    if mode != "gips_dora_soft":
        return mode
    tags: List[str] = []
    if grp.get("directional_gips"):
        tags.append("dir")
    elif "directional_gips" in grp:
        tags.append("raw")
    sched = str(grp.get("anchor_schedule") or "constant")
    if sched == "cosine":
        tags.append("cos")
    elif tags:
        tags.append("const")
    return f"{mode} [{'+'.join(tags)}]" if tags else mode


def _verify_shared_doc_keys(
    da: Dict[str, Dict[str, Any]],
    db: Dict[str, Dict[str, Any]],
    shared_docs: Sequence[str],
    seed_val: int,
) -> int:
    total_shared = 0
    for d in shared_docs:
        rec_a = da.get(d)
        rec_b = db.get(d)
        if not rec_a or not rec_b:
            continue
        ka = rec_a.get("keys")
        kb = rec_b.get("keys")
        if ka is not None and kb is not None:
            map_a = {str(k): int(yt) for k, yt in zip(ka, rec_a["y_true"])}
            map_b = {str(k): int(yt) for k, yt in zip(kb, rec_b["y_true"])}
            shared = sorted(set(map_a) & set(map_b))
            if not shared:
                raise ValueError(f"No overlapping sentence keys for seed={seed_val}, doc_id={d!r}")
            if [map_a[k] for k in shared] != [map_b[k] for k in shared]:
                raise ValueError(f"Gold label mismatch across systems for seed={seed_val}, doc_id={d!r}")
            total_shared += len(shared)
    return total_shared


def paired_multiseed_ood_document_bootstrap_pvalue(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    unseen_models: Sequence[str],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Document-cluster paired bootstrap targeting Unseen OOD Mean Macro-F1 across prespecified generators."""
    by_seed_a = {int(r["seed"]): r for r in rows_a}
    by_seed_b = {int(r["seed"]): r for r in rows_b}
    common_seeds = sorted(set(by_seed_a) & set(by_seed_b))
    if not common_seeds:
        raise ValueError("Need at least 1 shared seed for OOD document bootstrap")

    slice_sets_a = [set((by_seed_a[s].get("per_document_slice_stats") or {}).keys()) for s in common_seeds]
    slice_sets_b = [set((by_seed_b[s].get("per_document_slice_stats") or {}).keys()) for s in common_seeds]
    shared_docs = sorted(set.intersection(*slice_sets_a, *slice_sets_b))
    if len(shared_docs) < 2:
        raise ValueError("Need at least 2 shared test documents in per_document_slice_stats")

    gen_list = list(unseen_models)
    if not gen_list:
        gen_list = sorted({
            g
            for s in common_seeds
            for rec in (by_seed_a[s].get("per_document_slice_stats") or {}).values()
            for g in (rec.get("by_generator_cm") or {}).keys()
        })

    cm_h_a_list, cm_h_b_list = [], []
    cm_g_a_list, cm_g_b_list = [], []
    cm_ov_a_list, cm_ov_b_list = [], []
    bnd_a_list, bnd_b_list = [], []
    shared_sentence_counts: List[int] = []

    for s in common_seeds:
        sa = by_seed_a[s].get("per_document_slice_stats") or {}
        sb = by_seed_b[s].get("per_document_slice_stats") or {}
        pred_a = by_seed_a[s].get("per_document_predictions") or {}
        pred_b = by_seed_b[s].get("per_document_predictions") or {}
        if pred_a and pred_b:
            shared_sentence_counts.append(_verify_shared_doc_keys(pred_a, pred_b, shared_docs, s))

        h_a_rows, h_b_rows = [], []
        ov_a_rows, ov_b_rows = [], []
        bnd_a_rows, bnd_b_rows = [], []
        g_a_rows = np.zeros((len(gen_list), len(shared_docs), 3, 3), dtype=np.int64)
        g_b_rows = np.zeros((len(gen_list), len(shared_docs), 3, 3), dtype=np.int64)
        for d_idx, d in enumerate(shared_docs):
            ra, rb = sa[d], sb[d]
            h_a_rows.append(np.asarray(ra["human_non_hybrid_cm"], dtype=np.int64).reshape(3, 3))
            h_b_rows.append(np.asarray(rb["human_non_hybrid_cm"], dtype=np.int64).reshape(3, 3))
            ov_a_rows.append(np.asarray(ra["overall_cm"], dtype=np.int64).reshape(3, 3))
            ov_b_rows.append(np.asarray(rb["overall_cm"], dtype=np.int64).reshape(3, 3))
            bnd_a_rows.append(np.asarray(ra["hybrid_exact_boundary"], dtype=np.int64))
            bnd_b_rows.append(np.asarray(rb["hybrid_exact_boundary"], dtype=np.int64))
            for g_idx, gname in enumerate(gen_list):
                if gname in ra.get("by_generator_cm", {}):
                    g_a_rows[g_idx, d_idx] = np.asarray(ra["by_generator_cm"][gname], dtype=np.int64).reshape(3, 3)
                if gname in rb.get("by_generator_cm", {}):
                    g_b_rows[g_idx, d_idx] = np.asarray(rb["by_generator_cm"][gname], dtype=np.int64).reshape(3, 3)
        cm_h_a_list.append(np.stack(h_a_rows, axis=0))
        cm_h_b_list.append(np.stack(h_b_rows, axis=0))
        cm_ov_a_list.append(np.stack(ov_a_rows, axis=0))
        cm_ov_b_list.append(np.stack(ov_b_rows, axis=0))
        bnd_a_list.append(np.stack(bnd_a_rows, axis=0))
        bnd_b_list.append(np.stack(bnd_b_rows, axis=0))
        cm_g_a_list.append(g_a_rows)
        cm_g_b_list.append(g_b_rows)

    cm_h_a = np.stack(cm_h_a_list, axis=0)  # (S, D, 3, 3)
    cm_h_b = np.stack(cm_h_b_list, axis=0)
    cm_g_a = np.stack(cm_g_a_list, axis=0)  # (S, G, D, 3, 3)
    cm_g_b = np.stack(cm_g_b_list, axis=0)
    cm_ov_a = np.stack(cm_ov_a_list, axis=0)  # (S, D, 3, 3)
    cm_ov_b = np.stack(cm_ov_b_list, axis=0)
    bnd_a = np.stack(bnd_a_list, axis=0)  # (S, D, 3)
    bnd_b = np.stack(bnd_b_list, axis=0)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(shared_docs), size=(int(n_resamples), len(shared_docs)))  # (B, D)

    def _finalize(obs_s_a: np.ndarray, obs_s_b: np.ndarray, boot_a: np.ndarray, boot_b: np.ndarray) -> Dict[str, Any]:
        obs_delta = float((obs_s_a - obs_s_b).mean())
        boot_deltas = boot_a.mean(axis=0) - boot_b.mean(axis=0)
        ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
        centered = boot_deltas - obs_delta
        p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (len(boot_deltas) + 1.0))
        return {
            "delta_mean": obs_delta,
            "ci95_low": float(ci_low),
            "ci95_high": float(ci_high),
            "p_value": min(1.0, p_val),
            "per_seed_deltas": {str(s): float(obs_s_a[i] - obs_s_b[i]) for i, s in enumerate(common_seeds)},
        }

    # 1) Unseen OOD Mean Macro-F1
    obs_ood_comb_a = cm_h_a.sum(axis=1)[:, None, :, :] + cm_g_a.sum(axis=2)  # (S, G, 3, 3)
    obs_ood_comb_b = cm_h_b.sum(axis=1)[:, None, :, :] + cm_g_b.sum(axis=2)
    obs_ood_s_a = _macro_f1_from_cm(obs_ood_comb_a).mean(axis=1)  # (S,)
    obs_ood_s_b = _macro_f1_from_cm(obs_ood_comb_b).mean(axis=1)
    boot_ood_comb_a = cm_h_a[:, idx, :, :].sum(axis=2)[:, None, :, :, :] + cm_g_a[:, :, idx, :, :].sum(axis=3)
    boot_ood_comb_b = cm_h_b[:, idx, :, :].sum(axis=2)[:, None, :, :, :] + cm_g_b[:, :, idx, :, :].sum(axis=3)
    boot_ood_a = _macro_f1_from_cm(boot_ood_comb_a).mean(axis=1)  # (S, B)
    boot_ood_b = _macro_f1_from_cm(boot_ood_comb_b).mean(axis=1)
    ood_stats = _finalize(obs_ood_s_a, obs_ood_s_b, boot_ood_a, boot_ood_b)

    # 2) Overall Macro-F1
    obs_ov_s_a = _macro_f1_from_cm(cm_ov_a.sum(axis=1))
    obs_ov_s_b = _macro_f1_from_cm(cm_ov_b.sum(axis=1))
    boot_ov_a = _macro_f1_from_cm(cm_ov_a[:, idx, :, :].sum(axis=2))
    boot_ov_b = _macro_f1_from_cm(cm_ov_b[:, idx, :, :].sum(axis=2))
    ov_stats = _finalize(obs_ov_s_a, obs_ov_s_b, boot_ov_a, boot_ov_b)

    # 3) Hybrid Exact Boundary F1
    obs_bnd_s_a = _exact_bnd_f1_from_counts(bnd_a.sum(axis=1))
    obs_bnd_s_b = _exact_bnd_f1_from_counts(bnd_b.sum(axis=1))
    boot_bnd_a = _exact_bnd_f1_from_counts(bnd_a[:, idx, :].sum(axis=2))
    boot_bnd_b = _exact_bnd_f1_from_counts(bnd_b[:, idx, :].sum(axis=2))
    bnd_stats = _finalize(obs_bnd_s_a, obs_bnd_s_b, boot_bnd_a, boot_bnd_b)

    return {
        "n_pairs": int(len(shared_docs)),
        "n_seeds": int(len(common_seeds)),
        "shared_sentence_count": int(shared_sentence_counts[0]) if shared_sentence_counts else None,
        "unit": "test_document",
        "ci_interpretation": "document_cluster_bootstrap_conditional_on_observed_seeds",
        "metric": "unseen_ood_mean_macro_f1",
        **ood_stats,
        "secondary_metrics": {
            "overall_macro_f1": ov_stats,
            "hybrid_exact_boundary_f1": bnd_stats,
        },
    }


def paired_multiseed_document_bootstrap_pvalue(
    seed_doc_preds_a: Dict[int, Dict[str, Dict[str, Sequence[int]]]],
    seed_doc_preds_b: Dict[int, Dict[str, Dict[str, Sequence[int]]]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Multi-seed document-level paired bootstrap (Koehn 2004): resample shared test documents and average per-seed Macro-F1."""
    common_seeds = sorted(set(seed_doc_preds_a) & set(seed_doc_preds_b))
    if not common_seeds:
        raise ValueError("Need at least 1 shared seed for multi-seed document bootstrap")
    shared_docs = sorted(
        set.intersection(*(set(seed_doc_preds_a[s]) & set(seed_doc_preds_b[s]) for s in common_seeds))
    )
    if len(shared_docs) < 2:
        raise ValueError("Need at least 2 shared test documents for document-level paired bootstrap")

    cm_a_seeds = []
    cm_b_seeds = []
    for s in common_seeds:
        da = seed_doc_preds_a[s]
        db = seed_doc_preds_b[s]
        rows_a = []
        rows_b = []
        for d in shared_docs:
            rec_a = da[d]
            rec_b = db[d]
            if "keys" in rec_a and "keys" in rec_b:
                ka = [str(k) for k in rec_a["keys"]]
                kb = [str(k) for k in rec_b["keys"]]
                if len(ka) != len(rec_a["y_true"]) or len(ka) != len(rec_a["y_pred"]):
                    raise ValueError(f"System A key/label length mismatch for seed={s}, doc_id={d!r}")
                if len(kb) != len(rec_b["y_true"]) or len(kb) != len(rec_b["y_pred"]):
                    raise ValueError(f"System B key/label length mismatch for seed={s}, doc_id={d!r}")
                map_a = {k: (int(yt), int(yp)) for k, yt, yp in zip(ka, rec_a["y_true"], rec_a["y_pred"])}
                map_b = {k: (int(yt), int(yp)) for k, yt, yp in zip(kb, rec_b["y_true"], rec_b["y_pred"])}
                shared_keys = sorted(set(map_a) & set(map_b))
                if not shared_keys:
                    raise ValueError(f"No overlapping sentence keys between systems for seed={s}, doc_id={d!r}")
                yt_a = [map_a[k][0] for k in shared_keys]
                yp_a = [map_a[k][1] for k in shared_keys]
                yt_b = [map_b[k][0] for k in shared_keys]
                yp_b = [map_b[k][1] for k in shared_keys]
                if yt_a != yt_b:
                    raise ValueError(f"Gold labels mismatch between systems for seed={s}, doc_id={d!r}")
                rows_a.append(_confusion_vector(yt_a, yp_a))
                rows_b.append(_confusion_vector(yt_b, yp_b))
            else:
                yt_a = [int(v) for v in rec_a["y_true"]]
                yt_b = [int(v) for v in rec_b["y_true"]]
                if yt_a != yt_b:
                    raise ValueError(f"Gold labels mismatch between systems for seed={s}, doc_id={d!r}")
                rows_a.append(_confusion_vector(yt_a, rec_a["y_pred"]))
                rows_b.append(_confusion_vector(yt_b, rec_b["y_pred"]))
        cm_a_seeds.append(np.stack(rows_a).reshape(len(shared_docs), 3, 3))
        cm_b_seeds.append(np.stack(rows_b).reshape(len(shared_docs), 3, 3))

    cm_a = np.stack(cm_a_seeds, axis=0)  # (S, D, 3, 3)
    cm_b = np.stack(cm_b_seeds, axis=0)  # (S, D, 3, 3)

    obs_f1_a = float(_macro_f1_from_cm(cm_a.sum(axis=1)).mean())
    obs_f1_b = float(_macro_f1_from_cm(cm_b.sum(axis=1)).mean())
    obs_delta = obs_f1_a - obs_f1_b

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(shared_docs), size=(int(n_resamples), len(shared_docs)))
    boot_cm_a = cm_a[:, idx, :, :].sum(axis=2)  # (S, B, 3, 3)
    boot_cm_b = cm_b[:, idx, :, :].sum(axis=2)  # (S, B, 3, 3)
    boot_deltas = _macro_f1_from_cm(boot_cm_a).mean(axis=0) - _macro_f1_from_cm(boot_cm_b).mean(axis=0)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    centered = boot_deltas - obs_delta
    p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (len(boot_deltas) + 1.0))
    return {
        "n_pairs": int(len(shared_docs)),
        "n_seeds": int(len(common_seeds)),
        "unit": "test_document",
        "delta_mean": float(obs_delta),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": min(1.0, p_val),
    }


def paired_document_bootstrap_pvalue(
    doc_preds_a: Dict[str, Dict[str, Sequence[int]]],
    doc_preds_b: Dict[str, Dict[str, Sequence[int]]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Document-level paired bootstrap test (Koehn 2004): resample test documents with replacement and recompute Macro-F1."""
    return paired_multiseed_document_bootstrap_pvalue(
        {0: doc_preds_a},
        {0: doc_preds_b},
        n_resamples=n_resamples,
        seed=seed,
    )


def paired_bootstrap_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired bootstrap delta (a - b), 95% CI, and two-sided p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays with identical length")
    diffs = a - b
    obs_delta = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return {
            "n_pairs": int(diffs.size),
            "delta_mean": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value": 1.0,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diffs.size, size=(int(n_resamples), diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Centered bootstrap under H0 for two-sided p-value
    centered = boot_means - obs_delta
    p_val = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1.0) / (len(boot_means) + 1.0))
    return {
        "n_pairs": int(diffs.size),
        "delta_mean": obs_delta,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": min(1.0, p_val),
    }


def _short_backbone_name(name: str) -> str:
    if name in {"tfidf_svm", "textcnn", "bilstm_crf"}:
        return {
            "tfidf_svm": "TF-IDF + SVM",
            "textcnn": "TextCNN + CRF",
            "bilstm_crf": "BiLSTM + CRF",
        }[name]
    if "/" in name:
        return name.split("/", 1)[1]
    return name


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _mean_std(vals: Sequence[Optional[float]]) -> Optional[Dict[str, float]]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=0)),
    }


def _fmt_md(stat: Optional[Dict[str, float]], precision: int = 4) -> str:
    if not stat:
        return "—"
    if stat["std"] > 0:
        return f"{stat['mean']:.{precision}f} ± {stat['std']:.{precision}f}"
    return f"{stat['mean']:.{precision}f}"


def _fmt_tex(stat: Optional[Dict[str, float]], precision: int = 4) -> str:
    if not stat:
        return "--"
    if stat["std"] > 0:
        return f"{stat['mean']:.{precision}f} $\\pm$ {stat['std']:.{precision}f}"
    return f"{stat['mean']:.{precision}f}"


def _compute_generator_means(
    per_gen_ood: Dict[str, Dict[str, Any]],
    unseen_models: Sequence[str],
    cross_version_models: Sequence[str],
    fallback_summary_mean: Optional[float],
) -> Tuple[Optional[float], Optional[float], Dict[str, Optional[float]]]:
    if not per_gen_ood:
        return fallback_summary_mean, fallback_summary_mean, {}

    unseen_set = set(unseen_models)
    present_unseen = [g for g in unseen_models if g in per_gen_ood] if unseen_set else sorted(per_gen_ood)
    if not present_unseen:
        # Handle custom/test synthetic generator names cleanly when plan models aren't present
        present_unseen = [g for g in sorted(per_gen_ood) if g not in set(cross_version_models)]

    unseen_vals = [float(per_gen_ood[g]["macro_f1"]) for g in present_unseen if "macro_f1" in per_gen_ood[g]]
    non_qwen_vals = [
        float(per_gen_ood[g]["macro_f1"])
        for g in present_unseen
        if "qwen" not in g.lower() and "macro_f1" in per_gen_ood[g]
    ]
    unseen_mean = float(np.mean(unseen_vals)) if unseen_vals else fallback_summary_mean
    non_qwen_mean = float(np.mean(non_qwen_vals)) if non_qwen_vals else unseen_mean

    cv_scores = {
        cv: (float(per_gen_ood[cv]["macro_f1"]) if cv in per_gen_ood and "macro_f1" in per_gen_ood[cv] else None)
        for cv in cross_version_models
    }
    return unseen_mean, non_qwen_mean, cv_scores


def discover_run_records(
    *,
    study_root: Path,
    unseen_models: Sequence[str],
    cross_version_models: Sequence[str],
    extra_run_dirs: Sequence[Path] = (),
) -> List[Dict[str, Any]]:
    """Discover completed baseline and PEFT eval_report.json files across the Full Study directory."""
    records: List[Dict[str, Any]] = []
    seen_paths: set[Path] = set()

    def _add_baseline(eval_path: Path) -> None:
        resolved = eval_path.resolve()
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        run_dir = eval_path.parent
        manifest_path = run_dir / "train_manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(eval_path.read_text(encoding="utf-8"))
        model_name = str(manifest.get("model") or report.get("encoder_model") or run_dir.name)
        seed = int(manifest.get("seed", 42))
        ov = report.get("overall", {})
        gs = report.get("per_generator_summary", {})
        hyb = report.get("hybrid_segmentation", {})
        hyb_ov = hyb.get("overall", {})
        per_gen = report.get("per_generator_ood", {})
        unseen_mean, non_qwen_mean, cv_scores = _compute_generator_means(
            per_gen, unseen_models, cross_version_models, gs.get("macro_f1", {}).get("mean")
        )
        tier_label = "Tier 1 (Classical)" if model_name == "tfidf_svm" else "Tier 2 (Deep Baseline)"
        records.append({
            "source_path": str(eval_path),
            "tier_label": tier_label,
            "backbone": model_name,
            "adapter_mode": "supervised",
            "quantization": "fp32",
            "gips_reg_lambda": 0.0,
            "center_gips": False,
            "directional_gips": False,
            "anchor_schedule": "constant",
            "adapt_backbone_layers": 0,
            "seed": seed,
            "unseen_mean_macro_f1": unseen_mean,
            "non_qwen_unseen_mean_macro_f1": non_qwen_mean,
            "matched_support_unseen_mean_macro_f1": report.get("per_generator_matched_summary", {}).get("macro_f1", {}).get("mean"),
            "overall_macro_f1": ov.get("macro_f1"),
            "overall_auroc": ov.get("auroc"),
            "hybrid_exact_boundary_f1": hyb_ov.get("exact_boundary_f1"),
            "hybrid_slack_boundary_f1": hyb_ov.get("slack_boundary_f1"),
            "hybrid_windowdiff": hyb_ov.get("windowdiff"),
            "hybrid_ai_ratio_g_mae": hyb_ov.get("ai_ratio_g_mae"),
            "per_generator_ood": per_gen,
            "per_document_predictions": report.get("per_document_predictions", {}),
            "per_document_slice_stats": report.get("per_document_slice_stats", {}),
            "sentence_coverage": report.get("sentence_coverage", {}),
            "missing_unseen_models": [m for m in unseen_models if m not in per_gen],
            "cross_version_macro_f1": cv_scores,
            "hybrid_by_pattern": hyb.get("by_pattern", {}),
            "per_intervention_tier": report.get("per_intervention_tier", {}),
            "calibration_and_safety": report.get("calibration_and_safety", {}),
        })

    def _add_peft(eval_path: Path) -> None:
        resolved = eval_path.resolve()
        if resolved in seen_paths:
            return
        try:
            rel_parts = eval_path.resolve().relative_to(study_root.resolve()).parts
            if rel_parts and rel_parts[0].startswith("archive_"):
                return
        except ValueError:
            pass
        seen_paths.add(resolved)
        run_dir = eval_path.parent.parent
        manifest_path = run_dir / "training_manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(eval_path.read_text(encoding="utf-8"))
        cfg = manifest.get("config", {})
        mode_str = str(cfg.get("adapter_mode", ""))
        reg_lam = float(cfg.get("gips_reg_lambda", 0.0)) if mode_str == "gips_dora_soft" else 0.0
        quant_str = str(cfg.get("quantization", "none"))
        backbone = str(cfg.get("encoder_model") or report.get("encoder_model") or "")
        seed = int(cfg.get("seed", 42))
        ov = report.get("overall", {})
        gs = report.get("per_generator_summary", {})
        hyb = report.get("hybrid_segmentation", {})
        hyb_ov = hyb.get("overall", {})
        per_gen = report.get("per_generator_ood", {})
        unseen_mean, non_qwen_mean, cv_scores = _compute_generator_means(
            per_gen, unseen_models, cross_version_models, gs.get("macro_f1", {}).get("mean")
        )
        tier_label = "Tier 3 (Decoder LLM)" if "qwen" in backbone.lower() else "Tier 3 (PEFT Encoder)"
        records.append({
            "source_path": str(eval_path),
            "tier_label": tier_label,
            "backbone": backbone,
            "adapter_mode": mode_str,
            "quantization": quant_str,
            "gips_reg_lambda": reg_lam,
            "center_gips": bool(cfg.get("center_gips", False)),
            "directional_gips": bool(cfg.get("directional_gips", False)),
            "anchor_schedule": str(cfg.get("anchor_schedule", "constant")),
            "adapt_backbone_layers": int(cfg.get("adapt_backbone_layers", 0)),
            "seed": seed,
            "unseen_mean_macro_f1": unseen_mean,
            "non_qwen_unseen_mean_macro_f1": non_qwen_mean,
            "matched_support_unseen_mean_macro_f1": report.get("per_generator_matched_summary", {}).get("macro_f1", {}).get("mean"),
            "overall_macro_f1": ov.get("macro_f1"),
            "overall_auroc": ov.get("auroc"),
            "hybrid_exact_boundary_f1": hyb_ov.get("exact_boundary_f1"),
            "hybrid_slack_boundary_f1": hyb_ov.get("slack_boundary_f1"),
            "hybrid_windowdiff": hyb_ov.get("windowdiff"),
            "hybrid_ai_ratio_g_mae": hyb_ov.get("ai_ratio_g_mae"),
            "per_generator_ood": per_gen,
            "per_document_predictions": report.get("per_document_predictions", {}),
            "per_document_slice_stats": report.get("per_document_slice_stats", {}),
            "sentence_coverage": report.get("sentence_coverage", {}),
            "missing_unseen_models": [m for m in unseen_models if m not in per_gen],
            "cross_version_macro_f1": cv_scores,
            "hybrid_by_pattern": hyb.get("by_pattern", {}),
            "per_intervention_tier": report.get("per_intervention_tier", {}),
            "calibration_and_safety": report.get("calibration_and_safety", {}),
        })

    for p in sorted((study_root / "baselines").glob("*/eval_report.json")):
        _add_baseline(p)
    for p in sorted(study_root.glob("*/runs/*/eval/eval_report.json")):
        _add_peft(p)
    for extra in extra_run_dirs:
        for p in sorted(extra.glob("*/eval_report.json")):
            _add_baseline(p)
        for p in sorted(extra.glob("runs/*/eval/eval_report.json")):
            _add_peft(p)

    return records


def _aggregate_calibration_safety(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cals = [r["calibration_and_safety"] for r in rows if r.get("calibration_and_safety")]
    if not cals:
        return {}

    def _collect_scalar(fn) -> Optional[Dict[str, float]]:
        vals = []
        for c in cals:
            try:
                v = fn(c)
                if v is not None:
                    vals.append(float(v))
            except (KeyError, TypeError, ValueError):
                pass
        return _mean_std(vals)

    out: Dict[str, Any] = {
        "n_reports": len(cals),
        "multiclass_ece_15bin": _collect_scalar(lambda c: c["multiclass_ece_15bin"]),
        "viterbi_ece_15bin": _collect_scalar(lambda c: c.get("viterbi_ece_15bin")),
        "multiclass_brier": _collect_scalar(lambda c: c["multiclass_brier"]),
        "binary_ai_ece_15bin": _collect_scalar(lambda c: c["binary_ai_ece_15bin"]),
        "binary_ai_brier": _collect_scalar(lambda c: c["binary_ai_brier"]),
        "tpr_at_1pct_fpr": _collect_scalar(lambda c: c["low_fpr_operating_points"]["fpr_1pct"]["overall_ai_tpr"]),
        "actual_fpr_at_1pct": _collect_scalar(lambda c: c["low_fpr_operating_points"]["fpr_1pct"]["actual_human_fpr"]),
        "tpr_at_5pct_fpr": _collect_scalar(lambda c: c["low_fpr_operating_points"]["fpr_5pct"]["overall_ai_tpr"]),
        "actual_fpr_at_5pct": _collect_scalar(lambda c: c["low_fpr_operating_points"]["fpr_5pct"]["actual_human_fpr"]),
    }

    cov_map: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for c in cals:
        for row in c.get("selective_abstention") or []:
            cov_map[round(float(row["target_coverage"]), 4)].append(row)
    abst_curve: List[Dict[str, Any]] = []
    for cov in sorted(cov_map.keys(), reverse=True):
        items = cov_map[cov]
        abst_curve.append({
            "target_coverage": float(cov),
            "macro_f1": _mean_std([it.get("macro_f1") for it in items]),
            "accuracy": _mean_std([it.get("accuracy") for it in items]),
            "human_false_accusation_rate": _mean_std([it.get("human_false_accusation_rate") for it in items]),
        })
        if abs(cov - 0.90) < 1e-3:
            out["f1_at_90pct_cov"] = abst_curve[-1]["macro_f1"]
            out["human_far_at_90pct_cov"] = abst_curve[-1]["human_false_accusation_rate"]
        elif abs(cov - 0.80) < 1e-3:
            out["f1_at_80pct_cov"] = abst_curve[-1]["macro_f1"]
            out["human_far_at_80pct_cov"] = abst_curve[-1]["human_false_accusation_rate"]
    out["selective_abstention_curve"] = abst_curve

    # Mean reliability bins for binary AI probability
    bin_count = max((len(c.get("reliability_bins_binary_ai") or []) for c in cals), default=0)
    if bin_count > 0:
        rel_bins: List[Dict[str, Any]] = []
        for b in range(bin_count):
            b_rows = [c["reliability_bins_binary_ai"][b] for c in cals if len(c.get("reliability_bins_binary_ai") or []) > b]
            rel_bins.append({
                "bin_idx": b,
                "low": float(b_rows[0]["low"]),
                "high": float(b_rows[0]["high"]),
                "count_mean": float(np.mean([r["count"] for r in b_rows])),
                "mean_pred_ai": float(np.mean([r["mean_pred_ai"] for r in b_rows])),
                "empirical_ai_rate": float(np.mean([r["empirical_ai_rate"] for r in b_rows])),
            })
        out["reliability_bins_binary_ai"] = rel_bins

    # By unseen generator TPR @ 1% / 5% Human FPR
    for fp_key in ("fpr_1pct", "fpr_5pct"):
        gens = sorted({g for c in cals for g in ((c.get("low_fpr_operating_points") or {}).get(fp_key) or {}).get("by_generator_tpr", {}).keys()})
        out[f"{fp_key}_by_generator"] = {
            g: _collect_scalar(lambda c, gk=g, fk=fp_key: c["low_fpr_operating_points"][fk]["by_generator_tpr"][gk])
            for g in gens
        }
        tiers = [t for t in TIER_ORDER if any(t in ((c.get("low_fpr_operating_points") or {}).get(fp_key) or {}).get("by_tier_tpr", {}) for c in cals)]
        out[f"{fp_key}_by_tier"] = {
            t: _collect_scalar(lambda c, tk=t, fk=fp_key: c["low_fpr_operating_points"][fk]["by_tier_tpr"][tk])
            for t in tiers
        }
    return out


def _render_calibration_markdown(payload: Dict[str, Any]) -> str:
    cal_groups = [g for g in payload["groups"] if g.get("calibration_safety")]
    if not cal_groups:
        return ""
    lines = [
        "# GIPS-DoRA Calibration, Low-FPR Operating Points & Selective Abstention",
        "",
        "| Tier | Model | Adapter | Quant | $\\lambda$ | Seeds | 3-Cls ECE ↓ | 3-Cls Brier ↓ | Bin AI ECE ↓ | TPR@1% FPR ↑ | TPR@5% FPR ↑ | F1@90% Cov ↑ | Human FAR@90% ↓ | F1@80% Cov ↑ |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for grp in cal_groups:
        cs = grp["calibration_safety"]
        lam = f"{grp['gips_reg_lambda']:g}" if grp["adapter_mode"] == "gips_dora_soft" else "—"
        lines.append(
            f"| {grp['tier_label']} | `{grp['short_backbone']}` | `{_format_adapter_display(grp)}` | `{grp['quantization']}` | {lam} | {grp['n_seeds']} | "
            f"{_fmt_md(cs.get('multiclass_ece_15bin'))} | {_fmt_md(cs.get('multiclass_brier'))} | "
            f"{_fmt_md(cs.get('binary_ai_ece_15bin'))} | {_fmt_md(cs.get('tpr_at_1pct_fpr'))} | "
            f"{_fmt_md(cs.get('tpr_at_5pct_fpr'))} | {_fmt_md(cs.get('f1_at_90pct_cov'))} | "
            f"{_fmt_md(cs.get('human_far_at_90pct_cov'))} | {_fmt_md(cs.get('f1_at_80pct_cov'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_calibration_latex(payload: Dict[str, Any]) -> str:
    cal_groups = [g for g in payload["groups"] if g.get("calibration_safety")]
    if not cal_groups:
        return ""
    lines = [
        "% Auto-generated by scripts/aggregate_full_study_paper.py (requires \\usepackage{booktabs,graphicx})",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Probability calibration (15-bin ECE, Brier Score), Low-FPR academic safety operating points (TPR at $\\le 1\\%$ and $\\le 5\\%$ non-hybrid Human FPR), and selective abstention (Macro-F1 and Human False Accusation Rate at $90\\%$ and $80\\%$ coverage).}",
        "\\label{tab:calibration_and_safety}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllccccccccc}",
        "\\toprule",
        "Model & Adapter & Quant & ECE$\\downarrow$ & Brier$\\downarrow$ & Bin-ECE$\\downarrow$ & TPR@1\\%FPR$\\uparrow$ & TPR@5\\%FPR$\\uparrow$ & F1@90\\%$\\uparrow$ & FAR@90\\%$\\downarrow$ & F1@80\\%$\\uparrow$ & FAR@80\\%$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for grp in cal_groups:
        cs = grp["calibration_safety"]
        lam = f" ($\\lambda={grp['gips_reg_lambda']:g}$)" if grp["adapter_mode"] == "gips_dora_soft" else ""
        row = [
            _latex_escape(grp["short_backbone"]),
            _latex_escape(_format_adapter_display(grp)) + lam,
            _latex_escape(grp["quantization"]),
            _fmt_tex(cs.get("multiclass_ece_15bin")),
            _fmt_tex(cs.get("multiclass_brier")),
            _fmt_tex(cs.get("binary_ai_ece_15bin")),
            _fmt_tex(cs.get("tpr_at_1pct_fpr")),
            _fmt_tex(cs.get("tpr_at_5pct_fpr")),
            _fmt_tex(cs.get("f1_at_90pct_cov")),
            _fmt_tex(cs.get("human_far_at_90pct_cov")),
            _fmt_tex(cs.get("f1_at_80pct_cov")),
            _fmt_tex(cs.get("human_far_at_80pct_cov")),
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)




def aggregate_study(
    *,
    study_root: Path,
    plan_path: Path,
    output_dir: Optional[Path] = None,
    bootstrap_resamples: int = 10000,
    seed: int = 42,
    extra_run_dirs: Sequence[Path] = (),
    require_document_bootstrap: bool = False,
) -> Dict[str, Any]:
    """Aggregate all Full Study runs into Markdown, LaTeX, and paired bootstrap JSON stats."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    unseen_models: List[str] = list(plan.get("unseen_models", []))
    cross_version_models: List[str] = list(plan.get("cross_version_models", []))

    runs = discover_run_records(
        study_root=study_root,
        unseen_models=unseen_models,
        cross_version_models=cross_version_models,
        extra_run_dirs=extra_run_dirs,
    )

    # Group by config (including directional_gips and anchor_schedule so orthogonal ablations stay distinct)
    grouped: Dict[Tuple[str, str, str, str, float, bool, bool, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        key = (
            r["tier_label"],
            r["backbone"],
            r["adapter_mode"],
            r["quantization"],
            float(r["gips_reg_lambda"]),
            bool(r["center_gips"]),
            bool(r.get("directional_gips", False)),
            str(r.get("anchor_schedule", "constant")),
        )
        grouped[key].append(r)

    # Reject duplicate (config_key, seed) records cleanly before bootstrapping (F12)
    for key, rows in grouped.items():
        seen_seeds: dict[int, str] = {}
        for row in rows:
            s_val = int(row["seed"])
            if s_val in seen_seeds:
                raise ValueError(
                    f"Duplicate seed={s_val} for config {key}: {seen_seeds[s_val]} vs {row['source_path']}"
                )
            seen_seeds[s_val] = str(row["source_path"])

    tier_rank = {
        "Tier 1 (Classical)": 0,
        "Tier 2 (Deep Baseline)": 1,
        "Tier 3 (PEFT Encoder)": 2,
        "Tier 3 (Decoder LLM)": 3,
    }
    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (tier_rank.get(k[0], 9), k[1], k[3], k[2], k[4], k[5], k[6], k[7]),
    )

    metric_fields = (
        "unseen_mean_macro_f1",
        "non_qwen_unseen_mean_macro_f1",
        "matched_support_unseen_mean_macro_f1",
        "overall_macro_f1",
        "overall_auroc",
        "hybrid_exact_boundary_f1",
        "hybrid_slack_boundary_f1",
        "hybrid_windowdiff",
        "hybrid_ai_ratio_g_mae",
    )

    table1_groups: List[Dict[str, Any]] = []
    all_gen_names: List[str] = list(unseen_models)
    if not all_gen_names and runs:
        all_gen_names = sorted({g for r in runs for g in r["per_generator_ood"].keys()})
    for cv in cross_version_models:
        if any(cv in r["per_generator_ood"] for r in runs) and cv not in all_gen_names:
            all_gen_names.append(cv)

    for key in ordered_keys:
        rows = grouped[key]
        tier_label, backbone, adapter_mode, quant, reg_lam, center, directional_gips, anchor_schedule = key
        metrics = {mf: _mean_std([r.get(mf) for r in rows]) for mf in metric_fields}

        per_gen_stats: Dict[str, Any] = {}
        for g in all_gen_names:
            vals = [
                r["per_generator_ood"][g].get("macro_f1")
                for r in rows
                if g in r["per_generator_ood"]
            ]
            st = _mean_std(vals)
            if st is not None:
                per_gen_stats[g] = st

        pattern_stats: Dict[str, Any] = {}
        extra_patterns = sorted({
            pat
            for r in rows
            for pat in r["hybrid_by_pattern"].keys()
            if pat not in PATTERN_ORDER
        })
        for pat in [*PATTERN_ORDER, *extra_patterns]:
            ex_vals = [r["hybrid_by_pattern"][pat].get("exact_boundary_f1") for r in rows if pat in r["hybrid_by_pattern"]]
            sl_vals = [r["hybrid_by_pattern"][pat].get("slack_boundary_f1") for r in rows if pat in r["hybrid_by_pattern"]]
            wd_vals = [r["hybrid_by_pattern"][pat].get("windowdiff") for r in rows if pat in r["hybrid_by_pattern"]]
            if ex_vals:
                pattern_stats[pat] = {
                    "exact_boundary_f1": _mean_std(ex_vals),
                    "slack_boundary_f1": _mean_std(sl_vals),
                    "windowdiff": _mean_std(wd_vals),
                }
        if extra_patterns:
            other_ex: List[Optional[float]] = []
            other_sl: List[Optional[float]] = []
            other_wd: List[Optional[float]] = []
            for r in rows:
                present = [(pat, r["hybrid_by_pattern"][pat]) for pat in extra_patterns if pat in r["hybrid_by_pattern"]]
                if not present:
                    continue
                weights = [max(1, int(info.get("sequence_count", 1))) for _, info in present]
                w_tot = float(sum(weights))
                if any(info.get("exact_boundary_f1") is not None for _, info in present):
                    other_ex.append(sum(float(info["exact_boundary_f1"]) * w for (_, info), w in zip(present, weights) if info.get("exact_boundary_f1") is not None) / w_tot)
                if any(info.get("slack_boundary_f1") is not None for _, info in present):
                    other_sl.append(sum(float(info["slack_boundary_f1"]) * w for (_, info), w in zip(present, weights) if info.get("slack_boundary_f1") is not None) / w_tot)
                if any(info.get("windowdiff") is not None for _, info in present):
                    other_wd.append(sum(float(info["windowdiff"]) * w for (_, info), w in zip(present, weights) if info.get("windowdiff") is not None) / w_tot)
            if other_ex:
                pattern_stats["Other"] = {
                    "exact_boundary_f1": _mean_std(other_ex),
                    "slack_boundary_f1": _mean_std(other_sl),
                    "windowdiff": _mean_std(other_wd),
                    "patterns": extra_patterns,
                }

        tier_stats: Dict[str, Any] = {}
        for t in TIER_ORDER:
            rec_vals = [
                r["per_intervention_tier"][t].get("target_class_recall")
                for r in rows
                if t in r["per_intervention_tier"]
            ]
            if rec_vals:
                tier_stats[t] = _mean_std(rec_vals)

        cal_safety = _aggregate_calibration_safety(rows)

        table1_groups.append({
            "tier_label": tier_label,
            "backbone": backbone,
            "short_backbone": _short_backbone_name(backbone),
            "adapter_mode": adapter_mode,
            "quantization": quant,
            "gips_reg_lambda": reg_lam,
            "center_gips": center,
            "directional_gips": directional_gips,
            "anchor_schedule": anchor_schedule,
            "n_seeds": len(rows),
            "seeds": sorted(r["seed"] for r in rows),
            "metrics": metrics,
            "per_generator": per_gen_stats,
            "hybrid_patterns": pattern_stats,
            "intervention_tiers": tier_stats,
            "calibration_safety": cal_safety,
        })

    # Paired bootstrap comparisons
    bootstrap_comparisons: List[Dict[str, Any]] = []

    def _matched_generator_vectors(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
        by_seed_a = {r["seed"]: r for r in rows_a}
        by_seed_b = {r["seed"]: r for r in rows_b}
        common_seeds = sorted(set(by_seed_a) & set(by_seed_b))
        vec_a: List[float] = []
        vec_b: List[float] = []
        for s in common_seeds:
            ga = by_seed_a[s]["per_generator_ood"]
            gb = by_seed_b[s]["per_generator_ood"]
            for g in sorted(set(ga) & set(gb)):
                if "macro_f1" in ga[g] and "macro_f1" in gb[g]:
                    vec_a.append(float(ga[g]["macro_f1"]))
                    vec_b.append(float(gb[g]["macro_f1"]))
        return vec_a, vec_b

    def _seed_document_predictions(
        rows_a: List[Dict[str, Any]],
        rows_b: List[Dict[str, Any]],
    ) -> Optional[Tuple[Dict[int, Dict[str, Dict[str, Sequence[int]]]], Dict[int, Dict[str, Dict[str, Sequence[int]]]]]]:
        by_seed_a = {r["seed"]: r for r in rows_a}
        by_seed_b = {r["seed"]: r for r in rows_b}
        common_seeds = sorted(set(by_seed_a) & set(by_seed_b))
        seed_docs_a: Dict[int, Dict[str, Dict[str, Sequence[int]]]] = {}
        seed_docs_b: Dict[int, Dict[str, Dict[str, Sequence[int]]]] = {}
        for s in common_seeds:
            da = by_seed_a[s].get("per_document_predictions") or {}
            db = by_seed_b[s].get("per_document_predictions") or {}
            if len(set(da) & set(db)) >= 2:
                seed_docs_a[int(s)] = da
                seed_docs_b[int(s)] = db
        if not seed_docs_a:
            return None
        shared_docs = set.intersection(*(set(seed_docs_a[s]) & set(seed_docs_b[s]) for s in seed_docs_a))
        if len(shared_docs) >= 2:
            return seed_docs_a, seed_docs_b
        return None

    def _has_ood_slice_stats(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> bool:
        by_seed_a = {r["seed"]: r for r in rows_a}
        by_seed_b = {r["seed"]: r for r in rows_b}
        common_seeds = sorted(set(by_seed_a) & set(by_seed_b))
        if not common_seeds:
            return False
        for s in common_seeds:
            if not (by_seed_a[s].get("per_document_slice_stats") and by_seed_b[s].get("per_document_slice_stats")):
                return False
        return True

    def _run_pair_contrast(gk: tuple, dk: tuple) -> Dict[str, Any] | None:
        if gk[2] == "gips_dora_soft":
            t_label = f"{_short_backbone_name(gk[1])} [{gk[2]}, {gk[3]}, lam={gk[4]:g}, dir={gk[6]}, {gk[7]}]"
        else:
            t_label = f"{_short_backbone_name(gk[1])} [{gk[2]}, {gk[3]}, dir={gk[6]}]"
        c_label = f"{_short_backbone_name(dk[1])} [{dk[2]}, {dk[3]}]"
        if _has_ood_slice_stats(grouped[gk], grouped[dk]):
            stats = paired_multiseed_ood_document_bootstrap_pvalue(
                grouped[gk], grouped[dk], unseen_models, n_resamples=bootstrap_resamples, seed=seed
            )
            return {"treatment": t_label, "comparator": c_label, **stats}
        if require_document_bootstrap:
            raise RuntimeError(
                f"Confirmatory paired comparison ({t_label} vs {c_label}) lacks per_document_slice_stats"
            )
        doc_pair = _seed_document_predictions(grouped[gk], grouped[dk])
        if doc_pair is not None:
            stats = paired_multiseed_document_bootstrap_pvalue(
                doc_pair[0], doc_pair[1], n_resamples=bootstrap_resamples, seed=seed
            )
            return {"treatment": t_label, "comparator": c_label, "metric": "mean_seed_document_macro_f1", **stats}
        va, vb = _matched_generator_vectors(grouped[gk], grouped[dk])
        if len(va) >= 2:
            stats = paired_bootstrap_pvalue(va, vb, n_resamples=bootstrap_resamples, seed=seed)
            return {
                "treatment": t_label,
                "comparator": c_label,
                "metric": "per_generator_macro_f1_cell_fallback",
                "unit": "seed_x_generator_cell",
                **stats,
            }
        return None

    all_gips_candidate_keys = [
        k for k in ordered_keys if (k[2] == "gips_dora") or (k[2] == "gips_dora_soft" and k[4] > 0)
    ]
    multiseed_gips_keys = [k for k in all_gips_candidate_keys if len(grouped[k]) >= 2]
    confirmatory_gips_keys = multiseed_gips_keys if multiseed_gips_keys else all_gips_candidate_keys
    baseline_keys = [k for k in ordered_keys if k[0] in {"Tier 1 (Classical)", "Tier 2 (Deep Baseline)"}]
    confirmatory_baseline_keys = (
        [k for k in baseline_keys if len(grouped[k]) >= 2]
        if multiseed_gips_keys and any(len(grouped[k]) >= 2 for k in baseline_keys)
        else baseline_keys
    )

    for gk in confirmatory_gips_keys:
        same_peft_comparators = [
            k for k in ordered_keys
            if k[1] == gk[1] and k[3] == gk[3] and k[2] in {"dora", "lora"}
            and (len(grouped[k]) >= 2 or len(grouped[gk]) == 1)
        ]
        if not same_peft_comparators:
            same_peft_comparators = [
                k for k in ordered_keys
                if k[1] == gk[1] and k[3] == gk[3] and k[2] in {"dora", "lora"}
            ]
        for dk in same_peft_comparators + confirmatory_baseline_keys:
            res = _run_pair_contrast(gk, dk)
            if res is not None:
                bootstrap_comparisons.append(res)

    # Exploratory single-seed contrasts (e.g. NF4 vs BF16 on same seed 42, clearly separated from confirmatory tests)
    exploratory_contrasts: List[Dict[str, Any]] = []
    nf4_soft_keys = [k for k in ordered_keys if k[2] == "gips_dora_soft" and k[3] == "nf4" and k[4] > 0]
    for nk in nf4_soft_keys:
        bf16_matches = [
            k for k in ordered_keys
            if k[1] == nk[1] and k[2] == "gips_dora_soft" and k[3] == "bf16" and k[4] == nk[4] and k[6] == nk[6] and k[7] == nk[7]
        ]
        bf16_dora = [
            k for k in ordered_keys
            if k[1] == nk[1] and k[2] == "dora" and k[3] == "bf16"
        ]
        for bk in bf16_matches + bf16_dora:
            if _has_ood_slice_stats(grouped[nk], grouped[bk]):
                st = paired_multiseed_ood_document_bootstrap_pvalue(
                    grouped[nk], grouped[bk], unseen_models, n_resamples=bootstrap_resamples, seed=seed
                )
                exploratory_contrasts.append({
                    "treatment": f"{_short_backbone_name(nk[1])} [{nk[2]}, {nk[3]}, lam={nk[4]:g}, s42]",
                    "comparator": f"{_short_backbone_name(bk[1])} [{bk[2]}, {bk[3]}, s42]",
                    "exploratory": True,
                    **st,
                })

    missing_warnings = [
        f"{r['backbone']}/{r['adapter_mode']}/s{r['seed']} missing unseen models: {r['missing_unseen_models']}"
        for r in runs
        if r.get("missing_unseen_models")
    ]

    out_dir = output_dir or study_root
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "study_root": str(study_root),
        "n_discovered_runs": len(runs),
        "bootstrap_resamples": int(bootstrap_resamples),
        "warnings": missing_warnings,
        "groups": table1_groups,
        "paired_bootstrap": bootstrap_comparisons,
        "exploratory_contrasts": exploratory_contrasts,
    }
    (out_dir / "PAPER_FINAL_STATS.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md = _render_markdown(payload, unseen_models, cross_version_models)
    (out_dir / "PAPER_FINAL_TABLES.md").write_text(md, encoding="utf-8")

    tex = _render_latex(payload, unseen_models, cross_version_models)
    (out_dir / "PAPER_FINAL_TABLES.tex").write_text(tex, encoding="utf-8")

    cal_md = _render_calibration_markdown(payload)
    if cal_md:
        (out_dir / "CALIBRATION_AND_SAFETY_TABLES.md").write_text(cal_md, encoding="utf-8")
    cal_tex = _render_calibration_latex(payload)
    if cal_tex:
        (out_dir / "CALIBRATION_AND_SAFETY_TABLES.tex").write_text(cal_tex, encoding="utf-8")
    return payload


def _render_markdown(
    payload: Dict[str, Any],
    unseen_models: Sequence[str],
    cross_version_models: Sequence[str],
) -> str:
    lines = [
        "# GIPS-DoRA Full Study — Paper-Ready Results",
        "",
        f"- **Generated At:** `{payload['generated_at']}`",
        f"- **Completed Runs:** `{payload['n_discovered_runs']}`",
        "",
        "## Table 1: 3-Tier Model Progression (Unseen OOD + Hybrid Segmentation)",
        "",
        "| Tier | Model | Adapter | Quant | $\\lambda$ | Seeds | Unseen Mean F1 | Non-Qwen Unseen F1 | Matched Mean F1 | Overall F1 | AUROC | Exact Bnd F1 | Slack Bnd F1 | WindowDiff | AI-Ratio (G) MAE |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for grp in payload["groups"]:
        m = grp["metrics"]
        lam = f"{grp['gips_reg_lambda']:g}" if grp["adapter_mode"] == "gips_dora_soft" else "—"
        lines.append(
            f"| {grp['tier_label']} | `{grp['short_backbone']}` | `{_format_adapter_display(grp)}` | "
            f"`{grp['quantization']}` | {lam} | {grp['n_seeds']} | "
            f"{_fmt_md(m.get('unseen_mean_macro_f1'))} | {_fmt_md(m.get('non_qwen_unseen_mean_macro_f1'))} | "
            f"{_fmt_md(m.get('matched_support_unseen_mean_macro_f1'))} | "
            f"{_fmt_md(m.get('overall_macro_f1'))} | {_fmt_md(m.get('overall_auroc'))} | "
            f"{_fmt_md(m.get('hybrid_exact_boundary_f1'))} | {_fmt_md(m.get('hybrid_slack_boundary_f1'))} | "
            f"{_fmt_md(m.get('hybrid_windowdiff'))} | {_fmt_md(m.get('hybrid_ai_ratio_g_mae'))} |"
        )

    # Table 2: Per-generator OOD
    gen_cols = list(unseen_models) + [cv for cv in cross_version_models if cv not in unseen_models]
    if not gen_cols and payload["groups"]:
        gen_cols = sorted({g for grp in payload["groups"] for g in grp["per_generator"].keys()})
    if gen_cols:
        header = ["Model (Config)"] + [_short_backbone_name(g) for g in gen_cols] + ["Unseen Mean", "Non-Qwen Mean", "Matched Mean"]
        lines.extend([
            "",
            "## Table 2: Per-Generator Unseen OOD & Cross-Version Macro-F1",
            "",
            "| " + " | ".join(header) + " |",
            "| :--- | " + " | ".join([":---:"] * (len(header) - 1)) + " |",
        ])
        for grp in payload["groups"]:
            lam = f" λ={grp['gips_reg_lambda']:g}" if grp["adapter_mode"] == "gips_dora_soft" else ""
            label = f"`{grp['short_backbone']}` ({_format_adapter_display(grp)}/{grp['quantization']}{lam})"
            cells = [_fmt_md(grp["per_generator"].get(g)) for g in gen_cols]
            cells.append(_fmt_md(grp["metrics"].get("unseen_mean_macro_f1")))
            cells.append(_fmt_md(grp["metrics"].get("non_qwen_unseen_mean_macro_f1")))
            cells.append(_fmt_md(grp["metrics"].get("matched_support_unseen_mean_macro_f1")))
            lines.append("| " + " | ".join([label] + cells) + " |")

    # Table 3: Hybrid patterns & intervention tiers
    has_other = any("Other" in grp["hybrid_patterns"] for grp in payload["groups"])
    pat_cols = [*PATTERN_ORDER, "Other"] if has_other else list(PATTERN_ORDER)
    t3_cols = ["Model (Config)", *pat_cols, *(f"{t} Rec" for t in TIER_ORDER)]
    lines.extend([
        "",
        "## Table 3: Hybrid Boundary Exact F1 by Pattern & Intervention Tier Recall",
        "",
        "| " + " | ".join(t3_cols) + " |",
        "| :--- | " + " | ".join([":---:"] * (len(t3_cols) - 1)) + " |",
    ])
    for grp in payload["groups"]:
        lam = f" λ={grp['gips_reg_lambda']:g}" if grp["adapter_mode"] == "gips_dora_soft" else ""
        label = f"`{grp['short_backbone']}` ({_format_adapter_display(grp)}/{grp['quantization']}{lam})"
        pat_cells = [
            _fmt_md((grp["hybrid_patterns"].get(pat) or {}).get("exact_boundary_f1"))
            for pat in pat_cols
        ]
        tier_cells = [_fmt_md(grp["intervention_tiers"].get(t)) for t in TIER_ORDER]
        lines.append("| " + " | ".join([label] + pat_cells + tier_cells) + " |")

    if payload["paired_bootstrap"]:
        n_boot = int(payload.get("bootstrap_resamples", 10000))
        lines.extend([
            "",
            f"## Table 4: Paired Bootstrap Significance Tests ({n_boot:,} resamples)",
            "",
            "| Proposed Model | Comparator | Unit | Pairs | Delta Mean | 95% CI | Two-Sided p-value |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cmp_row in payload["paired_bootstrap"]:
            unit_lbl = cmp_row.get("unit", "pair")
            lines.append(
                f"| `{cmp_row['treatment']}` | `{cmp_row['comparator']}` | `{unit_lbl}` | {cmp_row['n_pairs']} | "
                f"{cmp_row['delta_mean']:+.4f} | [{cmp_row['ci95_low']:+.4f}, {cmp_row['ci95_high']:+.4f}] | "
                f"{cmp_row['p_value']:.4g} |"
            )

    return "\n".join(lines) + "\n"


def _render_latex(
    payload: Dict[str, Any],
    unseen_models: Sequence[str],
    cross_version_models: Sequence[str],
) -> str:
    n_boot = int(payload.get("bootstrap_resamples", 10000))
    lines = [
        "% Auto-generated by scripts/aggregate_full_study_paper.py (requires \\usepackage{booktabs,graphicx})",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Three-tier comparison on Vietnamese academic AI-text detection (Unseen OOD, Non-Qwen Unseen, Matched-Support, AUROC, and Hybrid Boundary Segmentation).}",
        "\\label{tab:full_study_main}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllccccccccc}",
        "\\toprule",
        "Model & Adapter & Quant & Unseen F1 & Non-Qwen F1 & Matched F1 & Overall F1 & AUROC & Exact Bnd F1 & Slack Bnd F1 & WindowDiff & AI-Ratio MAE \\\\",
        "\\midrule",
    ]
    for grp in payload["groups"]:
        m = grp["metrics"]
        lam = f" ($\\lambda={grp['gips_reg_lambda']:g}$)" if grp["adapter_mode"] == "gips_dora_soft" else ""
        row = [
            _latex_escape(grp["short_backbone"]),
            _latex_escape(_format_adapter_display(grp)) + lam,
            _latex_escape(grp["quantization"]),
            _fmt_tex(m.get("unseen_mean_macro_f1")),
            _fmt_tex(m.get("non_qwen_unseen_mean_macro_f1")),
            _fmt_tex(m.get("matched_support_unseen_mean_macro_f1")),
            _fmt_tex(m.get("overall_macro_f1")),
            _fmt_tex(m.get("overall_auroc")),
            _fmt_tex(m.get("hybrid_exact_boundary_f1")),
            _fmt_tex(m.get("hybrid_slack_boundary_f1")),
            _fmt_tex(m.get("hybrid_windowdiff")),
            _fmt_tex(m.get("hybrid_ai_ratio_g_mae")),
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
    ])

    gen_cols = list(unseen_models) + [cv for cv in cross_version_models if cv not in unseen_models]
    if not gen_cols and payload["groups"]:
        gen_cols = sorted({g for grp in payload["groups"] for g in grp["per_generator"].keys()})
    if gen_cols:
        col_spec = "l" + ("c" * (len(gen_cols) + 3))
        hdr = ["Model (Config)", *(_latex_escape(_short_backbone_name(g)) for g in gen_cols), "Unseen Mean", "Non-Qwen Mean", "Matched Mean"]
        lines.extend([
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            "\\caption{Per-generator Unseen OOD and Cross-Version Macro-F1 across all 9 unseen generators.}",
            "\\label{tab:full_study_per_gen}",
            "\\resizebox{\\textwidth}{!}{%",
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & ".join(hdr) + " \\\\",
            "\\midrule",
        ])
        for grp in payload["groups"]:
            lam = f" $\\lambda={grp['gips_reg_lambda']:g}$" if grp["adapter_mode"] == "gips_dora_soft" else ""
            label = f"{_latex_escape(grp['short_backbone'])} ({_latex_escape(grp['adapter_mode'])}/{_latex_escape(grp['quantization'])}{lam})"
            cells = [_fmt_tex(grp["per_generator"].get(g)) for g in gen_cols]
            cells.append(_fmt_tex(grp["metrics"].get("unseen_mean_macro_f1")))
            cells.append(_fmt_tex(grp["metrics"].get("non_qwen_unseen_mean_macro_f1")))
            cells.append(_fmt_tex(grp["metrics"].get("matched_support_unseen_mean_macro_f1")))
            lines.append(" & ".join([label, *cells]) + " \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])

    has_other = any("Other" in grp["hybrid_patterns"] for grp in payload["groups"])
    pat_cols = [*PATTERN_ORDER, "Other"] if has_other else list(PATTERN_ORDER)
    t3_col_spec = "l" + ("c" * (len(pat_cols) + len(TIER_ORDER)))
    t3_hdr = ["Model (Config)", *(_latex_escape(p) for p in pat_cols), *(_latex_escape(f"{t} Rec") for t in TIER_ORDER)]
    lines.extend([
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Hybrid boundary Exact F1 by pattern (7 canonical patterns plus trimmed Other) and counterfactual intervention tier recall.}",
        "\\label{tab:full_study_patterns}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{t3_col_spec}}}",
        "\\toprule",
        " & ".join(t3_hdr) + " \\\\",
        "\\midrule",
    ])
    for grp in payload["groups"]:
        lam = f" $\\lambda={grp['gips_reg_lambda']:g}$" if grp["adapter_mode"] == "gips_dora_soft" else ""
        label = f"{_latex_escape(grp['short_backbone'])} ({_latex_escape(grp['adapter_mode'])}/{_latex_escape(grp['quantization'])}{lam})"
        pat_cells = [_fmt_tex((grp["hybrid_patterns"].get(pat) or {}).get("exact_boundary_f1")) for pat in pat_cols]
        tier_cells = [_fmt_tex(grp["intervention_tiers"].get(t)) for t in TIER_ORDER]
        lines.append(" & ".join([label, *pat_cells, *tier_cells]) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])

    if payload["paired_bootstrap"]:
        lines.extend([
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            f"\\caption{{Paired bootstrap significance tests across shared test documents ({n_boot:,} resamples).}}",
            "\\label{tab:full_study_bootstrap}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lllcccc}",
            "\\toprule",
            "Proposed Model & Comparator & Unit & Pairs & Delta Mean & 95\\% CI & p-value \\\\",
            "\\midrule",
        ])
        for cmp_row in payload["paired_bootstrap"]:
            unit_lbl = _latex_escape(str(cmp_row.get("unit", "pair")))
            ci_str = f"[{cmp_row['ci95_low']:+.4f}, {cmp_row['ci95_high']:+.4f}]"
            lines.append(
                f"{_latex_escape(str(cmp_row['treatment']))} & {_latex_escape(str(cmp_row['comparator']))} & "
                f"{unit_lbl} & {cmp_row['n_pairs']} & {cmp_row['delta_mean']:+.4f} & {ci_str} & {cmp_row['p_value']:.4g} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}", ""])

    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("outputs/full_study_gcp"))
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra-run-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--require-document-bootstrap", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    payload = aggregate_study(
        study_root=args.study_root,
        plan_path=args.plan,
        output_dir=args.output_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        extra_run_dirs=args.extra_run_dirs,
        require_document_bootstrap=args.require_document_bootstrap,
    )
    out_dir = args.output_dir or args.study_root
    print((out_dir / "PAPER_FINAL_TABLES.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
