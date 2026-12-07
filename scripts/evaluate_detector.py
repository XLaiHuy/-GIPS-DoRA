#!/usr/bin/env python3
"""Stage 5 Paper-Ready Evaluation CLI: OOD per-generator, per-tier, Boundary F1, WindowDiff, and AI-Ratio MAE."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import (  # noqa: E402
    BinaryAUROCMetric,
    BoundarySegmentationMetric,
    EvaluationReporter,
    EvaluationSample,
    MulticlassClassificationMetrics,
    extract_boundaries,
)
from src.training.gips_pipeline import (  # noqa: E402
    LABELS,
    PassageExample,
    _enable_cuda_fast_math,
    _encode_batch,
    _progress,
    _resolve_amp_dtype,
    _sentence_char_spans,
    _stratified_subsample,
    _tokenize_with_offsets,
    load_split_examples,
    load_text_pipeline,
)
from src.training.prefix_cache import (  # noqa: E402
    PrefixSplitReader,
    SuffixBackboneRunner,
    ensure_split_prefix_cache,
)

LOGGER = logging.getLogger("evaluate_detector")
TARGET_LABEL_BY_TIER = {
    "human": LABELS["H"],
    "p_light": LABELS["P"],
    "p_medium": LABELS["P"],
    "p_heavy": LABELS["P"],
    "g_independent": LABELS["G"],
}


def compute_windowdiff(true_labels: Sequence[int], pred_labels: Sequence[int]) -> float:
    """Compute Pevzner & Hearst WindowDiff for a single sentence-label sequence."""
    n = len(true_labels)
    if n != len(pred_labels):
        raise ValueError("true_labels and pred_labels must have identical length")
    if n < 2:
        return 0.0
    true_boundaries = sum(1 for i in range(n - 1) if true_labels[i] != true_labels[i + 1])
    avg_segment_len = n / float(true_boundaries + 1)
    k = max(1, min(n - 1, int(round(avg_segment_len / 2.0))))
    num_windows = n - k
    mismatches = 0
    for start in range(num_windows):
        ref_b = sum(1 for j in range(start, start + k) if true_labels[j] != true_labels[j + 1])
        hyp_b = sum(1 for j in range(start, start + k) if pred_labels[j] != pred_labels[j + 1])
        if ref_b != hyp_b:
            mismatches += 1
    return float(mismatches / num_windows)


def _confusion_matrix_3x3(samples: Sequence[EvaluationSample]) -> List[List[int]]:
    matrix = np.zeros((3, 3), dtype=np.int64)
    for sample in samples:
        for y_true, y_pred in zip(sample.true_labels, sample.predicted_labels):
            matrix[int(y_true), int(y_pred)] += 1
    return matrix.tolist()


def _true_char_ratios(true_labels: Sequence[int], sentence_lengths: Sequence[int]) -> tuple[float, float]:
    weights = [max(1, int(w)) for w in sentence_lengths]
    total = sum(weights)
    if total <= 0:
        return 0.0, 0.0
    len_g = sum(w for y, w in zip(true_labels, weights) if y == LABELS["G"])
    len_assisted = sum(w for y, w in zip(true_labels, weights) if y in (LABELS["P"], LABELS["G"]))
    return float(len_g / total), float(len_assisted / total)


def _score_classification(samples: List[EvaluationSample]) -> Dict[str, Any]:
    mc = MulticlassClassificationMetrics()
    au = BinaryAUROCMetric()
    mc.update(samples)
    au.update(samples)
    metrics = {**mc.compute(), **au.compute()}
    metrics["sequence_count"] = len(samples)
    metrics["sentence_count"] = sum(len(s.true_labels) for s in samples)
    return metrics


def _score_hybrid_group(
    records: List[tuple[EvaluationSample, float, float]],
) -> Dict[str, Any]:
    samples = [item[0] for item in records]
    mc = MulticlassClassificationMetrics()
    bnd = BoundarySegmentationMetric(slack_window=1)
    mc.update(samples)
    bnd.update(samples)
    windowdiffs = [compute_windowdiff(s.true_labels, s.predicted_labels) for s in samples]
    g_errors = []
    assisted_errors = []
    for sample, pred_g, pred_assisted in records:
        true_g, true_assisted = _true_char_ratios(sample.true_labels, sample.sentence_lengths)
        g_errors.append(abs(pred_g - true_g))
        assisted_errors.append(abs(pred_assisted - true_assisted))
    return {
        "sequence_count": len(samples),
        "sentence_count": sum(len(s.true_labels) for s in samples),
        **bnd.compute(),
        "windowdiff": float(np.mean(windowdiffs)) if windowdiffs else 0.0,
        "ai_ratio_g_mae": float(np.mean(g_errors)) if g_errors else 0.0,
        "ai_ratio_assisted_mae": float(np.mean(assisted_errors)) if assisted_errors else 0.0,
        "macro_f1": mc.compute()["macro_f1"],
        "accuracy": mc.compute()["accuracy"],
    }


def _compute_calibration_and_safety(samples: Sequence[EvaluationSample]) -> Dict[str, Any]:
    """Compute 15-bin ECE/Brier, Low-FPR (1%/5%) TPRs, and Selective Abstention curves."""
    probs_rows: List[List[float]] = []
    y_true_list: List[int] = []
    y_pred_list: List[int] = []
    is_non_hybrid_human: List[bool] = []
    sent_gen: List[str] = []
    sent_tier: List[str] = []
    sent_non_hybrid: List[bool] = []

    for s in samples:
        if not s.probabilities or len(s.probabilities) != len(s.true_labels):
            continue
        is_hyb = (s.intervention_type == "hybrid")
        gen = str(s.generator_family or "human")
        tier = str(s.intervention_type or "unknown")
        for yt, yp, p_row in zip(s.true_labels, s.predicted_labels, s.probabilities):
            if len(p_row) != 3:
                continue
            probs_rows.append([float(p_row[0]), float(p_row[1]), float(p_row[2])])
            yi = int(yt)
            y_true_list.append(yi)
            y_pred_list.append(int(yp))
            is_nh_h = (not is_hyb) and (gen == "human") and (yi == LABELS["H"])
            is_non_hybrid_human.append(is_nh_h)
            sent_gen.append(gen)
            sent_tier.append(tier)
            sent_non_hybrid.append(not is_hyb)

    n_total = len(y_true_list)
    if n_total == 0:
        return {}

    probs = np.clip(np.asarray(probs_rows, dtype=np.float64), 0.0, 1.0)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 0.0, probs / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / 3.0)
    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.asarray(y_pred_list, dtype=np.int64)
    nh_human_mask = np.asarray(is_non_hybrid_human, dtype=bool)
    nh_mask = np.asarray(sent_non_hybrid, dtype=bool)

    # 1) 3-class ECE (15-bin) & Brier
    n_bins = 15
    top_pred = probs.argmax(axis=1)
    top_conf = probs.max(axis=1)
    top_acc = (top_pred == y_true).astype(np.float64)
    top_bin_ids = np.clip(np.floor(top_conf * n_bins).astype(np.int64), 0, n_bins - 1)
    # Put exact 0.0 in bin 0 and exact 1.0 in bin n_bins-1 cleanly
    multiclass_ece = 0.0
    for b in range(n_bins):
        mask_b = (top_bin_ids == b)
        cnt = int(mask_b.sum())
        if cnt > 0:
            multiclass_ece += (cnt / float(n_total)) * abs(float(top_acc[mask_b].mean()) - float(top_conf[mask_b].mean()))

    vit_conf = probs[np.arange(n_total), np.clip(y_pred, 0, 2)]
    vit_acc = (y_pred == y_true).astype(np.float64)
    vit_bin_ids = np.clip(np.floor(vit_conf * n_bins).astype(np.int64), 0, n_bins - 1)
    viterbi_ece = 0.0
    for b in range(n_bins):
        mask_b = (vit_bin_ids == b)
        cnt = int(mask_b.sum())
        if cnt > 0:
            viterbi_ece += (cnt / float(n_total)) * abs(float(vit_acc[mask_b].mean()) - float(vit_conf[mask_b].mean()))

    one_hot = np.zeros_like(probs)
    valid_y = np.clip(y_true, 0, 2)
    one_hot[np.arange(n_total), valid_y] = 1.0
    multiclass_brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # 2) Binary AI Calibration (y_ai = 1 if P or G, p_ai = p_P + p_G)
    y_ai = (y_true > 0).astype(np.float64)
    p_ai = np.clip(probs[:, LABELS["P"]] + probs[:, LABELS["G"]], 0.0, 1.0)
    ai_bin_ids = np.clip(np.floor(p_ai * n_bins).astype(np.int64), 0, n_bins - 1)
    reliability_bins: List[Dict[str, Any]] = []
    binary_ai_ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        mask_b = (ai_bin_ids == b)
        cnt = int(mask_b.sum())
        mean_p = float(p_ai[mask_b].mean()) if cnt > 0 else 0.0
        emp_r = float(y_ai[mask_b].mean()) if cnt > 0 else 0.0
        if cnt > 0:
            binary_ai_ece += (cnt / float(n_total)) * abs(emp_r - mean_p)
        reliability_bins.append({
            "bin_idx": b,
            "low": float(edges[b]),
            "high": float(edges[b + 1]),
            "count": cnt,
            "mean_pred_ai": mean_p,
            "empirical_ai_rate": emp_r,
        })
    binary_ai_brier = float(np.mean((p_ai - y_ai) ** 2))

    # 3) Low-FPR Operating Points (1% and 5% Human FPR on non-hybrid human sentences)
    human_scores = p_ai[nh_human_mask] if nh_human_mask.any() else p_ai[y_true == LABELS["H"]]
    all_ai_mask = y_true > 0
    all_h_mask = y_true == LABELS["H"]
    nh_ai_mask = nh_mask & all_ai_mask
    unique_gens = sorted({g for g, flag in zip(sent_gen, sent_non_hybrid) if flag and g != "human"})
    gen_masks = {
        g: np.asarray([(flag and sg == g and yt > 0) for sg, flag, yt in zip(sent_gen, sent_non_hybrid, y_true_list)], dtype=bool)
        for g in unique_gens
    }
    tier_names = ("p_light", "p_medium", "p_heavy", "g_independent")
    tier_masks = {
        t: np.asarray([(flag and st == t) for st, flag in zip(sent_tier, sent_non_hybrid)], dtype=bool)
        for t in tier_names
    }

    low_fpr: Dict[str, Any] = {}
    for key_name, alpha in (("fpr_1pct", 0.01), ("fpr_5pct", 0.05)):
        n_h = int(human_scores.size)
        if n_h == 0:
            tau = 1.0
        else:
            s_desc = np.sort(human_scores)[::-1]
            k_max = int(math.floor(alpha * n_h))
            if k_max <= 0:
                tau = float(s_desc[0]) + 1e-12
            elif k_max < n_h:
                tau = float(s_desc[k_max]) + 1e-12
            else:
                tau = 0.0
        flag_ai = p_ai >= tau
        act_nh_fpr = float(flag_ai[nh_human_mask].mean()) if nh_human_mask.any() else 0.0
        act_all_fpr = float(flag_ai[all_h_mask].mean()) if all_h_mask.any() else 0.0
        ov_tpr = float(flag_ai[all_ai_mask].mean()) if all_ai_mask.any() else 0.0
        nh_tpr = float(flag_ai[nh_ai_mask].mean()) if nh_ai_mask.any() else 0.0
        low_fpr[key_name] = {
            "target_human_fpr": float(alpha),
            "threshold": float(tau),
            "actual_human_fpr": act_nh_fpr,
            "all_sentences_human_fpr": act_all_fpr,
            "overall_ai_tpr": ov_tpr,
            "non_hybrid_ai_tpr": nh_tpr,
            "by_generator_tpr": {
                g: float(flag_ai[m].mean()) for g, m in gen_masks.items() if m.any()
            },
            "by_tier_tpr": {
                t: float(flag_ai[m].mean()) for t, m in tier_masks.items() if m.any()
            },
        }

    # 4) Selective Abstention (Risk-Coverage Curve)
    order = np.argsort(-top_conf, kind="mergesort")
    selective_abstention: List[Dict[str, Any]] = []
    for cov in (1.00, 0.95, 0.90, 0.85, 0.80, 0.70):
        k = max(1, int(round(cov * n_total)))
        sel_idx = order[:k]
        yt_sel = y_true[sel_idx]
        yp_sel = y_pred[sel_idx]
        cm_sel = np.zeros((3, 3), dtype=np.int64)
        np.add.at(cm_sel, (np.clip(yt_sel, 0, 2), np.clip(yp_sel, 0, 2)), 1)
        tp = np.diag(cm_sel).astype(np.float64)
        sup = cm_sel.sum(axis=1).astype(np.float64)
        pred_c = cm_sel.sum(axis=0).astype(np.float64)
        denom = sup + pred_c
        f1s = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
        present = (sup + pred_c) > 0.0
        macro_f1 = float(f1s[present].mean()) if present.any() else 0.0
        acc = float((yt_sel == yp_sel).mean())
        h_sel = yt_sel == LABELS["H"]
        h_false_acc = int(((yt_sel == LABELS["H"]) & (yp_sel != LABELS["H"])).sum())
        human_far = float(h_false_acc / max(1, int(h_sel.sum()))) if h_sel.any() else 0.0
        selective_abstention.append({
            "target_coverage": float(cov),
            "actual_coverage": float(k / float(n_total)),
            "kept_sentences": int(k),
            "min_kept_confidence": float(top_conf[sel_idx[-1]]),
            "macro_f1": macro_f1,
            "accuracy": acc,
            "human_false_accusation_rate": human_far,
            "overall_false_accusation_risk": float(h_false_acc / float(k)),
        })

    return {
        "sentence_count": int(n_total),
        "multiclass_ece_15bin": float(multiclass_ece),
        "viterbi_ece_15bin": float(viterbi_ece),
        "multiclass_brier": float(multiclass_brier),
        "binary_ai_ece_15bin": float(binary_ai_ece),
        "binary_ai_brier": float(binary_ai_brier),
        "reliability_bins_binary_ai": reliability_bins,
        "low_fpr_operating_points": low_fpr,
        "selective_abstention": selective_abstention,
    }


def _resolve_source_id(sample: EvaluationSample, sample_source_ids: Optional[Dict[str, str]]) -> str:
    if sample_source_ids and sample.sample_id in sample_source_ids:
        return str(sample_source_ids[sample.sample_id])
    import re
    m = re.match(r"^(chunk_[a-f0-9]+)_", str(sample.sample_id))
    return m.group(1) if m else str(sample.sample_id)


def _sha256_file_if_exists(path: Optional[Path]) -> Optional[str]:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_eval_report(
    *,
    samples: Sequence[EvaluationSample],
    sample_patterns: Dict[str, str],
    sample_pred_ratios: Dict[str, tuple[float, float]],
    checkpoint_label: str,
    split: str,
    encoder_model: str,
    truncated_count: int,
    data_manifest: Dict[str, Any],
    sample_source_ids: Optional[Dict[str, str]] = None,
    checkpoint_sha256: Optional[str] = None,
    experiment_signature: Optional[str] = None,
    probability_mode: str = "crf_marginals",
    total_split_sentences: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute Stage 5 overall, OOD, tier, matched-support, per-doc, and hybrid segmentation tables."""
    # Table 1: Overall Classification & Binary Detection
    overall = _score_classification(list(samples))
    overall["confusion_matrix"] = _confusion_matrix_3x3(samples)

    # Table 2: Per-Generator OOD Breakdown (non-hybrid paired with all human samples)
    non_hybrid = [s for s in samples if s.intervention_type != "hybrid"]
    human_samples = [s for s in non_hybrid if s.generator_family == "human"]
    by_generator: Dict[str, List[EvaluationSample]] = defaultdict(list)
    for s in non_hybrid:
        if s.generator_family != "human":
            by_generator[s.generator_family].append(s)

    per_generator_ood: Dict[str, Dict[str, Any]] = {}
    for gen_name in sorted(by_generator):
        gen_only = by_generator[gen_name]
        combined = human_samples + gen_only
        scores = _score_classification(combined)
        pg_true = [y for s in gen_only for y in s.true_labels]
        pg_pred = [p for s in gen_only for p in s.predicted_labels]
        ai_hits = sum(1 for p in pg_pred if p in (LABELS["P"], LABELS["G"]))
        exact_hits = sum(1 for yt, yp in zip(pg_true, pg_pred) if yt == yp)
        scores["pg_sentence_count"] = len(pg_true)
        scores["pg_exact_recall"] = float(exact_hits / len(pg_true)) if pg_true else 0.0
        scores["pg_binary_ai_recall"] = float(ai_hits / len(pg_true)) if pg_true else 0.0
        per_generator_ood[gen_name] = scores

    gen_summary_keys = ("accuracy", "macro_f1", "f1_H", "f1_P", "f1_G", "auroc", "auprc", "pg_exact_recall", "pg_binary_ai_recall")
    per_generator_summary: Dict[str, Dict[str, float]] = {}
    if per_generator_ood:
        for metric_key in gen_summary_keys:
            vals = [float(info[metric_key]) for info in per_generator_ood.values()]
            per_generator_summary[metric_key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
            }

    # Matched-support OOD breakdown: shared (source_passage_id, intervention_type) keys across all generators
    per_generator_matched_support: Dict[str, Dict[str, Any]] = {}
    per_generator_matched_summary: Dict[str, Any] = {}
    if len(by_generator) >= 2:
        gen_key_sets = [
            {(_resolve_source_id(s, sample_source_ids), s.intervention_type) for s in gen_only}
            for gen_only in by_generator.values()
        ]
        shared_keys = set.intersection(*gen_key_sets)
        if shared_keys:
            for gen_name in sorted(by_generator):
                matched_only = [
                    s for s in by_generator[gen_name]
                    if (_resolve_source_id(s, sample_source_ids), s.intervention_type) in shared_keys
                ]
                scores_m = _score_classification(human_samples + matched_only)
                pg_true_m = [y for s in matched_only for y in s.true_labels]
                pg_pred_m = [p for s in matched_only for p in s.predicted_labels]
                exact_hits_m = sum(1 for yt, yp in zip(pg_true_m, pg_pred_m) if yt == yp)
                scores_m["pg_sentence_count"] = len(pg_true_m)
                scores_m["pg_exact_recall"] = float(exact_hits_m / len(pg_true_m)) if pg_true_m else 0.0
                per_generator_matched_support[gen_name] = scores_m
            per_generator_matched_summary["shared_key_count"] = len(shared_keys)
            for metric_key in ("accuracy", "macro_f1", "f1_H", "f1_P", "f1_G", "auroc", "pg_exact_recall"):
                vals_m = [float(info[metric_key]) for info in per_generator_matched_support.values()]
                per_generator_matched_summary[metric_key] = {
                    "mean": float(np.mean(vals_m)),
                    "std": float(np.std(vals_m, ddof=0)),
                }

    # Table 3: Per-Intervention-Tier Breakdown
    by_tier: Dict[str, List[EvaluationSample]] = defaultdict(list)
    for s in non_hybrid:
        by_tier[s.intervention_type].append(s)
    tier_order = ["human", "p_light", "p_medium", "p_heavy", "g_independent"]
    extra_tiers = [t for t in sorted(by_tier) if t not in tier_order]
    per_intervention_tier: Dict[str, Dict[str, Any]] = {}
    for tier in tier_order + extra_tiers:
        tier_samples = by_tier.get(tier)
        if not tier_samples:
            continue
        flat_true = [y for s in tier_samples for y in s.true_labels]
        flat_pred = [p for s in tier_samples for p in s.predicted_labels]
        target_lbl = TARGET_LABEL_BY_TIER.get(tier)
        target_recall = (
            float(sum(1 for p in flat_pred if p == target_lbl) / len(flat_pred))
            if (target_lbl is not None and flat_pred)
            else float(sum(1 for y, p in zip(flat_true, flat_pred) if y == p) / max(1, len(flat_pred)))
        )
        binary_ai_recall = (
            float(sum(1 for p in flat_pred if p in (LABELS["P"], LABELS["G"])) / len(flat_pred))
            if flat_pred else 0.0
        )
        tier_entry: Dict[str, Any] = {
            "sequence_count": len(tier_samples),
            "sentence_count": len(flat_true),
            "target_class_recall": target_recall,
            "binary_ai_recall": binary_ai_recall,
        }
        if tier != "human" and human_samples:
            au = BinaryAUROCMetric()
            au.update(human_samples + tier_samples)
            tier_entry.update(au.compute())
        else:
            tier_entry["auroc"] = overall["auroc"]
            tier_entry["auprc"] = overall["auprc"]
        per_intervention_tier[tier] = tier_entry

    # Table 4: Hybrid Boundary Segmentation & Ratio Calibration
    hybrid_records: List[tuple[EvaluationSample, float, float]] = []
    by_pattern: Dict[str, List[tuple[EvaluationSample, float, float]]] = defaultdict(list)
    for s in samples:
        if s.intervention_type == "hybrid":
            pg, pa = sample_pred_ratios[s.sample_id]
            item = (s, pg, pa)
            hybrid_records.append(item)
            pat = sample_patterns.get(s.sample_id) or "unknown"
            by_pattern[pat].append(item)

    hybrid_segmentation: Dict[str, Any] = {}
    if hybrid_records:
        hybrid_segmentation["overall"] = _score_hybrid_group(hybrid_records)
        hybrid_segmentation["by_pattern"] = {
            pat: _score_hybrid_group(recs)
            for pat, recs in sorted(by_pattern.items())
        }

    # Per-document predictions aligned deterministically by (sample_id, sentence_ordinal) for paired bootstrap (Koehn 2004)
    doc_keys: Dict[str, List[str]] = defaultdict(list)
    doc_true: Dict[str, List[int]] = defaultdict(list)
    doc_pred: Dict[str, List[int]] = defaultdict(list)
    doc_overall_cm: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    doc_human_cm: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    doc_gen_cm: Dict[str, Dict[str, np.ndarray]] = defaultdict(dict)
    doc_hyb_bnd: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])

    for s in sorted(samples, key=lambda item: str(item.sample_id)):
        did = str(s.document_id or "unknown")
        is_hyb = s.intervention_type == "hybrid"
        gen = str(s.generator_family or "human")
        if (not is_hyb) and gen != "human" and gen not in doc_gen_cm[did]:
            doc_gen_cm[did][gen] = np.zeros((3, 3), dtype=np.int64)
        for idx, (y_t, y_p) in enumerate(zip(s.true_labels, s.predicted_labels)):
            yi, pi = int(y_t), int(y_p)
            doc_keys[did].append(f"{s.sample_id}#{idx}")
            doc_true[did].append(yi)
            doc_pred[did].append(pi)
            if 0 <= yi < 3 and 0 <= pi < 3:
                doc_overall_cm[did][yi, pi] += 1
                if not is_hyb:
                    if gen == "human":
                        doc_human_cm[did][yi, pi] += 1
                    else:
                        doc_gen_cm[did][gen][yi, pi] += 1
        if is_hyb:
            tb = extract_boundaries(list(s.true_labels))
            pb = extract_boundaries(list(s.predicted_labels))
            doc_hyb_bnd[did][0] += len(tb.intersection(pb))
            doc_hyb_bnd[did][1] += len(pb)
            doc_hyb_bnd[did][2] += len(tb)

    per_document_predictions = {
        did: {"keys": doc_keys[did], "y_true": doc_true[did], "y_pred": doc_pred[did]}
        for did in sorted(doc_true)
    }
    per_document_slice_stats = {
        did: {
            "overall_cm": doc_overall_cm[did].reshape(9).tolist(),
            "human_non_hybrid_cm": doc_human_cm[did].reshape(9).tolist(),
            "by_generator_cm": {
                g: mat.reshape(9).tolist()
                for g, mat in sorted(doc_gen_cm[did].items())
            },
            "hybrid_exact_boundary": [int(v) for v in doc_hyb_bnd[did]],
        }
        for did in sorted(doc_true)
    }

    evaluated_sentences = sum(len(s.true_labels) for s in samples)
    tot_sents = int(total_split_sentences) if total_split_sentences is not None else int(evaluated_sentences)
    sentence_coverage = {
        "evaluated_sentences": int(evaluated_sentences),
        "total_split_sentences": int(tot_sents),
        "coverage_ratio": float(evaluated_sentences / max(1, tot_sents)),
        "truncated_examples": int(truncated_count),
    }

    calibration_and_safety = _compute_calibration_and_safety(samples)

    return {
        "evaluation_protocol_version": 2,
        "probability_mode": str(probability_mode),
        "checkpoint": checkpoint_label,
        "checkpoint_sha256": checkpoint_sha256,
        "experiment_signature": experiment_signature,
        "split": split,
        "encoder_model": encoder_model,
        "truncated_examples": truncated_count,
        "sentence_coverage": sentence_coverage,
        "data_manifest": data_manifest,
        "overall": overall,
        "calibration_and_safety": calibration_and_safety,
        "per_generator_ood": per_generator_ood,
        "per_generator_summary": per_generator_summary,
        "per_generator_matched_support": per_generator_matched_support,
        "per_generator_matched_summary": per_generator_matched_summary,
        "per_intervention_tier": per_intervention_tier,
        "hybrid_segmentation": hybrid_segmentation,
        "per_document_predictions": per_document_predictions,
        "per_document_slice_stats": per_document_slice_stats,
    }


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    human_splits_dir: Path,
    counterfactual_files: Sequence[Path],
    hybrid_files: Sequence[Path] = (),
    split: str = "test",
    generator_models: Optional[Sequence[str]] = None,
    batch_size: int = 16,
    device: str = "auto",
    drop_truncated_sentences: bool = True,
    amp_mode: str = "auto",
    max_eval_examples: Optional[int] = None,
    seed: int = 42,
    prefix_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Stage 5 evaluation on a trained GIPS-DoRA checkpoint and build paper report tables."""
    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    checkpoint_sha256 = _sha256_file_if_exists(checkpoint_path)
    try:
        ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt_meta = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt_meta.get("config", {})
    experiment_signature = ckpt_cfg.get("experiment_signature")
    if ckpt_meta.get("_original_checkpoint_sha256"):
        checkpoint_sha256 = str(ckpt_meta["_original_checkpoint_sha256"])
    checkpoint_label = str(ckpt_meta.get("_original_checkpoint_label") or checkpoint_path)
    adapt_layers = int(ckpt_cfg.get("adapt_backbone_layers", 0))
    quantization = str(ckpt_cfg.get("quantization", "none"))
    encoder_model_name = str(ckpt_meta.get("encoder_model") or ckpt_cfg.get("encoder_model") or "")

    pipeline = load_text_pipeline(checkpoint_path, device=resolved_device)
    _enable_cuda_fast_math(pipeline.device)
    amp_dtype = _resolve_amp_dtype(pipeline.device, amp_mode)
    amp_enabled = amp_dtype is not None and pipeline.device.type == "cuda"
    is_test = split == "test"
    examples_by_split, data_manifest = load_split_examples(
        human_splits_dir,
        counterfactual_files,
        hybrid_files=hybrid_files,
        evaluate_test=is_test,
        train_generator_models=generator_models if not is_test else None,
        test_generator_models=generator_models if is_test else None,
    )
    raw_examples = examples_by_split[split]
    if max_eval_examples is not None:
        raw_examples = _stratified_subsample(raw_examples, max_eval_examples, seed)
    eval_examples: List[PassageExample] = sorted(
        raw_examples, key=lambda ex: len(ex.text), reverse=True
    )
    if not eval_examples:
        raise ValueError(f"No evaluation examples found in split {split!r}")

    total_split_sentences = sum(len(ex.sentences) for ex in eval_examples)
    samples: List[EvaluationSample] = []
    sample_patterns: Dict[str, str] = {}
    sample_source_ids: Dict[str, str] = {}
    sample_pred_ratios: Dict[str, tuple[float, float]] = {}
    truncated_count = 0

    pipeline.detector.eval()
    pipeline.encoder.eval()
    prefix_reader: Optional[PrefixSplitReader] = None
    suffix_runner: Optional[SuffixBackboneRunner] = None
    try:
        if prefix_cache_dir is not None and adapt_layers > 0:
            prefix_reader, probe, _ = ensure_split_prefix_cache(
                cache_root=Path(prefix_cache_dir),
                split_name=split,
                examples=eval_examples,
                tokenizer=pipeline.tokenizer,
                encoder=pipeline.encoder,
                encoder_model=encoder_model_name,
                quantization=quantization,
                adapt_backbone_layers=adapt_layers,
                max_length=pipeline.max_length,
                batch_size=batch_size,
                device=pipeline.device,
                drop_truncated_sentences=drop_truncated_sentences,
                amp_dtype=amp_dtype,
                tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
                span_fn=_sentence_char_spans,
                progress_fn=_progress,
            )
            suffix_runner = SuffixBackboneRunner(
                pipeline.encoder,
                probe,
                adapt_backbone_layers=adapt_layers,
            )

        total_batches = math.ceil(len(eval_examples) / batch_size) if eval_examples else 0
        with torch.no_grad():
            for start in _progress(range(0, len(eval_examples), batch_size), desc=f"Stage 5 Eval [{split}]", total=total_batches, leave=True):
                batch = eval_examples[start:start + batch_size]
                if prefix_reader is not None and suffix_runner is not None:
                    cached_h, lengths, spans, labels, mask, sent_lens_batch, trunc_flags, _ = (
                        prefix_reader.fetch_batch(batch, pipeline.device)
                    )
                    embeddings = suffix_runner.forward_suffix(
                        cached_h,
                        lengths,
                        require_grad=False,
                        amp_dtype=amp_dtype,
                    )
                    batch_trunc = sum(1 for fl in trunc_flags if fl)
                    truncated_count += batch_trunc
                else:
                    embeddings, spans, labels, mask, _ = _encode_batch(
                        batch,
                        pipeline.tokenizer,
                        pipeline.encoder,
                        max_length=pipeline.max_length,
                        device=pipeline.device,
                        include_labels=True,
                        drop_truncated_sentences=drop_truncated_sentences,
                        amp_dtype=amp_dtype,
                    )
                    sent_lens_batch = [
                        [max(1, len(s)) for s in ex.sentences[:len(row_spans)]]
                        for ex, row_spans in zip(batch, spans)
                    ]
                    for ex, row_spans in zip(batch, spans):
                        if len(row_spans) < len(ex.sentences):
                            truncated_count += 1
                assert labels is not None and mask is not None
                with torch.autocast(device_type=pipeline.device.type, dtype=amp_dtype, enabled=amp_enabled):
                    output = pipeline.detector(
                        embeddings,
                        spans,
                        labels=labels,
                        mask=mask,
                        sentence_lengths=sent_lens_batch,
                    )
                # Exact CRF node marginal probabilities P(y_t = c | x) instead of raw emission softmax (M4)
                probs_batch = pipeline.detector.crf.marginal_probabilities(
                    output.emissions.float(), mask
                ).detach().cpu().tolist()
                for row, ex in enumerate(batch):
                    row_spans = spans[row]
                    n_sent = len(row_spans)
                    kept_sents = list(ex.sentences[:n_sent])
                    kept_lens = sent_lens_batch[row]
                    true_labels = labels[row, :n_sent].detach().cpu().tolist()
                    pred_labels = list(output.predictions[row][:n_sent])
                    row_probs = [list(map(float, p)) for p in probs_batch[row][:n_sent]]
                    sample = EvaluationSample(
                        sample_id=ex.passage_id,
                        document_id=ex.document_id,
                        split=ex.split,
                        topic=ex.topic or "unknown",
                        generator_family=ex.model_name or "human",
                        intervention_type=ex.intervention_type or ("human" if ex.label == LABELS["H"] else "unknown"),
                        sentence_texts=kept_sents,
                        sentence_lengths=kept_lens,
                        true_labels=true_labels,
                        predicted_labels=pred_labels,
                        probabilities=row_probs,
                    )
                    samples.append(sample)
                    pat = ex.pattern
                    if ex.intervention_type == "hybrid" and len(row_spans) < len(ex.sentences):
                        lbl_map = {0: "H", 1: "P", 2: "G"}
                        runs: List[str] = []
                        for lbl in true_labels:
                            ch = lbl_map.get(int(lbl), "?")
                            if not runs or runs[-1] != ch:
                                runs.append(ch)
                        pat = "-".join(runs)
                    sample_patterns[sample.sample_id] = pat
                    sample_source_ids[sample.sample_id] = ex.source_passage_id
                    sample_pred_ratios[sample.sample_id] = (
                        float(output.ai_ratio_g[row]),
                        float(output.ai_ratio_assisted[row]),
                    )
    finally:
        if prefix_reader is not None:
            prefix_reader.close()

    return build_eval_report(
        samples=samples,
        sample_patterns=sample_patterns,
        sample_pred_ratios=sample_pred_ratios,
        checkpoint_label=checkpoint_label,
        split=split,
        encoder_model=pipeline.encoder.config._name_or_path if hasattr(pipeline.encoder, "config") else encoder_model_name,
        truncated_count=truncated_count,
        data_manifest=data_manifest,
        sample_source_ids=sample_source_ids,
        checkpoint_sha256=checkpoint_sha256,
        experiment_signature=experiment_signature,
        probability_mode="crf_marginals",
        total_split_sentences=total_split_sentences,
    )


def render_eval_markdown(report: Dict[str, Any]) -> str:
    """Render Stage 5 evaluation results into paper-ready Markdown tables."""
    ov = report["overall"]
    lines = [
        f"# Stage 5 Evaluation Report (`{report['split']}` split)",
        "",
        f"- **Checkpoint:** `{report['checkpoint']}`",
        f"- **Truncated Long Examples:** {report['truncated_examples']}",
        "",
        "## 1. Overall Classification & Binary AI Detection",
        "",
        EvaluationReporter.format_markdown_table(
            {
                "sequence_count": ov["sequence_count"],
                "sentence_count": ov["sentence_count"],
                "accuracy": ov["accuracy"],
                "macro_f1": ov["macro_f1"],
                "f1_H": ov["f1_H"],
                "f1_P": ov["f1_P"],
                "f1_G": ov["f1_G"],
                "auroc": ov["auroc"],
                "auprc": ov["auprc"],
            },
            title="Overall Summary",
        ),
        "",
        f"**Confusion Matrix (rows=H,P,G; cols=H,P,G):** `{ov['confusion_matrix']}`",
    ]

    per_gen = report.get("per_generator_ood", {})
    if per_gen:
        lines.extend([
            "",
            "## 2. Per-Generator OOD Breakdown",
            "",
            "| Generator Model | Seq | Macro-F1 | F1 (H) | F1 (P) | F1 (G) | AUROC | AUPRC | P/G Exact Recall | AI Binary Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for gen_name, st in per_gen.items():
            lines.append(
                f"| `{gen_name}` | {st['sequence_count']} | {st['macro_f1']:.4f} | "
                f"{st['f1_H']:.4f} | {st['f1_P']:.4f} | {st['f1_G']:.4f} | "
                f"{st['auroc']:.4f} | {st['auprc']:.4f} | {st['pg_exact_recall']:.4f} | {st['pg_binary_ai_recall']:.4f} |"
            )
        gs = report.get("per_generator_summary", {})
        if gs:
            lines.append(
                f"| **Mean ± Std across {len(per_gen)} models** | — | "
                f"**{gs['macro_f1']['mean']:.4f} ± {gs['macro_f1']['std']:.4f}** | "
                f"{gs['f1_H']['mean']:.4f} | {gs['f1_P']['mean']:.4f} | {gs['f1_G']['mean']:.4f} | "
                f"**{gs['auroc']['mean']:.4f} ± {gs['auroc']['std']:.4f}** | "
                f"{gs['auprc']['mean']:.4f} | {gs['pg_exact_recall']['mean']:.4f} | {gs['pg_binary_ai_recall']['mean']:.4f} |"
            )

    per_tier = report.get("per_intervention_tier", {})
    if per_tier:
        lines.extend([
            "",
            "## 3. Per-Intervention-Tier Breakdown",
            "",
            "| Tier | Sequences | Sentences | Target Class Recall | AI Binary Recall | AUROC vs Human | AUPRC vs Human |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for tier_name, st in per_tier.items():
            lines.append(
                f"| `{tier_name}` | {st['sequence_count']} | {st['sentence_count']} | "
                f"{st['target_class_recall']:.4f} | {st['binary_ai_recall']:.4f} | "
                f"{st['auroc']:.4f} | {st['auprc']:.4f} |"
            )

    hyb = report.get("hybrid_segmentation", {})
    if hyb.get("overall"):
        lines.extend([
            "",
            "## 4. Hybrid Boundary Segmentation & Ratio Calibration",
            "",
            "| Pattern | Seq | Exact Boundary F1 | Slack Boundary F1 (±1) | WindowDiff | AI-Ratio (G) MAE | AI-Ratio (P+G) MAE | Macro-F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        rows = [("overall", hyb["overall"])] + list(hyb.get("by_pattern", {}).items())
        for pat_name, st in rows:
            lines.append(
                f"| `{pat_name}` | {st['sequence_count']} | {st['exact_boundary_f1']:.4f} | "
                f"{st['slack_boundary_f1']:.4f} | {st['windowdiff']:.4f} | "
                f"{st['ai_ratio_g_mae']:.4f} | {st['ai_ratio_assisted_mae']:.4f} | {st['macro_f1']:.4f} |"
            )

    cal = report.get("calibration_and_safety") or {}
    if cal:
        lf = cal.get("low_fpr_operating_points") or {}
        f1p = lf.get("fpr_1pct") or {}
        f5p = lf.get("fpr_5pct") or {}
        lines.extend([
            "",
            "## 5. Calibration, Low-FPR Operating Points & Selective Abstention",
            "",
            f"- **3-Class ECE (15-bin):** {cal.get('multiclass_ece_15bin', 0.0):.4f} | **3-Class Brier:** {cal.get('multiclass_brier', 0.0):.4f}",
            f"- **Binary AI ECE (15-bin):** {cal.get('binary_ai_ece_15bin', 0.0):.4f} | **Binary AI Brier:** {cal.get('binary_ai_brier', 0.0):.4f}",
            f"- **TPR @ 1% Human FPR:** {f1p.get('overall_ai_tpr', 0.0):.4f} (actual Human FPR={f1p.get('actual_human_fpr', 0.0):.4f}, threshold={f1p.get('threshold', 0.0):.4f})",
            f"- **TPR @ 5% Human FPR:** {f5p.get('overall_ai_tpr', 0.0):.4f} (actual Human FPR={f5p.get('actual_human_fpr', 0.0):.4f}, threshold={f5p.get('threshold', 0.0):.4f})",
            "",
            "| Target Coverage | Actual Coverage | Macro-F1 | Accuracy | Human False Accusation Rate |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in cal.get("selective_abstention") or []:
            lines.append(
                f"| {row['target_coverage']:.2f} | {row['actual_coverage']:.4f} | "
                f"{row['macro_f1']:.4f} | {row['accuracy']:.4f} | {row['human_false_accusation_rate']:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument("--counterfactual-files", type=Path, nargs="+", required=True)
    parser.add_argument("--hybrid-files", type=Path, nargs="*", default=[])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--generator-models", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument(
        "--drop-truncated-sentences",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        human_splits_dir=args.human_splits_dir,
        counterfactual_files=args.counterfactual_files,
        hybrid_files=args.hybrid_files,
        split=args.split,
        generator_models=args.generator_models or None,
        batch_size=args.batch_size,
        device=args.device,
        drop_truncated_sentences=args.drop_truncated_sentences,
        amp_mode=args.amp,
        max_eval_examples=args.max_eval_examples,
        seed=args.seed,
        prefix_cache_dir=args.prefix_cache_dir,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    EvaluationReporter.save_json(report, args.output_dir / "eval_report.json")
    (args.output_dir / "EVAL_REPORT.md").write_text(render_eval_markdown(report), encoding="utf-8")
    summary = {
        "output_dir": str(args.output_dir),
        "split": report["split"],
        "overall_macro_f1": report["overall"]["macro_f1"],
        "overall_auroc": report["overall"]["auroc"],
        "unseen_mean_macro_f1": report.get("per_generator_summary", {}).get("macro_f1", {}).get("mean"),
        "hybrid_exact_boundary_f1": report.get("hybrid_segmentation", {}).get("overall", {}).get("exact_boundary_f1"),
        "hybrid_windowdiff": report.get("hybrid_segmentation", {}).get("overall", {}).get("windowdiff"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
