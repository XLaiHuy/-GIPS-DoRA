#!/usr/bin/env python3
"""Post-training GIPS subspace retention audit across all 29 PEFT checkpoints + 4 publication figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOGGER = logging.getLogger("analyze_post_training_subspace_and_plots")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _normalize_adapter_prefix(prefix: str) -> str:
    norm = re.sub(r"^(?:encoder|model|base_model)\.", "", prefix)
    norm = re.sub(r"^layers\.", "layer.", norm)
    return norm


def _as_q_cols(tensor: np.ndarray | torch.Tensor, in_features: int) -> np.ndarray:
    arr = tensor.detach().cpu().to(torch.float64).numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D subspace basis, got shape {arr.shape}")
    if arr.shape[0] == in_features:
        q = arr
    elif arr.shape[1] == in_features:
        q = arr.T
    else:
        raise ValueError(f"Basis shape {arr.shape} incompatible with in_features={in_features}")
    # Re-orthonormalize via reduced QR in float64 to avoid tiny FP16/BF16 drift
    q_orth, _ = np.linalg.qr(q, mode="reduced")
    return q_orth


def compute_matrix_subspace_retention(
    *,
    a_mat: torch.Tensor,
    b_mat: torch.Tensor,
    q_cols: np.ndarray,
) -> Dict[str, float]:
    """Compute energy retention of A and delta_W = B @ A inside span(q_cols) [d_in, r]."""
    a_np = a_mat.detach().cpu().to(torch.float64).numpy()  # [r_a, d_in]
    b_np = b_mat.detach().cpu().to(torch.float64).numpy()  # [d_out, r_a]

    a_norm2 = float(np.sum(a_np * a_np))
    a_proj = a_np @ q_cols  # [r_a, r_gips]
    a_proj2 = float(np.sum(a_proj * a_proj))
    r_a = float(a_proj2 / a_norm2) if a_norm2 > 1e-24 else 0.0

    # ||(B @ A) @ Q||_F^2 == ||B @ (A @ Q)||_F^2, while ||B @ A||_F^2 = tr((B^T B)(A A^T))
    bt_b = b_np.T @ b_np
    a_at = a_np @ a_np.T
    dw_norm2 = float(np.sum(bt_b * a_at))
    ba_q = b_np @ a_proj
    dw_proj2 = float(np.sum(ba_q * ba_q))
    r_dw = float(dw_proj2 / dw_norm2) if dw_norm2 > 1e-24 else 0.0
    r_dw = max(0.0, min(1.0, r_dw))
    r_a = max(0.0, min(1.0, r_a))
    return {
        "retention_lowrank": r_dw,
        "retention_a": r_a,
        "lowrank_frob_norm": float(np.sqrt(max(0.0, dw_norm2))),
    }


def _load_module_bases_for_tier(tier_dir: Path, quant: str) -> Dict[str, np.ndarray]:
    geom_dir = tier_dir / "geometry"
    candidates = [
        geom_dir / f"module_bases_r16_uncentered_dir_{quant}.npz",
        geom_dir / "module_bases_r16_uncentered_dir_bf16.npz",
        geom_dir / "module_bases_r16_uncentered_dir_none.npz",
    ]
    for cand in candidates:
        if cand.is_file():
            data = np.load(cand)
            return {k: np.asarray(data[k]) for k in data.files if k == "__head__" or k.startswith("mod::")}
    return {}


def _run_display_group(cfg: Mapping[str, Any], tier_name: str) -> Tuple[str, str]:
    backbone = str(cfg.get("encoder_model") or tier_name)
    short_bb = backbone.split("/", 1)[-1]
    mode = str(cfg.get("adapter_mode", ""))
    quant = str(cfg.get("quantization", "none"))
    lam = float(cfg.get("gips_reg_lambda", 0.0)) if mode == "gips_dora_soft" else 0.0
    is_dir = bool(cfg.get("directional_gips", False))
    sched = str(cfg.get("anchor_schedule", "constant"))
    if mode == "gips_dora_soft":
        tag = f"{'dir' if is_dir else 'raw'}+{'cos' if sched == 'cosine' else 'const'}, lam={lam:g}"
        label = f"{short_bb} | gips_dora_soft [{tag}] ({quant})"
    else:
        label = f"{short_bb} | {mode} ({quant})"
    key = f"{tier_name}::{mode}::{quant}::{lam:g}::{int(is_dir)}::{sched}"
    return key, label


def audit_post_training_subspace(study_root: Path) -> Dict[str, Any]:
    """Audit post-training GIPS subspace retention across all 29 PEFT checkpoints."""
    run_rows: List[Dict[str, Any]] = []
    bases_cache: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}

    for tier_name in ("xlmr_large", "qwen25_3b"):
        tier_dir = study_root / tier_name
        if not tier_dir.is_dir():
            continue
        for ckpt_path in sorted(tier_dir.glob("runs/*/checkpoint.pt")):
            run_dir = ckpt_path.parent
            eval_path = run_dir / "eval" / "eval_report.json"
            eval_rep = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else {}
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", {})
            quant = str(cfg.get("quantization", "none"))
            cache_key = (tier_name, quant)
            if cache_key not in bases_cache:
                bases_cache[cache_key] = _load_module_bases_for_tier(tier_dir, quant)
            mod_bases = bases_cache[cache_key]

            enc_sd = ckpt.get("encoder_adapter_state_dict") or {}
            b_keys = sorted(k for k in enc_sd.keys() if k.endswith(".B"))
            mod_ret_dw: List[float] = []
            mod_ret_a: List[float] = []
            mod_frob: List[float] = []

            for b_key in b_keys:
                prefix = b_key[:-2]
                b_mat = enc_sd[b_key]
                a_key = f"{prefix}.A_gips" if f"{prefix}.A_gips" in enc_sd else f"{prefix}.A"
                if a_key not in enc_sd:
                    continue
                a_mat = enc_sd[a_key]
                in_feat = int(a_mat.shape[1])

                norm_name = _normalize_adapter_prefix(prefix)
                npz_key = f"mod::{norm_name}"
                if npz_key in mod_bases:
                    q_src = mod_bases[npz_key]
                elif f"{prefix}.Q_gips" in enc_sd:
                    q_src = enc_sd[f"{prefix}.Q_gips"]
                elif f"{prefix}.A_gips" in enc_sd:
                    q_src = enc_sd[f"{prefix}.A_gips"]
                else:
                    continue
                q_cols = _as_q_cols(q_src, in_feat)
                res = compute_matrix_subspace_retention(a_mat=a_mat, b_mat=b_mat, q_cols=q_cols)
                mod_ret_dw.append(res["retention_lowrank"])
                mod_ret_a.append(res["retention_a"])
                mod_frob.append(res["lowrank_frob_norm"])

            # Head dora_proj retention against __head__
            head_sd = ckpt.get("model_state_dict") or {}
            head_ret_dw: Optional[float] = None
            head_ret_a: Optional[float] = None
            if "dora_proj.B" in head_sd and "__head__" in mod_bases:
                a_head_key = "dora_proj.A_gips" if "dora_proj.A_gips" in head_sd else "dora_proj.A"
                if a_head_key in head_sd:
                    a_h = head_sd[a_head_key]
                    q_h = _as_q_cols(mod_bases["__head__"], int(a_h.shape[1]))
                    res_h = compute_matrix_subspace_retention(a_mat=a_h, b_mat=head_sd["dora_proj.B"], q_cols=q_h)
                    head_ret_dw = res_h["retention_lowrank"]
                    head_ret_a = res_h["retention_a"]

            grp_key, grp_label = _run_display_group(cfg, tier_name)
            unseen_f1 = float(eval_rep.get("per_generator_summary", {}).get("macro_f1", {}).get("mean", 0.0)) if eval_rep else None
            overall_f1 = float(eval_rep.get("overall", {}).get("macro_f1", 0.0)) if eval_rep else None

            run_rows.append({
                "tier": tier_name,
                "run_id": run_dir.name,
                "group_key": grp_key,
                "group_label": grp_label,
                "backbone": str(cfg.get("encoder_model", "")),
                "adapter_mode": str(cfg.get("adapter_mode", "")),
                "quantization": quant,
                "gips_reg_lambda": float(cfg.get("gips_reg_lambda", 0.0)) if cfg.get("adapter_mode") == "gips_dora_soft" else 0.0,
                "directional_gips": bool(cfg.get("directional_gips", False)),
                "anchor_schedule": str(cfg.get("anchor_schedule", "constant")),
                "seed": int(cfg.get("seed", 42)),
                "n_backbone_modules": len(mod_ret_dw),
                "backbone_retention_lowrank_mean": float(np.mean(mod_ret_dw)) if mod_ret_dw else None,
                "backbone_retention_lowrank_min": float(np.min(mod_ret_dw)) if mod_ret_dw else None,
                "backbone_retention_a_mean": float(np.mean(mod_ret_a)) if mod_ret_a else None,
                "backbone_delta_w_frob_mean": float(np.mean(mod_frob)) if mod_frob else None,
                "head_retention_lowrank": head_ret_dw,
                "head_retention_a": head_ret_a,
                "unseen_mean_macro_f1": unseen_f1,
                "overall_macro_f1": overall_f1,
            })

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in run_rows:
        grouped[r["group_key"]].append(r)

    group_rows: List[Dict[str, Any]] = []
    for gkey, rows in grouped.items():
        r_dw = [float(r["backbone_retention_lowrank_mean"]) for r in rows if r["backbone_retention_lowrank_mean"] is not None]
        r_a = [float(r["backbone_retention_a_mean"]) for r in rows if r["backbone_retention_a_mean"] is not None]
        r_hd = [float(r["head_retention_lowrank"]) for r in rows if r["head_retention_lowrank"] is not None]
        f1s = [float(r["unseen_mean_macro_f1"]) for r in rows if r["unseen_mean_macro_f1"] is not None]
        group_rows.append({
            "group_key": gkey,
            "tier": rows[0]["tier"],
            "group_label": rows[0]["group_label"],
            "adapter_mode": rows[0]["adapter_mode"],
            "quantization": rows[0]["quantization"],
            "gips_reg_lambda": rows[0]["gips_reg_lambda"],
            "directional_gips": rows[0]["directional_gips"],
            "anchor_schedule": rows[0]["anchor_schedule"],
            "n_seeds": len(rows),
            "seeds": sorted(r["seed"] for r in rows),
            "retention_lowrank_mean": float(np.mean(r_dw)) if r_dw else 0.0,
            "retention_lowrank_std": float(np.std(r_dw, ddof=0)) if r_dw else 0.0,
            "retention_a_mean": float(np.mean(r_a)) if r_a else 0.0,
            "retention_a_std": float(np.std(r_a, ddof=0)) if r_a else 0.0,
            "head_retention_lowrank_mean": float(np.mean(r_hd)) if r_hd else None,
            "unseen_mean_macro_f1_mean": float(np.mean(f1s)) if f1s else None,
            "unseen_mean_macro_f1_std": float(np.std(f1s, ddof=0)) if f1s else None,
        })

    group_rows.sort(key=lambda g: (0 if g["tier"] == "xlmr_large" else 1, -g["retention_lowrank_mean"], -(g["unseen_mean_macro_f1_mean"] or 0.0)))

    payload = {
        "study_root": str(study_root),
        "n_checkpoints_audited": len(run_rows),
        "groups": group_rows,
        "runs": run_rows,
    }
    (study_root / "POST_TRAINING_SUBSPACE_RETENTION.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Post-Training GIPS Subspace Retention Audit (All PEFT Checkpoints)",
        "",
        "| Backbone & Adapter Config | Seeds | Modules/Run | $\\mathcal{R}_{\\text{lowrank}}(\\Delta W, Q_{\\text{GIPS}})$ (%) | $\\mathcal{R}_{A}(A, Q_{\\text{GIPS}})$ (%) | Head Retention (%) | Unseen Mean Macro-F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in group_rows:
        rdw = f"{100*g['retention_lowrank_mean']:.2f} ± {100*g['retention_lowrank_std']:.2f}" if g["retention_lowrank_std"] > 0 else f"{100*g['retention_lowrank_mean']:.2f}"
        ra = f"{100*g['retention_a_mean']:.2f} ± {100*g['retention_a_std']:.2f}" if g["retention_a_std"] > 0 else f"{100*g['retention_a_mean']:.2f}"
        rh = f"{100*g['head_retention_lowrank_mean']:.2f}" if g["head_retention_lowrank_mean"] is not None else "—"
        uf1 = f"{g['unseen_mean_macro_f1_mean']:.4f} ± {g['unseen_mean_macro_f1_std']:.4f}" if (g["unseen_mean_macro_f1_mean"] is not None and (g["unseen_mean_macro_f1_std"] or 0) > 0) else (f"{g['unseen_mean_macro_f1_mean']:.4f}" if g["unseen_mean_macro_f1_mean"] is not None else "—")
        n_mod = next((r["n_backbone_modules"] for r in run_rows if r["group_key"] == g["group_key"]), 0)
        md_lines.append(f"| `{g['group_label']}` | {g['n_seeds']} | {n_mod} | **{rdw}%** | {ra}% | {rh}% | {uf1} |")
    md_lines.append("")
    (study_root / "POST_TRAINING_SUBSPACE_RETENTION.md").write_text("\n".join(md_lines), encoding="utf-8")

    tex_lines = [
        "% Auto-generated by scripts/analyze_post_training_subspace_and_plots.py (requires \\usepackage{booktabs,graphicx})",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Post-training GIPS subspace energy retention $\\mathcal{R}_{\\text{GIPS}}(\\Delta W) = \\|(B A) Q_{\\text{GIPS}}\\|_F^2 / \\|B A\\|_F^2$ across all 29 PEFT checkpoints, verifying why cosine anchor relaxation drifts out of $\\text{span}(Q_{\\text{GIPS}})$ while hard projection and constant anchoring preserve invariant directions.}",
        "\\label{tab:post_training_retention}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Backbone \\& Adapter Config & Seeds & $\\mathcal{R}_{\\text{lowrank}}(\\Delta W)$ (\\%) & $\\mathcal{R}_{A}$ (\\%) & Head (\\%) & Unseen F1 \\\\",
        "\\midrule",
    ]
    for g in group_rows:
        rdw = f"{100*g['retention_lowrank_mean']:.2f} $\\pm$ {100*g['retention_lowrank_std']:.2f}" if g["retention_lowrank_std"] > 0 else f"{100*g['retention_lowrank_mean']:.2f}"
        ra = f"{100*g['retention_a_mean']:.2f} $\\pm$ {100*g['retention_a_std']:.2f}" if g["retention_a_std"] > 0 else f"{100*g['retention_a_mean']:.2f}"
        rh = f"{100*g['head_retention_lowrank_mean']:.2f}" if g["head_retention_lowrank_mean"] is not None else "--"
        uf1 = f"{g['unseen_mean_macro_f1_mean']:.4f} $\\pm$ {g['unseen_mean_macro_f1_std']:.4f}" if (g["unseen_mean_macro_f1_mean"] is not None and (g["unseen_mean_macro_f1_std"] or 0) > 0) else (f"{g['unseen_mean_macro_f1_mean']:.4f}" if g["unseen_mean_macro_f1_mean"] is not None else "--")
        tex_lines.append(f"{_latex_escape(g['group_label'])} & {g['n_seeds']} & {rdw} & {ra} & {rh} & {uf1} \\\\")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
        "",
    ])
    (study_root / "POST_TRAINING_SUBSPACE_RETENTION.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    return payload


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _find_group(groups: Sequence[Mapping[str, Any]], *, short_bb: str, adapter: str, quant: Optional[str] = None, dir_flag: Optional[bool] = None, sched: Optional[str] = None, lam: Optional[float] = None) -> Optional[Mapping[str, Any]]:
    for g in groups:
        if g.get("short_backbone") != short_bb or g.get("adapter_mode") != adapter:
            continue
        if quant is not None and g.get("quantization") != quant:
            continue
        if dir_flag is not None and bool(g.get("directional_gips", False)) != dir_flag:
            continue
        if sched is not None and str(g.get("anchor_schedule", "constant")) != sched:
            continue
        if lam is not None and abs(float(g.get("gips_reg_lambda", 0.0)) - lam) > 1e-6:
            continue
        return g
    return None


def _parse_geometry_sweep(geom_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not geom_dir.is_dir():
        return rows
    for pdir in sorted(geom_dir.glob("r*_uncentered")):
        proof_path = pdir / "geometry_proof.json"
        if not proof_path.is_file():
            continue
        data = json.loads(proof_path.read_text(encoding="utf-8"))
        rank = int(data["rank"])
        unseen_gains = [float(v["gain_over_random"]) for v in (data.get("unseen_generators") or {}).values()]
        seen_gains = [float(v["gain_over_random"]) for v in (data.get("seen_generators") or {}).values()]
        pa_rand = float((data.get("random_principal_angle_baseline") or {}).get("mean_deg", 0.0))
        pa_mean = None
        if "pairwise_principal_angles_deg" in data:
            vals = [float(v) for v in data["pairwise_principal_angles_deg"].values()]
            if vals:
                pa_mean = float(np.mean(vals))
        elif "unseen_pairwise_principal_angles" in data:
            pa_mean = float(data["unseen_pairwise_principal_angles"].get("mean_deg", 0.0))
        pa_red = (pa_rand - pa_mean) if (pa_rand > 0 and pa_mean is not None) else None
        rows.append({
            "rank": rank,
            "unseen_gain": float(np.mean(unseen_gains)) if unseen_gains else 0.0,
            "seen_gain": float(np.mean(seen_gains)) if seen_gains else 0.0,
            "pa_reduction_deg": pa_red,
        })
    rows.sort(key=lambda x: x["rank"])
    return rows


def generate_paper_figures(study_root: Path, stats_payload: Mapping[str, Any], retention_payload: Mapping[str, Any]) -> List[str]:
    fig_dir = study_root / "figures"
    groups = list(stats_payload.get("groups") or [])
    generated: List[str] = []

    # --- Figure 1: 3-Tier Progression & Per-Generator OOD Heatmap/Grouped Bar ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.35]})
    tier_specs = [
        ("TF-IDF+SVM", "TF-IDF + SVM", "supervised", None, None, None, None, "#7F8C8D"),
        ("TextCNN", "TextCNN + CRF", "supervised", None, None, None, None, "#95A5A6"),
        ("BiLSTM-CRF", "BiLSTM + CRF", "supervised", None, None, None, None, "#5D6D7E"),
        ("XLM-R\nLoRA", "xlm-roberta-large", "lora", "none", None, None, None, "#3498DB"),
        ("XLM-R\nDoRA", "xlm-roberta-large", "dora", "none", None, None, None, "#2980B9"),
        ("XLM-R\nGIPS-Soft(c)", "xlm-roberta-large", "gips_dora_soft", "none", True, "constant", 0.15, "#E67E22"),
        ("XLM-R\nGIPS-Hard", "xlm-roberta-large", "gips_dora", "none", True, None, None, "#D35400"),
        ("Qwen-3B\nLoRA", "Qwen2.5-3B", "lora", "bf16", None, None, None, "#1ABC9C"),
        ("Qwen-3B\nDoRA", "Qwen2.5-3B", "dora", "bf16", None, None, None, "#16A085"),
        ("Qwen-3B\nGIPS-Soft", "Qwen2.5-3B", "gips_dora_soft", "bf16", True, "cosine", 0.15, "#C0392B"),
        ("Qwen-3B\nGIPS-Hard", "Qwen2.5-3B", "gips_dora", "bf16", True, None, None, "#922B21"),
    ]
    labels_1, means_1, stds_1, cols_1 = [], [], [], []
    for lbl, bb, ad, q, df, sc, lm, col in tier_specs:
        g = _find_group(groups, short_bb=bb, adapter=ad, quant=q, dir_flag=df, sched=sc, lam=lm)
        if g and g["metrics"].get("unseen_mean_macro_f1"):
            labels_1.append(lbl)
            means_1.append(float(g["metrics"]["unseen_mean_macro_f1"]["mean"]))
            stds_1.append(float(g["metrics"]["unseen_mean_macro_f1"]["std"]))
            cols_1.append(col)
    x1 = np.arange(len(labels_1))
    bars = ax1.bar(x1, means_1, yerr=stds_1, capsize=3, color=cols_1, edgecolor="#222222", linewidth=0.6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_1, rotation=32, ha="right", fontsize=7.8)
    ax1.set_ylabel("Unseen OOD Mean Macro-F1 (9 LLMs)")
    top_1 = max((m + s for m, s in zip(means_1, stds_1)), default=0.80)
    ax1.set_ylim(0.40, top_1 + 0.06)
    ax1.set_title("(a) 3-Tier Progression Across Backbones & Adapters")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, m, s in zip(bars, means_1, stds_1):
        ax1.text(b.get_x() + b.get_width() / 2.0, m + s + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=7.2)

    # Panel (b): Per-generator OOD Macro-F1 for flagship configs
    comp_specs = [
        ("BiLSTM-CRF", _find_group(groups, short_bb="BiLSTM + CRF", adapter="supervised"), "#7F8C8D", "o"),
        ("XLM-R DoRA", _find_group(groups, short_bb="xlm-roberta-large", adapter="dora", quant="none"), "#2980B9", "s"),
        ("XLM-R GIPS-Hard", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora", quant="none"), "#D35400", "D"),
        ("Qwen DoRA", _find_group(groups, short_bb="Qwen2.5-3B", adapter="dora", quant="bf16"), "#16A085", "^"),
        ("Qwen GIPS-Soft", _find_group(groups, short_bb="Qwen2.5-3B", adapter="gips_dora_soft", quant="bf16", dir_flag=True, sched="cosine", lam=0.15), "#C0392B", "P"),
    ]
    ref_grp = next((g for _, g, _, _ in comp_specs if g is not None), None)
    if ref_grp:
        gens = list(ref_grp["per_generator"].keys())
        gx = np.arange(len(gens))
        for cname, g, col, mk in comp_specs:
            if not g:
                continue
            ys = []
            for gn in gens:
                entry = g["per_generator"].get(gn) or {}
                metric_obj = entry.get("macro_f1") if isinstance(entry.get("macro_f1"), Mapping) else entry
                ys.append(float((metric_obj or {}).get("mean", 0.0)))
            ax2.plot(gx, ys, marker=mk, linewidth=1.9, markersize=6.0, markeredgecolor="white", markeredgewidth=0.7, color=col, label=cname)
        ax2.set_xticks(gx)
        ax2.set_xticklabels([gn.split("/", 1)[-1] for gn in gens], rotation=32, ha="right", fontsize=7.8)
        ax2.set_ylabel("Macro-F1 on Held-Out Generator")
        ax2.set_ylim(0.46, 0.87)
        ax2.set_title("(b) Generalization Across All 9 Unseen Generator Families")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_tier_progression_and_ood")
    generated.append("fig1_tier_progression_and_ood")

    # --- Figure 2: Causal Mechanism (Post-Training Subspace Retention vs OOD F1) + Geometry Rank Sweep ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})
    xlmr_ret = [g for g in retention_payload["groups"] if g["tier"] == "xlmr_large" and g["unseen_mean_macro_f1_mean"] is not None]
    qwen_ret = [g for g in retention_payload["groups"] if g["tier"] == "qwen25_3b" and g["quantization"] == "bf16" and g["unseen_mean_macro_f1_mean"] is not None]

    def _short_mode(g):
        m = g["adapter_mode"]
        if m == "gips_dora_soft":
            lam = float(g["gips_reg_lambda"])
            if not g["directional_gips"]:
                return "No-Norm (raw)"
            if abs(lam) < 1e-9:
                return "GIPS-Soft (init only)"
            if abs(lam - 0.5) < 1e-6:
                return "GIPS-Soft (λ=0.5)"
            return "GIPS-Soft (cos)" if g["anchor_schedule"] == "cosine" else "GIPS-Soft (const)"
        return {"gips_dora": "GIPS-Hard", "dora": "DoRA", "lora": "LoRA", "random_fixed_dora": "Random-Fixed"}[m]

    # Subtle regime shading in Panel (a)
    ax1.axvspan(-6, 17, color="#FFF1F2", alpha=0.55, zorder=0)
    ax1.axvspan(37, 105, color="#F0FDFA", alpha=0.55, zorder=0)
    ax1.text(5.5, 0.7885, "Free PEFT Drift", ha="center", va="top", fontsize=7.4, color="#9F1239", fontweight="semibold")
    ax1.text(71.0, 0.7885, "GIPS-Anchored Regime", ha="center", va="top", fontsize=7.4, color="#0F766E", fontweight="semibold")

    # Collision-free label placements (x_text, y_text, ha) keyed by (tier, clean_label)
    label_layout = {
        ("xlmr_large", "Random-Fixed"): (2.5, 0.7805, "left"),
        ("xlmr_large", "LoRA"): (18.5, 0.7730, "left"),
        ("xlmr_large", "DoRA"): (18.5, 0.7620, "left"),
        ("xlmr_large", "GIPS-Soft (init only)"): (27.5, 0.7835, "center"),
        ("xlmr_large", "GIPS-Soft (λ=0.5)"): (63.5, 0.7848, "center"),
        ("xlmr_large", "GIPS-Soft (const)"): (55.5, 0.7690, "left"),
        ("xlmr_large", "No-Norm (raw)"): (21.0, 0.7540, "left"),
        ("xlmr_large", "GIPS-Soft (cos)"): (55.5, 0.7575, "left"),
        ("xlmr_large", "GIPS-Hard"): (95.5, 0.7835, "right"),
        ("qwen25_3b", "LoRA"): (17.0, 0.7410, "left"),
        ("qwen25_3b", "Random-Fixed"): (-3.0, 0.7205, "left"),
        ("qwen25_3b", "DoRA"): (17.0, 0.7245, "left"),
        ("qwen25_3b", "GIPS-Soft (cos)"): (57.5, 0.7415, "left"),
        ("qwen25_3b", "GIPS-Hard"): (96.5, 0.7460, "right"),
    }

    for subset, col, mk, bname in ((xlmr_ret, "#D35400", "o", "XLM-R-large"), (qwen_ret, "#0F766E", "s", "Qwen2.5-3B (BF16)")):
        xs = [100.0 * g["retention_lowrank_mean"] for g in subset]
        ys = [float(g["unseen_mean_macro_f1_mean"]) for g in subset]
        xerr = [100.0 * g["retention_lowrank_std"] for g in subset]
        yerr = [float(g["unseen_mean_macro_f1_std"] or 0.0) for g in subset]
        ax1.errorbar(
            xs, ys, xerr=xerr, yerr=yerr, fmt=mk, color=col,
            markersize=7.5, markeredgecolor="white", markeredgewidth=0.9,
            elinewidth=1.35, capsize=3, alpha=0.88, linestyle="none", label=bname, zorder=5,
        )
        for x, y, g in zip(xs, ys, subset):
            lbl = _short_mode(g)
            tx, ty, ha = label_layout[(g["tier"], lbl)]
            display_lbl = "GIPS-Soft" if (g["tier"] == "qwen25_3b" and lbl == "GIPS-Soft (cos)") else lbl
            ax1.annotate(
                display_lbl,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=7.3,
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82),
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=0, shrinkB=4),
                zorder=6,
            )
    ax1.set_xlabel("Post-Training Subspace Retention $\\mathcal{R}_{\\mathrm{lowrank}}(\\Delta W, Q_{\\mathrm{GIPS}})$ (%)")
    ax1.set_ylabel("Unseen OOD Mean Macro-F1")
    ax1.set_title("(a) Subspace Retention vs. Out-of-Distribution Generalization")
    ax1.set_xlim(-6, 113)
    ax1.set_ylim(0.713, 0.790)
    ax1.grid(True, linestyle="--", color="#CBD5E1", alpha=0.45, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)

    sw_x = _parse_geometry_sweep(study_root / "xlmr_large" / "geometry")
    sw_q = _parse_geometry_sweep(study_root / "qwen25_3b" / "geometry")
    if sw_x:
        ax2.plot(
            [r["rank"] for r in sw_x], [r["unseen_gain"] for r in sw_x],
            marker="o", markersize=7.5, markeredgecolor="white", markeredgewidth=0.9,
            linewidth=2.2, color="#D35400", label="XLM-R-large (d=1024) Unseen Gain", zorder=4,
        )
    if sw_q:
        ax2.plot(
            [r["rank"] for r in sw_q], [r["unseen_gain"] for r in sw_q],
            marker="s", markersize=7.5, markeredgecolor="white", markeredgewidth=0.9,
            linewidth=2.2, color="#0F766E", label="Qwen2.5-3B (d=2048) Unseen Gain", zorder=4,
        )
    ax2.set_xticks([8, 16, 32])
    ax2.set_xlim(6.5, 34.0)
    ax2.set_ylim(0, 134)
    ax2.set_xlabel("Consensus Subspace Rank $r$")
    ax2.set_ylabel("Energy Enrichment Factor over Random ($\\times$)")
    ax2.set_title("(b) Cross-Generator Consensus Subspace Gain Across Ranks")
    ax2.grid(True, linestyle="--", color="#CBD5E1", alpha=0.45, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    qwen_offsets = {8: (8, 3, "left"), 16: (6, 7, "left"), 32: (0, 8, "center")}
    for r in sw_x:
        ax2.annotate(f"{r['unseen_gain']:.1f}×", (r["rank"], r["unseen_gain"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, fontweight="semibold", color="#D35400")
    for r in sw_q:
        dx, dy, ha = qwen_offsets.get(r["rank"], (0, 7, "center"))
        ax2.annotate(f"{r['unseen_gain']:.1f}×", (r["rank"], r["unseen_gain"]), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.0, fontweight="semibold", color="#0F766E")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.0)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_causal_ablation_and_subspace_retention")
    generated.append("fig2_causal_ablation_and_subspace_retention")

    # --- Figure 3: Binary AI Reliability Diagram & Low-FPR Operating Points ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.2, label="Perfect Calibration")
    cal_specs = [
        ("BiLSTM-CRF", _find_group(groups, short_bb="BiLSTM + CRF", adapter="supervised"), "#7F8C8D", "o"),
        ("XLM-R DoRA", _find_group(groups, short_bb="xlm-roberta-large", adapter="dora", quant="none"), "#2980B9", "s"),
        ("XLM-R GIPS-Hard", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora", quant="none"), "#D35400", "D"),
        ("Qwen GIPS-Soft", _find_group(groups, short_bb="Qwen2.5-3B", adapter="gips_dora_soft", quant="bf16", dir_flag=True, sched="cosine", lam=0.15), "#C0392B", "^"),
    ]
    for cname, g, col, mk in cal_specs:
        cs = (g or {}).get("calibration_safety") or {}
        bins = cs.get("reliability_bins_binary_ai") or []
        if not bins:
            continue
        non_empty = [b for b in bins if b.get("count_mean", 0) >= 10]
        if not non_empty:
            non_empty = bins
        ece = (cs.get("binary_ai_ece_15bin") or {}).get("mean", 0.0)
        ax1.plot(
            [b["mean_pred_ai"] for b in non_empty],
            [b["empirical_ai_rate"] for b in non_empty],
            marker=mk, linewidth=1.8, markersize=5.0, color=col, label=f"{cname} (ECE={ece:.3f})"
        )
    ax1.set_xlabel("Mean Predicted AI Probability $P(P\\cup G)$")
    ax1.set_ylabel("Empirical AI Frequency")
    ax1.set_title("(a) Binary AI Reliability Diagram (15-Bin)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)

    fpr_labels, tpr1, tpr1_err, tpr5, tpr5_err = [], [], [], [], []
    bar_specs = [
        ("TF-IDF+SVM", _find_group(groups, short_bb="TF-IDF + SVM", adapter="supervised")),
        ("TextCNN", _find_group(groups, short_bb="TextCNN + CRF", adapter="supervised")),
        ("BiLSTM", _find_group(groups, short_bb="BiLSTM + CRF", adapter="supervised")),
        ("XLM-R\nDoRA", _find_group(groups, short_bb="xlm-roberta-large", adapter="dora", quant="none")),
        ("XLM-R\nGIPS-Soft(c)", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora_soft", quant="none", dir_flag=True, sched="constant", lam=0.15)),
        ("XLM-R\nGIPS-Hard", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora", quant="none")),
        ("Qwen\nDoRA", _find_group(groups, short_bb="Qwen2.5-3B", adapter="dora", quant="bf16")),
        ("Qwen\nGIPS-Soft", _find_group(groups, short_bb="Qwen2.5-3B", adapter="gips_dora_soft", quant="bf16", dir_flag=True, sched="cosine", lam=0.15)),
    ]
    for lbl, g in bar_specs:
        cs = (g or {}).get("calibration_safety") or {}
        if cs.get("tpr_at_1pct_fpr") and cs.get("tpr_at_5pct_fpr"):
            fpr_labels.append(lbl)
            tpr1.append(float(cs["tpr_at_1pct_fpr"]["mean"]))
            tpr1_err.append(float(cs["tpr_at_1pct_fpr"]["std"]))
            tpr5.append(float(cs["tpr_at_5pct_fpr"]["mean"]))
            tpr5_err.append(float(cs["tpr_at_5pct_fpr"]["std"]))
    if fpr_labels:
        xb = np.arange(len(fpr_labels))
        w = 0.36
        ax2.bar(xb - w / 2, tpr1, w, yerr=tpr1_err, capsize=2.5, color="#34495E", label="TPR @ $\\leq$ 1% Human FPR")
        ax2.bar(xb + w / 2, tpr5, w, yerr=tpr5_err, capsize=2.5, color="#E67E22", label="TPR @ $\\leq$ 5% Human FPR")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(fpr_labels, rotation=28, ha="right", fontsize=8.0)
        ax2.set_ylabel("True Positive Rate (AI Detection Sensitivity)")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("(b) Academic-Safety Low-FPR Operating Points")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_calibration_and_low_fpr_roc")
    generated.append("fig3_calibration_and_low_fpr_roc")

    # --- Figure 4: Selective Abstention (Risk-Coverage Curve) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    abst_specs = [
        ("BiLSTM-CRF", _find_group(groups, short_bb="BiLSTM + CRF", adapter="supervised"), "#7F8C8D", "o"),
        ("XLM-R LoRA", _find_group(groups, short_bb="xlm-roberta-large", adapter="lora", quant="none"), "#3498DB", "^"),
        ("XLM-R DoRA", _find_group(groups, short_bb="xlm-roberta-large", adapter="dora", quant="none"), "#2980B9", "s"),
        ("XLM-R GIPS-Soft(c)", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora_soft", quant="none", dir_flag=True, sched="constant", lam=0.15), "#E67E22", "v"),
        ("XLM-R GIPS-Hard", _find_group(groups, short_bb="xlm-roberta-large", adapter="gips_dora", quant="none"), "#D35400", "D"),
        ("Qwen GIPS-Soft", _find_group(groups, short_bb="Qwen2.5-3B", adapter="gips_dora_soft", quant="bf16", dir_flag=True, sched="cosine", lam=0.15), "#C0392B", "P"),
    ]
    for cname, g, col, mk in abst_specs:
        curve = ((g or {}).get("calibration_safety") or {}).get("selective_abstention_curve") or []
        if not curve:
            continue
        covs = [100.0 * c["target_coverage"] for c in curve]
        f1s = [float(c["macro_f1"]["mean"]) for c in curve if c.get("macro_f1")]
        fars = [100.0 * float(c["human_false_accusation_rate"]["mean"]) for c in curve if c.get("human_false_accusation_rate")]
        if len(covs) == len(f1s):
            ax1.plot(covs, f1s, marker=mk, linewidth=1.9, markersize=5.5, color=col, label=cname)
        if len(covs) == len(fars):
            ax2.plot(covs, fars, marker=mk, linewidth=1.9, markersize=5.5, color=col, label=cname)
    for ax in (ax1, ax2):
        ax.set_xlim(102, 68)
        ax.set_xlabel("Coverage (% Confident Sentences Retained)")
        ax.grid(True, linestyle="--", alpha=0.35)
    ax1.set_ylabel("Retained 3-Class Macro-F1 ($\\uparrow$)")
    ax1.set_title("(a) Macro-F1 Under Confidence-Based Abstention")
    ax1.legend(loc="lower right", frameon=True)
    ax2.set_ylabel("Human False Accusation Rate (%) ($\\downarrow$)")
    ax2.set_title("(b) Risk Reduction (False AI Accusation on Human Text)")
    ax2.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_selective_abstention_curve")
    generated.append("fig4_selective_abstention_curve")

    return generated


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("outputs/full_study_gcp"))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    retention_payload = audit_post_training_subspace(args.study_root)
    stats_path = args.study_root / "PAPER_FINAL_STATS.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Expected {stats_path}; run scripts/aggregate_full_study_paper.py first")
    stats_payload = json.loads(stats_path.read_text(encoding="utf-8"))
    figs = generate_paper_figures(args.study_root, stats_payload, retention_payload)
    print(json.dumps({
        "n_checkpoints_audited": retention_payload["n_checkpoints_audited"],
        "n_groups": len(retention_payload["groups"]),
        "figures_generated": figs,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
