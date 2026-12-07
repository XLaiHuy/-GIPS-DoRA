#!/usr/bin/env python3
"""Offline Geometry Proof CLI: SVD consensus Q_GIPS, Principal Angles vs Random Baseline, and Unseen Projection Energy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gips import analyze_subspace_geometry, compute_consensus_subspace  # noqa: E402
from src.training.gips_pipeline import (  # noqa: E402
    LABELS,
    _enable_cuda_fast_math,
    _num_transformer_layers,
    _resolve_amp_dtype,
    _save_layer_bases_npz,
    _stratified_subsample,
    extract_layerwise_pair_diff_matrices,
    extract_pair_diff_matrices,
    load_hf_tokenizer_and_backbone,
    load_split_examples,
    resolve_effective_max_length,
)

LOGGER = logging.getLogger("geometry_proof")


def render_geometry_markdown(report: Dict[str, Any]) -> str:
    """Format geometry_proof.json into readable paper-ready Markdown tables."""
    lines = [
        "# GIPS-DoRA Subspace Geometry Proof Report",
        "",
        f"- **Hidden Dimension ($D$):** {report['hidden_dim']}",
        f"- **Subspace Rank ($r$):** {report['rank']}",
        f"- **Centered PairDiff:** `{report['center']}`",
        f"- **Random Energy Baseline ($r / D$):** `{report['random_subspace_baseline']:.6f}`",
    ]
    rand_pa = report.get("random_principal_angle_baseline", {})
    if rand_pa:
        lines.append(
            f"- **Monte-Carlo Random Principal Angle ({rand_pa.get('n_trials', 0)} trials):** "
            f"`{rand_pa.get('mean_deg', 0.0):.3f}° ± {rand_pa.get('std_deg', 0.0):.3f}°` "
            f"(mean cos = `{rand_pa.get('mean_cos_similarity', 0.0):.5f}`)"
        )

    lines.extend([
        "",
        "## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)",
        "",
        "| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pair_name, info in sorted(report.get("pairwise_principal_angles", {}).items()):
        lines.append(
            f"| `{pair_name}` | {info['mean_principal_angle_deg']:.3f}° | "
            f"{info['min_principal_angle_deg']:.3f}° | {info['max_principal_angle_deg']:.3f}° | "
            f"**{info.get('angle_reduction_vs_random_deg', 0.0):+.3f}°** | "
            f"**{info.get('z_score_vs_random', 0.0):.2f}** | {info['mean_cos_similarity']:.5f} |"
        )

    def _add_group_table(title: str, group_data: Dict[str, Any]) -> None:
        if not group_data:
            return
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for model_name, stats in sorted(group_data.items()):
            sv_str = ", ".join(f"{v:.2f}" for v in stats.get("top_singular_values", [])[:5])
            lines.append(
                f"| `{model_name}` | {stats['pair_count']} | "
                f"{stats['top_rank_explained_variance']:.4f} | "
                f"{stats['consensus_energy_ratio']:.4f} | "
                f"**{stats['gain_over_random']:.2f}x** | `{sv_str}` |"
            )

    _add_group_table("2. Seen Generators Subspace & Consensus Capture", report.get("seen_generators", {}))
    _add_group_table("3. Unseen Generators Zero-Shot Projection Capture", report.get("unseen_generators", {}))
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-model", required=True, help="Frozen Hugging Face encoder id or local path")
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument("--counterfactual-files", type=Path, nargs="+", required=True)
    parser.add_argument("--seen-models", nargs="+", required=True)
    parser.add_argument("--unseen-models", nargs="*", default=[])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--ranks", type=int, nargs="+", default=None, help="Optional multi-rank sweep computed from one extraction pass")
    parser.add_argument("--center-gips", action="store_true")
    parser.add_argument(
        "--centers",
        choices=["centered", "uncentered"],
        nargs="+",
        default=None,
        help="Optional multi-centering sweep computed from one extraction pass",
    )
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--quantization", choices=["none", "bf16", "nf4"], default="none")
    parser.add_argument("--drop-truncated-sentences", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--adapt-backbone-layers", type=int, default=0, help="Extract per-layer Q_GIPS bases for final N layers + head")
    parser.add_argument("--max-pairs-per-model", type=int, default=None, help="Optional cap on counterfactual pairs per model for fast checks")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-random-trials", type=int, default=50)
    parser.add_argument("--directional-gips", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/geometry_proof"))
    return parser.parse_args(argv)


def _save_single_geometry(
    seen_mats: Dict[str, np.ndarray],
    unseen_mats: Dict[str, np.ndarray] | None,
    *,
    effective_rank: int,
    center: bool,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    basis = compute_consensus_subspace(
        seen_mats,
        rank=effective_rank,
        center=center,
        directional=bool(args.directional_gips),
        random_state=args.seed,
    )
    report = analyze_subspace_geometry(
        seen_mats,
        basis,
        rank=effective_rank,
        center=center,
        directional=bool(args.directional_gips),
        unseen_diff_matrices=unseen_mats,
        n_random_trials=args.n_random_trials,
        random_state=args.seed,
    )
    report["encoder_model"] = args.encoder_model
    report["seen_models_requested"] = list(args.seen_models)
    report["unseen_models_requested"] = list(args.unseen_models)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "q_gips_basis.npy", basis.astype(np.float32))
    (out_dir / "geometry_proof.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "GEOMETRY_PROOF_REPORT.md").write_text(
        render_geometry_markdown(report), encoding="utf-8"
    )
    return report


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    _enable_cuda_fast_math(device)
    amp_dtype = _resolve_amp_dtype(device, args.amp)

    examples, _manifest = load_split_examples(
        args.human_splits_dir,
        args.counterfactual_files,
        evaluate_test=bool(args.unseen_models),
        train_generator_models=args.seen_models,
        test_generator_models=args.unseen_models or None,
    )
    tokenizer, encoder = load_hf_tokenizer_and_backbone(
        args.encoder_model,
        device=device,
        quantization=args.quantization,
    )
    args.max_length = resolve_effective_max_length(encoder.config, args.max_length)

    seen_humans = [ex for ex in examples["train"] if ex.label == LABELS["H"]]
    seen_cfs = [ex for ex in examples["train"] if ex.label in (LABELS["P"], LABELS["G"])]
    if args.max_pairs_per_model is not None and seen_cfs:
        n_seen_models = max(1, len({ex.model_name for ex in seen_cfs if ex.model_name}))
        seen_cfs = _stratified_subsample(seen_cfs, args.max_pairs_per_model * n_seen_models, args.seed)

    unseen_humans: List[Any] = []
    unseen_cfs: List[Any] = []
    if args.unseen_models and examples.get("test"):
        unseen_humans = [ex for ex in examples["test"] if ex.label == LABELS["H"]]
        unseen_cfs = [ex for ex in examples["test"] if ex.label in (LABELS["P"], LABELS["G"])]
        if args.max_pairs_per_model is not None and unseen_cfs:
            n_unseen_models = max(1, len({ex.model_name for ex in unseen_cfs if ex.model_name}))
            unseen_cfs = _stratified_subsample(unseen_cfs, args.max_pairs_per_model * n_unseen_models, args.seed + 1)

    num_enc_layers = _num_transformer_layers(encoder)
    layer_indices: List[int] = []
    if args.adapt_backbone_layers > 0 and num_enc_layers > 0:
        start_li = max(0, num_enc_layers - int(args.adapt_backbone_layers))
        layer_indices = list(range(start_li, num_enc_layers)) + [num_enc_layers]

    seen_by_layer: Dict[int, Dict[str, np.ndarray]] | None = None
    unseen_by_layer: Dict[int, Dict[str, np.ndarray]] | None = None
    if layer_indices:
        seen_by_layer = extract_layerwise_pair_diff_matrices(
            seen_humans, seen_cfs, tokenizer, encoder,
            layer_indices=layer_indices, batch_size=args.batch_size, max_length=args.max_length,
            device=device, drop_truncated_sentences=args.drop_truncated_sentences, amp_dtype=amp_dtype,
        )
        seen_mats = seen_by_layer[num_enc_layers]
        if unseen_cfs:
            unseen_by_layer = extract_layerwise_pair_diff_matrices(
                unseen_humans, unseen_cfs, tokenizer, encoder,
                layer_indices=layer_indices, batch_size=args.batch_size, max_length=args.max_length,
                device=device, drop_truncated_sentences=args.drop_truncated_sentences, amp_dtype=amp_dtype,
            )
            unseen_mats = unseen_by_layer[num_enc_layers] or None
        else:
            unseen_mats = None
    else:
        seen_mats = extract_pair_diff_matrices(
            seen_humans, seen_cfs, tokenizer, encoder,
            batch_size=args.batch_size, max_length=args.max_length, device=device,
            drop_truncated_sentences=args.drop_truncated_sentences, amp_dtype=amp_dtype,
        )
        unseen_mats = None
        if unseen_cfs:
            unseen_mats = extract_pair_diff_matrices(
                unseen_humans, unseen_cfs, tokenizer, encoder,
                batch_size=args.batch_size, max_length=args.max_length, device=device,
                drop_truncated_sentences=args.drop_truncated_sentences, amp_dtype=amp_dtype,
            ) or None
    if not seen_mats:
        raise ValueError("No paired seen-generator examples found in train split for geometry proof")

    hidden_dim = next(iter(seen_mats.values())).shape[1]
    ranks_list = list(args.ranks) if args.ranks else [args.rank]
    centers_list = [c == "centered" for c in args.centers] if args.centers else [args.center_gips]
    is_sweep = (args.ranks is not None) or (args.centers is not None)
    data_min_rows = min(m.shape[0] for m in seen_mats.values())

    def _emit_layerwise_summary(req_r: int, center_flag: bool) -> None:
        if not seen_by_layer:
            return
        eff_r = min(req_r, hidden_dim, data_min_rows)
        c_lbl = "centered" if center_flag else "uncentered"
        layer_bases: Dict[int, np.ndarray] = {}
        head_basis: np.ndarray | None = None
        lw_lines = [
            f"# Layer-Wise GIPS Geometry Proof (`{args.encoder_model}`, rank={eff_r}, centered={center_flag})",
            "",
            "| Layer Input | Role | Seen Mean Gain | Unseen Mean Gain | Mean Pairwise PA Reduction |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        lw_records: Dict[str, Any] = {}
        for li in layer_indices:
            s_mats = seen_by_layer[li]
            u_mats = unseen_by_layer[li] if unseen_by_layer else None
            b_li = compute_consensus_subspace(
                s_mats,
                rank=eff_r,
                center=center_flag,
                directional=bool(args.directional_gips),
                random_state=args.seed,
            )
            rep_li = analyze_subspace_geometry(
                s_mats, b_li, rank=eff_r, center=center_flag,
                directional=bool(args.directional_gips),
                unseen_diff_matrices=u_mats, n_random_trials=args.n_random_trials, random_state=args.seed,
            )
            if li == num_enc_layers:
                head_basis = b_li
                role = "Detector Head (`last_hidden_state`)"
            else:
                layer_bases[li] = b_li
                role = f"Backbone Layer {li} input"
            s_g = [v["gain_over_random"] for v in rep_li.get("seen_generators", {}).values()]
            u_g = [v["gain_over_random"] for v in rep_li.get("unseen_generators", {}).values()]
            pa_r = [v.get("angle_reduction_vs_random_deg", 0.0) for v in rep_li.get("pairwise_principal_angles", {}).values()]
            lw_lines.append(
                f"| `hidden_states[{li}]` | {role} | "
                f"**{float(np.mean(s_g)):.2f}x** | "
                f"**{float(np.mean(u_g)):.2f}x** | "
                f"**{float(np.mean(pa_r)):+.3f}°** |"
            )
            lw_records[str(li)] = rep_li
        assert head_basis is not None
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _save_layer_bases_npz(args.output_dir / f"layer_bases_r{req_r}_{c_lbl}.npz", head_basis, layer_bases)
        lw_lines.append("")
        (args.output_dir / "LAYER_WISE_GEOMETRY_SUMMARY.md").write_text("\n".join(lw_lines), encoding="utf-8")
        (args.output_dir / f"layer_wise_r{req_r}_{c_lbl}.json").write_text(
            json.dumps(lw_records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if not is_sweep:
        effective_rank = min(ranks_list[0], hidden_dim, data_min_rows)
        _save_single_geometry(
            seen_mats, unseen_mats,
            effective_rank=effective_rank, center=centers_list[0], args=args, out_dir=args.output_dir,
        )
        _emit_layerwise_summary(ranks_list[0], centers_list[0])
        LOGGER.info("Saved Geometry Proof artifacts to %s", args.output_dir)
        return 0

    sweep_lines = [
        f"# GIPS Geometry Sweep Summary (`{args.encoder_model}`)",
        "",
        "| Rank ($r$) | Centered | Random Baseline ($r/D$) | Seen Mean Gain | Unseen Mean Gain | Mean Pairwise PA Reduction |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for center_flag in centers_list:
        label = "centered" if center_flag else "uncentered"
        for req_rank in ranks_list:
            effective_rank = min(req_rank, hidden_dim, data_min_rows)
            sub_dir = args.output_dir / f"r{req_rank}_{label}"
            report = _save_single_geometry(
                seen_mats, unseen_mats,
                effective_rank=effective_rank, center=center_flag, args=args, out_dir=sub_dir,
            )
            _emit_layerwise_summary(req_rank, center_flag)
            seen_gains = [v["gain_over_random"] for v in report.get("seen_generators", {}).values()]
            unseen_gains = [v["gain_over_random"] for v in report.get("unseen_generators", {}).values()]
            pa_reds = [v.get("angle_reduction_vs_random_deg", 0.0) for v in report.get("pairwise_principal_angles", {}).values()]
            seen_str = f"{float(np.mean(seen_gains)):.2f}x" if seen_gains else "—"
            unseen_str = f"{float(np.mean(unseen_gains)):.2f}x" if unseen_gains else "—"
            pa_str = f"{float(np.mean(pa_reds)):+.3f}°" if pa_reds else "—"
            sweep_lines.append(
                f"| {effective_rank} | `{center_flag}` | `{report['random_subspace_baseline']:.5f}` | **{seen_str}** | **{unseen_str}** | **{pa_str}** |"
            )
    sweep_lines.append("")
    (args.output_dir / "GEOMETRY_SWEEP_SUMMARY.md").write_text("\n".join(sweep_lines), encoding="utf-8")
    LOGGER.info("Saved %d Geometry Proof sweep configs to %s", len(ranks_list) * len(centers_list), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
