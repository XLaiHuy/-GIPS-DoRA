#!/usr/bin/env python3
"""Reproducible Stage 4 & 5 experiment orchestrator for Kaggle/Colab pilots and GCP L4 full runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger("run_stage4_experiments")


@dataclass(frozen=True)
class GeometrySweepJob:
    run_id: str
    encoder_model: str
    ranks: Tuple[int, ...]
    centers: Tuple[bool, ...]
    batch_size: int
    adapt_backbone_layers: int = 0
    quantization: str = "none"
    directional_gips: bool = False


@dataclass(frozen=True)
class TrainEvalJob:
    run_id: str
    encoder_model: str
    adapter_mode: str
    adapt_backbone_layers: int
    center_gips: bool
    seed: int
    rank: int
    batch_size: int
    grad_accum_steps: int
    epochs: int
    patience: int
    cache_frozen_features: bool
    gips_reg_lambda: float = 0.5
    layer_aligned_gips: bool = True
    quantization: str = "none"
    eval_batch_size: Optional[int] = None
    learning_rate: float = 2e-4
    head_lr: Optional[float] = None
    min_epochs: int = 1
    directional_gips: bool = False
    anchor_schedule: str = "constant"
    anchor_min_ratio: float = 0.1
    anchor_warmup_ratio: float = 0.2
    sent_nhead: Optional[int | str] = None
    sent_norm_first: bool = False
    cleanup_latest_on_complete: bool = False


def build_profile_jobs(profile: str) -> tuple[List[GeometrySweepJob], List[TrainEvalJob]]:
    """Return ordered geometry-sweep and train+eval jobs for the selected profile."""
    if profile == "kaggle_pilot":
        encoder = "FacebookAI/xlm-roberta-base"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-base_sweep",
                encoder_model=encoder,
                ranks=(8, 16, 32),
                centers=(True, False),
                batch_size=32,
            )
        ]
        configs: List[Tuple[str, int, bool]] = [
            ("gips_dora", 0, True),
            ("gips_dora", 0, False),
            ("random_fixed_dora", 0, True),
            ("dora", 0, True),
            ("lora", 0, True),
            ("gips_dora", 4, True),
            ("dora", 4, True),
        ]
        train_jobs = [
            TrainEvalJob(
                run_id=f"xlmr-base_{mode}_L{layers}_{'centered' if center else 'uncentered'}_s{seed}",
                encoder_model=encoder,
                adapter_mode=mode,
                adapt_backbone_layers=layers,
                center_gips=center,
                seed=seed,
                rank=16,
                batch_size=32 if layers == 0 else 16,
                grad_accum_steps=1 if layers == 0 else 2,
                epochs=10,
                patience=3,
                cache_frozen_features=(layers == 0),
                layer_aligned_gips=False,
            )
            for seed in (42,)
            for mode, layers, center in configs
        ]
        return geom_jobs, train_jobs

    if profile == "kaggle_pilot_v2":
        encoder = "FacebookAI/xlm-roberta-base"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-base_layerwise_sweep",
                encoder_model=encoder,
                ranks=(16,),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
            )
        ]
        configs_v2: List[Tuple[str, int, bool, float, bool]] = [
            ("dora", 4, False, 0.0, False),
            ("gips_dora_soft", 4, False, 0.1, True),
            ("gips_dora", 4, False, 0.0, True),
            ("random_fixed_dora", 4, False, 0.0, False),
        ]
        train_jobs = [
            TrainEvalJob(
                run_id=f"xlmr-base_{mode}_L{layers}_{'centered' if center else 'uncentered'}_s{seed}",
                encoder_model=encoder,
                adapter_mode=mode,
                adapt_backbone_layers=layers,
                center_gips=center,
                seed=seed,
                rank=16,
                batch_size=16,
                grad_accum_steps=2,
                epochs=10,
                patience=3,
                cache_frozen_features=False,
                gips_reg_lambda=reg_lam,
                layer_aligned_gips=layer_aligned,
            )
            for seed in (42,)
            for mode, layers, center, reg_lam, layer_aligned in configs_v2
        ]
        return geom_jobs, train_jobs

    if profile == "kaggle_pilot_v2_tune":
        encoder = "FacebookAI/xlm-roberta-base"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-base_layerwise_sweep",
                encoder_model=encoder,
                ranks=(16,),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
            )
        ]
        configs_v2_tune: List[Tuple[str, str, int, bool, float, bool]] = [
            ("dora", "xlmr-base_dora_L4_uncentered_e12_s42", 4, False, 0.0, False),
            ("gips_dora_soft", "xlmr-base_gips_dora_soft_L4_uncentered_lam0p5_e12_s42", 4, False, 0.5, True),
            ("gips_dora_soft", "xlmr-base_gips_dora_soft_L4_uncentered_lam2p0_e12_s42", 4, False, 2.0, True),
        ]
        train_jobs = [
            TrainEvalJob(
                run_id=run_id,
                encoder_model=encoder,
                adapter_mode=mode,
                adapt_backbone_layers=layers,
                center_gips=center,
                seed=42,
                rank=16,
                batch_size=16,
                grad_accum_steps=2,
                epochs=12,
                patience=4,
                cache_frozen_features=False,
                gips_reg_lambda=reg_lam,
                layer_aligned_gips=layer_aligned,
            )
            for mode, run_id, layers, center, reg_lam, layer_aligned in configs_v2_tune
        ]
        return geom_jobs, train_jobs

    if profile == "gcp_full_xlmr":
        encoder = "FacebookAI/xlm-roberta-large"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-large_layerwise_sweep",
                encoder_model=encoder,
                ranks=(8, 16, 32),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
                quantization="none",
                directional_gips=True,
            )
        ]
        shared_xlmr = dict(
            encoder_model=encoder,
            adapt_backbone_layers=4,
            center_gips=False,
            rank=16,
            batch_size=16,
            grad_accum_steps=2,
            eval_batch_size=64,
            epochs=10,
            min_epochs=6,
            patience=3,
            learning_rate=2e-4,
            head_lr=1e-4,
            sent_nhead="auto",
            sent_norm_first=True,
            cache_frozen_features=False,
            quantization="none",
            cleanup_latest_on_complete=True,
        )
        train_jobs: List[TrainEvalJob] = []
        # 6 Flagship Multi-seed runs (DoRA vs Directional+Cosine GIPS-DoRA Soft lambda0=0.15)
        for seed in (42, 43, 44):
            train_jobs.append(TrainEvalJob(
                run_id=f"xlmr-large_dora_L4_s{seed}",
                adapter_mode="dora",
                seed=seed,
                gips_reg_lambda=0.0,
                layer_aligned_gips=False,
                **shared_xlmr,
            ))
            train_jobs.append(TrainEvalJob(
                run_id=f"xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s{seed}",
                adapter_mode="gips_dora_soft",
                seed=seed,
                gips_reg_lambda=0.15,
                layer_aligned_gips=True,
                directional_gips=True,
                anchor_schedule="cosine",
                **shared_xlmr,
            ))
        # 5 Architecture & Regularization ablations (seed 42)
        for mode, lay_align, is_dir in (
            ("lora", False, False),
            ("random_fixed_dora", False, False),
            ("gips_dora", True, True),
        ):
            train_jobs.append(TrainEvalJob(
                run_id=f"xlmr-large_{mode}_L4_s42",
                adapter_mode=mode,
                seed=42,
                gips_reg_lambda=0.0,
                layer_aligned_gips=lay_align,
                directional_gips=is_dir,
                **shared_xlmr,
            ))
        for lam_label, lam_val in (("0p0", 0.0), ("0p5", 0.5)):
            train_jobs.append(TrainEvalJob(
                run_id=f"xlmr-large_gips_dora_soft_L4_dir_cos_lam{lam_label}_s42",
                adapter_mode="gips_dora_soft",
                seed=42,
                gips_reg_lambda=lam_val,
                layer_aligned_gips=True,
                directional_gips=True,
                anchor_schedule="cosine",
                **shared_xlmr,
            ))
        # +2 Causal Isolation ablations (F10): Raw vs Directional (fixed cosine) and Constant vs Cosine (fixed directional)
        train_jobs.append(TrainEvalJob(
            run_id="xlmr-large_gips_dora_soft_L4_raw_cos_lam0p15_s42",
            adapter_mode="gips_dora_soft",
            seed=42,
            gips_reg_lambda=0.15,
            layer_aligned_gips=True,
            directional_gips=False,
            anchor_schedule="cosine",
            **shared_xlmr,
        ))
        train_jobs.append(TrainEvalJob(
            run_id="xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s42",
            adapter_mode="gips_dora_soft",
            seed=42,
            gips_reg_lambda=0.15,
            layer_aligned_gips=True,
            directional_gips=True,
            anchor_schedule="constant",
            **shared_xlmr,
        ))
        return geom_jobs, train_jobs

    if profile == "gcp_phase2b_xlmr_topup":
        encoder = "FacebookAI/xlm-roberta-large"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-large_layerwise_sweep",
                encoder_model=encoder,
                ranks=(8, 16, 32),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
                quantization="none",
                directional_gips=True,
            )
        ]
        shared_xlmr_2b = dict(
            encoder_model=encoder,
            adapt_backbone_layers=4,
            center_gips=False,
            rank=16,
            batch_size=16,
            grad_accum_steps=2,
            eval_batch_size=64,
            epochs=8,
            min_epochs=5,
            patience=3,
            learning_rate=2e-4,
            head_lr=1e-4,
            sent_nhead="auto",
            sent_norm_first=True,
            cache_frozen_features=False,
            quantization="none",
            cleanup_latest_on_complete=True,
        )
        train_jobs_2b: List[TrainEvalJob] = []
        for seed in (43, 44):
            train_jobs_2b.append(TrainEvalJob(
                run_id=f"xlmr-large_gips_dora_L4_s{seed}",
                adapter_mode="gips_dora",
                seed=seed,
                gips_reg_lambda=0.0,
                layer_aligned_gips=True,
                directional_gips=True,
                **shared_xlmr_2b,
            ))
            train_jobs_2b.append(TrainEvalJob(
                run_id=f"xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s{seed}",
                adapter_mode="gips_dora_soft",
                seed=seed,
                gips_reg_lambda=0.15,
                layer_aligned_gips=True,
                directional_gips=True,
                anchor_schedule="constant",
                **shared_xlmr_2b,
            ))
            train_jobs_2b.append(TrainEvalJob(
                run_id=f"xlmr-large_lora_L4_s{seed}",
                adapter_mode="lora",
                seed=seed,
                gips_reg_lambda=0.0,
                layer_aligned_gips=False,
                directional_gips=False,
                **shared_xlmr_2b,
            ))
        return geom_jobs, train_jobs_2b

    if profile == "gcp_phase2b_qwen_geom":
        encoder = "Qwen/Qwen2.5-3B"
        geom_jobs = [
            GeometrySweepJob(
                run_id="qwen25-3b_layerwise_sweep_r8_16_32",
                encoder_model=encoder,
                ranks=(8, 16, 32),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
                quantization="bf16",
                directional_gips=True,
            )
        ]
        return geom_jobs, []

    if profile == "gcp_full_qwen3b":
        encoder = "Qwen/Qwen2.5-3B"
        geom_jobs = [
            GeometrySweepJob(
                run_id="qwen25-3b_layerwise_sweep",
                encoder_model=encoder,
                ranks=(16,),
                centers=(False,),
                batch_size=32,
                adapt_backbone_layers=4,
                quantization="bf16",
                directional_gips=True,
            )
        ]
        shared_qwen = dict(
            encoder_model=encoder,
            adapt_backbone_layers=4,
            center_gips=False,
            rank=16,
            batch_size=16,
            grad_accum_steps=2,
            eval_batch_size=32,
            epochs=10,
            min_epochs=6,
            patience=3,
            learning_rate=1.5e-4,
            head_lr=7.5e-5,
            sent_nhead="auto",
            sent_norm_first=True,
            cache_frozen_features=False,
            cleanup_latest_on_complete=True,
        )
        train_jobs = []
        for seed in (42, 43, 44):
            train_jobs.append(TrainEvalJob(
                run_id=f"qwen25-3b_dora_L4_bf16_s{seed}",
                adapter_mode="dora",
                seed=seed,
                gips_reg_lambda=0.0,
                layer_aligned_gips=False,
                quantization="bf16",
                **shared_qwen,
            ))
            train_jobs.append(TrainEvalJob(
                run_id=f"qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s{seed}",
                adapter_mode="gips_dora_soft",
                seed=seed,
                gips_reg_lambda=0.15,
                layer_aligned_gips=True,
                directional_gips=True,
                anchor_schedule="cosine",
                quantization="bf16",
                **shared_qwen,
            ))
        for mode, lay_align, is_dir in (
            ("lora", False, False),
            ("random_fixed_dora", False, False),
            ("gips_dora", True, True),
        ):
            train_jobs.append(TrainEvalJob(
                run_id=f"qwen25-3b_{mode}_L4_bf16{'_dir' if is_dir else ''}_s42",
                adapter_mode=mode,
                seed=42,
                gips_reg_lambda=0.0,
                layer_aligned_gips=lay_align,
                directional_gips=is_dir,
                quantization="bf16",
                **shared_qwen,
            ))
        train_jobs.append(TrainEvalJob(
            run_id="qwen25-3b_gips_dora_soft_L4_nf4_dir_cos_lam0p15_s42",
            adapter_mode="gips_dora_soft",
            seed=42,
            gips_reg_lambda=0.15,
            layer_aligned_gips=True,
            directional_gips=True,
            anchor_schedule="cosine",
            quantization="nf4",
            **shared_qwen,
        ))
        return geom_jobs, train_jobs

    if profile == "kaggle_qwen3b_fallback":
        encoder = "Qwen/Qwen2.5-3B"
        geom_jobs = [
            GeometrySweepJob(
                run_id="qwen25-3b_layerwise_sweep",
                encoder_model=encoder,
                ranks=(16,),
                centers=(False,),
                batch_size=4,
                adapt_backbone_layers=4,
                quantization="nf4",
            )
        ]
        train_jobs = [
            TrainEvalJob(
                run_id="qwen25-3b_dora_L4_nf4_s42",
                encoder_model=encoder,
                adapter_mode="dora",
                adapt_backbone_layers=4,
                center_gips=False,
                seed=42,
                rank=16,
                batch_size=2,
                grad_accum_steps=16,
                epochs=10,
                patience=3,
                cache_frozen_features=False,
                gips_reg_lambda=0.0,
                layer_aligned_gips=False,
                quantization="nf4",
            ),
            TrainEvalJob(
                run_id="qwen25-3b_gips_dora_soft_L4_nf4_lam0p5_s42",
                encoder_model=encoder,
                adapter_mode="gips_dora_soft",
                adapt_backbone_layers=4,
                center_gips=False,
                seed=42,
                rank=16,
                batch_size=2,
                grad_accum_steps=16,
                epochs=10,
                patience=3,
                cache_frozen_features=False,
                gips_reg_lambda=0.5,
                layer_aligned_gips=True,
                quantization="nf4",
            ),
        ]
        return geom_jobs, train_jobs

    if profile == "gcp_full":
        encoder = "FacebookAI/xlm-roberta-large"
        geom_jobs = [
            GeometrySweepJob(
                run_id="xlmr-large_sweep",
                encoder_model=encoder,
                ranks=(8, 16, 32),
                centers=(True, False),
                batch_size=16,
                adapt_backbone_layers=4,
            )
        ]
        configs = [
            (mode, layers, True)
            for layers in (0, 4)
            for mode in ("gips_dora", "random_fixed_dora", "dora", "lora")
        ] + [
            ("gips_dora_soft", 4, False),
            ("gips_dora", 4, False),
        ]
        train_jobs = [
            TrainEvalJob(
                run_id=f"xlmr-large_{mode}_L{layers}_{'centered' if center else 'uncentered'}_s{seed}",
                encoder_model=encoder,
                adapter_mode=mode,
                adapt_backbone_layers=layers,
                center_gips=center,
                seed=seed,
                rank=16,
                batch_size=16 if layers == 0 else 8,
                grad_accum_steps=1 if layers == 0 else 2,
                epochs=10,
                patience=3,
                cache_frozen_features=(layers == 0),
                gips_reg_lambda=0.1 if mode == "gips_dora_soft" else 0.0,
                layer_aligned_gips=(layers > 0 and not center),
            )
            for mode, layers, center in configs
            for seed in (42, 43, 44)
        ]
        return geom_jobs, train_jobs

    raise ValueError(f"Unknown profile: {profile!r}")


def _resolve_input_path(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _resolve_output_root(output_root: Optional[Path], profile: str) -> Path:
    if output_root is not None:
        return output_root if output_root.is_absolute() else (Path.cwd() / output_root).resolve()
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir():
        return kaggle_working / "stage4_runs" / profile
    if profile in ("gcp_full_xlmr", "gcp_full_qwen3b"):
        sub = "xlmr_large" if profile == "gcp_full_xlmr" else "qwen25_3b"
        return (REPO_ROOT / "outputs" / "full_study_phase2" / sub).resolve()
    return (REPO_ROOT / "outputs" / "stage4_runs" / profile).resolve()


def _run_cmd(
    cmd: Sequence[str],
    *,
    dry_run: bool,
    gpu_id: Optional[int] = None,
    hf_offline: bool = False,
) -> None:
    printable = " ".join(str(part) for part in cmd)
    if gpu_id is not None:
        printable = f"[GPU:{gpu_id}] {printable}"
    if dry_run:
        print(f"[DRY-RUN] {printable}")
        return
    LOGGER.info("Executing: %s", printable)
    existing_pp = os.environ.get("PYTHONPATH", "")
    py_path = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": py_path,
        "TOKENIZERS_PARALLELISM": "true",
    }
    if hf_offline:
        env["HF_HUB_OFFLINE"] = "1"
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    subprocess.run(list(cmd), cwd=str(Path.cwd()), env=env, check=True)


def _detect_parallel_gpus(parallel_gpus: int, device: str) -> List[Optional[int]]:
    if device != "auto":
        return [None]
    try:
        import torch
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        n_gpus = 0
    if parallel_gpus > 0:
        if n_gpus >= 2:
            return list(range(min(parallel_gpus, n_gpus)))
        return [None]
    if n_gpus >= 2:
        return list(range(n_gpus))
    return [None]


def _package_reports_zip(output_root: Path, profile: str) -> Path:
    """Bundle all .md and .json reports under output_root into one downloadable archive."""
    output_root.mkdir(parents=True, exist_ok=True)
    zip_path = output_root / f"{profile}_reports.zip"
    tmp_zip = output_root / f"{profile}_reports.zip.tmp"
    report_files = sorted(
        p for p in output_root.rglob("*")
        if p.is_file() and p.suffix in {".md", ".json"}
    )
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in report_files:
            zf.write(path, arcname=path.relative_to(output_root).as_posix())
    os.replace(tmp_zip, zip_path)
    return zip_path


def _print_markdown_highlights(output_root: Path) -> None:
    candidates: List[Path] = [
        output_root / "geometry" / "GEOMETRY_SWEEP_SUMMARY.md",
        output_root / "geometry" / "LAYER_WISE_GEOMETRY_SUMMARY.md",
        output_root / "geometry" / "r16_centered" / "GEOMETRY_PROOF_REPORT.md",
        output_root / "geometry" / "r16_uncentered" / "GEOMETRY_PROOF_REPORT.md",
        output_root / "PAPER_RESULTS_SUMMARY.md",
    ]
    for md_path in candidates:
        if md_path.is_file():
            print(f"\n===== {md_path} =====\n")
            print(md_path.read_text(encoding="utf-8"))


def _is_training_complete(run_dir: Path, job: Optional[TrainEvalJob] = None) -> bool:
    manifest_path = run_dir / "training_manifest.json"
    ckpt_path = run_dir / "checkpoint.pt"
    if not manifest_path.is_file() or not ckpt_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not bool(manifest.get("completed", True)):
            return False
        if job is not None:
            cfg = manifest.get("config", {})
            if cfg.get("encoder_model") != job.encoder_model or cfg.get("adapter_mode") != job.adapter_mode:
                return False
            if str(cfg.get("quantization", "none")) != str(job.quantization):
                return False
            if bool(cfg.get("directional_gips", False)) != bool(job.directional_gips):
                return False
            if str(cfg.get("anchor_schedule", "constant")) != str(job.anchor_schedule):
                return False
            if bool(cfg.get("sent_norm_first", False)) != bool(job.sent_norm_first):
                return False
            if job.adapter_mode == "gips_dora_soft" and float(cfg.get("gips_reg_lambda", -1.0)) != float(job.gips_reg_lambda):
                return False
            if int(cfg.get("epochs_requested", -1)) != int(job.epochs):
                return False
            if int(cfg.get("min_epochs", 1)) != int(job.min_epochs):
                return False
            if int(cfg.get("patience", 3)) != int(job.patience):
                return False
        return True
    except Exception:
        return False


def _is_eval_complete(run_dir: Path) -> bool:
    eval_path = run_dir / "eval" / "eval_report.json"
    manifest_path = run_dir / "training_manifest.json"
    if not eval_path.is_file() or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(eval_path.read_text(encoding="utf-8"))
        if int(report.get("evaluation_protocol_version", 1)) < 2:
            return False
        if report.get("probability_mode") != "crf_marginals":
            return False
        expected_sig = (manifest.get("config") or {}).get("experiment_signature")
        if expected_sig and report.get("experiment_signature") != expected_sig:
            return False
        return True
    except Exception:
        return False


def aggregate_paper_results(output_root: Path) -> Dict[str, Any]:
    """Aggregate completed eval_report.json files into Mean +/- Std tables grouped by config."""
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for eval_path in sorted(output_root.glob("runs/*/eval/eval_report.json")):
        run_dir = eval_path.parent.parent
        manifest_path = run_dir / "training_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_report = json.loads(eval_path.read_text(encoding="utf-8"))
        cfg = manifest.get("config", {})
        mode_str = str(cfg.get("adapter_mode", ""))
        reg_lam = float(cfg.get("gips_reg_lambda", 0.0)) if mode_str == "gips_dora_soft" else 0.0
        quant_str = str(cfg.get("quantization", "none"))
        key = (
            str(cfg.get("encoder_model", "")),
            mode_str,
            int(cfg.get("adapt_backbone_layers", 0)),
            bool(cfg.get("center_gips", False)),
            reg_lam,
            quant_str,
            bool(cfg.get("directional_gips", False)),
            str(cfg.get("anchor_schedule", "constant")),
        )
        ov = eval_report.get("overall", {})
        hyb = eval_report.get("hybrid_segmentation", {}).get("overall", {})
        gs = eval_report.get("per_generator_summary", {})
        groups[key].append({
            "run_dir": str(run_dir),
            "seed": cfg.get("seed"),
            "best_epoch": manifest.get("best_epoch"),
            "best_dev_macro_f1": manifest.get("best_dev_macro_f1"),
            "overall_macro_f1": ov.get("macro_f1"),
            "overall_auroc": ov.get("auroc"),
            "unseen_mean_macro_f1": gs.get("macro_f1", {}).get("mean"),
            "hybrid_exact_boundary_f1": hyb.get("exact_boundary_f1"),
            "hybrid_slack_boundary_f1": hyb.get("slack_boundary_f1"),
            "hybrid_windowdiff": hyb.get("windowdiff"),
            "hybrid_ai_ratio_g_mae": hyb.get("ai_ratio_g_mae"),
            "hybrid_ai_ratio_assisted_mae": hyb.get("ai_ratio_assisted_mae"),
        })

    metric_keys = (
        "best_dev_macro_f1",
        "overall_macro_f1",
        "overall_auroc",
        "unseen_mean_macro_f1",
        "hybrid_exact_boundary_f1",
        "hybrid_slack_boundary_f1",
        "hybrid_windowdiff",
        "hybrid_ai_ratio_g_mae",
        "hybrid_ai_ratio_assisted_mae",
    )
    summarized: List[Dict[str, Any]] = []
    for (enc, mode, layers, center, reg_lam, quant_str, is_dir, sched), rows in sorted(groups.items()):
        entry: Dict[str, Any] = {
            "encoder_model": enc,
            "adapter_mode": mode,
            "adapt_backbone_layers": layers,
            "center_gips": center,
            "gips_reg_lambda": reg_lam,
            "quantization": quant_str,
            "directional_gips": is_dir,
            "anchor_schedule": sched,
            "n_seeds": len(rows),
            "seeds": [r["seed"] for r in rows],
            "metrics": {},
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in rows if r.get(mk) is not None]
            if vals:
                entry["metrics"][mk] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }
        summarized.append(entry)

    payload = {"output_root": str(output_root), "groups": summarized}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "PAPER_RESULTS_SUMMARY.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Stage 4 & 5 Aggregated Paper Results Summary",
        "",
        "| Backbone | Adapter Mode | Quant | Lambda | Layers | Center | Seeds | Unseen Mean F1 | Overall F1 | AUROC | Exact Bnd F1 | Slack Bnd F1 | WindowDiff | AI-Ratio (G) MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def _fmt(m: Dict[str, Any], k: str) -> str:
        item = m.get(k)
        if not item:
            return "—"
        return f"{item['mean']:.4f} ± {item['std']:.4f}" if item["std"] > 0 else f"{item['mean']:.4f}"

    for entry in summarized:
        m = entry["metrics"]
        lam_cell = f"{entry['gips_reg_lambda']:g}" if entry["adapter_mode"] == "gips_dora_soft" else "—"
        quant_cell = entry.get("quantization", "none")
        mode_disp = entry["adapter_mode"]
        if mode_disp == "gips_dora_soft":
            mode_disp = f"{mode_disp} ({'dir' if entry.get('directional_gips') else 'raw'}/{entry.get('anchor_schedule', 'constant')})"
        lines.append(
            f"| `{entry['encoder_model']}` | `{mode_disp}` | `{quant_cell}` | {lam_cell} | {entry['adapt_backbone_layers']} | "
            f"`{entry['center_gips']}` | {entry['n_seeds']} | "
            f"{_fmt(m, 'unseen_mean_macro_f1')} | {_fmt(m, 'overall_macro_f1')} | {_fmt(m, 'overall_auroc')} | "
            f"{_fmt(m, 'hybrid_exact_boundary_f1')} | {_fmt(m, 'hybrid_slack_boundary_f1')} | "
            f"{_fmt(m, 'hybrid_windowdiff')} | {_fmt(m, 'hybrid_ai_ratio_g_mae')} |"
        )
    lines.append("")
    (output_root / "PAPER_RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=[
            "kaggle_pilot",
            "kaggle_pilot_v2",
            "kaggle_pilot_v2_tune",
            "kaggle_qwen3b_fallback",
            "gcp_full",
            "gcp_full_xlmr",
            "gcp_full_qwen3b",
            "gcp_phase2b_xlmr_topup",
            "gcp_phase2b_qwen_geom",
        ],
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Writable output directory (auto-selects /kaggle/working/stage4_runs/<profile> on Kaggle)",
    )
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan.json"))
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument(
        "--counterfactual-file",
        type=Path,
        default=Path("data/counterfactual_stage2_v2/counterfactual_records.jsonl"),
    )
    parser.add_argument(
        "--hybrid-file",
        type=Path,
        default=Path("data/hybrid_stage2_v3/hybrid_sequences.jsonl"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--parallel-gpus",
        type=int,
        default=0,
        help="0 = auto-detect (runs 2 workers in parallel on >=2 GPUs like Kaggle T4 x2; 1 = sequential)",
    )
    parser.add_argument("--only-geometry", action="store_true")
    parser.add_argument("--skip-geometry", action="store_true")
    parser.add_argument(
        "--package-reports",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack all .md and .json reports into <output-root>/<profile>_reports.zip (default: True)",
    )
    parser.add_argument("--prefix-cache-dir", type=Path, default=None)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--min-epochs-override", type=int, default=None)
    parser.add_argument("--qwen-batch-size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def _run_train_and_eval_job(
    job: TrainEvalJob,
    *,
    job_idx: int,
    total_jobs: int,
    py: str,
    train_script: str,
    eval_script: str,
    human_splits_dir: Path,
    counterfactual_file: Path,
    hybrid_file: Path,
    seen_models: Sequence[str],
    unseen_models: Sequence[str],
    output_root: Path,
    device_arg: str,
    skip_geometry: bool,
    dry_run: bool,
    gpu_id: Optional[int] = None,
    hf_offline: bool = False,
    prefix_cache_dir: Optional[Path] = None,
) -> None:
    t0 = time.perf_counter()
    gpu_tag = f" [GPU:{gpu_id}]" if gpu_id is not None else ""
    if not dry_run:
        LOGGER.info("[%d/%d]%s Starting %s", job_idx, total_jobs, gpu_tag, job.run_id)
    effective_device = "cuda:0" if gpu_id is not None else device_arg
    run_dir = output_root / "runs" / job.run_id
    enc_low = job.encoder_model.lower()
    default_eval_bs = 32 if any(tok in enc_low for tok in ("3b", "4b", "7b", "qwen", "llama")) else 64
    eval_batch_size = int(job.eval_batch_size) if job.eval_batch_size is not None else max(job.batch_size, default_eval_bs)

    if _is_training_complete(run_dir, job):
        LOGGER.info("Skipping completed training job: %s", job.run_id)
    else:
        cmd = [
            py,
            train_script,
            "--encoder-model", job.encoder_model,
            "--human-splits-dir", str(human_splits_dir),
            "--counterfactual-files", str(counterfactual_file),
            "--hybrid-files", str(hybrid_file),
            "--train-generator-models", *seen_models,
            "--test-generator-models", *unseen_models,
            "--output-dir", str(run_dir),
            "--rank", str(job.rank),
            "--batch-size", str(job.batch_size),
            "--eval-batch-size", str(eval_batch_size),
            "--grad-accum-steps", str(job.grad_accum_steps),
            "--epochs", str(job.epochs),
            "--min-epochs", str(job.min_epochs),
            "--patience", str(job.patience),
            "--learning-rate", str(job.learning_rate),
            "--seed", str(job.seed),
            "--device", effective_device,
            "--amp", "auto",
            "--lr-scheduler", "cosine",
            "--warmup-ratio", "0.1",
            "--weight-decay", "0.01",
            "--adapt-backbone-layers", str(job.adapt_backbone_layers),
            "--adapter-mode", job.adapter_mode,
            "--anchor-schedule", str(job.anchor_schedule),
            "--anchor-min-ratio", str(job.anchor_min_ratio),
            "--anchor-warmup-ratio", str(job.anchor_warmup_ratio),
            "--balance-classes",
            "--drop-truncated-sentences",
            "--skip-test-eval",
        ]
        if job.head_lr is not None:
            cmd.extend(["--head-lr", str(job.head_lr)])
        if job.sent_nhead is not None:
            cmd.extend(["--sent-nhead", str(job.sent_nhead)])
        cmd.append("--sent-norm-first" if job.sent_norm_first else "--no-sent-norm-first")
        cmd.append("--directional-gips" if job.directional_gips else "--no-directional-gips")
        if job.cleanup_latest_on_complete:
            cmd.append("--cleanup-latest-on-complete")
        if prefix_cache_dir is not None and job.adapt_backbone_layers > 0:
            cmd.extend(["--prefix-cache-dir", str(prefix_cache_dir)])
        if job.quantization != "none":
            cmd.extend(["--quantization", job.quantization])
        if job.center_gips:
            cmd.append("--center-gips")
        if job.cache_frozen_features:
            cmd.append("--cache-frozen-features")
        if job.adapter_mode in ("gips_dora", "gips_dora_soft"):
            cmd.extend(["--gips-reg-lambda", str(job.gips_reg_lambda)])
            cmd.append("--layer-aligned-gips" if job.layer_aligned_gips else "--no-layer-aligned-gips")
            center_label = "centered" if job.center_gips else "uncentered"
            dir_tag = "dir" if job.directional_gips else "raw"
            if job.layer_aligned_gips and job.adapt_backbone_layers > 0:
                candidate_module_bases = output_root / "geometry" / f"module_bases_r{job.rank}_{center_label}_{dir_tag}_{job.quantization}.npz"
                cmd.extend(["--gips-module-bases-path", str(candidate_module_bases)])
            else:
                candidate_basis = output_root / "geometry" / f"r{job.rank}_{center_label}" / "q_gips_basis.npy"
                if candidate_basis.is_file() or (dry_run and not skip_geometry):
                    cmd.extend(["--gips-basis-path", str(candidate_basis)])
        has_resume = (run_dir / "latest_checkpoint.pt").is_file() and (
            job.adapter_mode not in ("gips_dora", "gips_dora_soft") or (run_dir / "gips_basis.npy").is_file()
        )
        if has_resume:
            cmd.append("--resume")
        _run_cmd(cmd, dry_run=dry_run, gpu_id=gpu_id, hf_offline=hf_offline)

    eval_dir = run_dir / "eval"
    if _is_eval_complete(run_dir):
        LOGGER.info("Skipping completed evaluation for: %s", job.run_id)
    else:
        eval_cmd = [
            py,
            eval_script,
            "--checkpoint", str(run_dir / "checkpoint.pt"),
            "--human-splits-dir", str(human_splits_dir),
            "--counterfactual-files", str(counterfactual_file),
            "--hybrid-files", str(hybrid_file),
            "--split", "test",
            "--generator-models", *unseen_models,
            "--batch-size", str(eval_batch_size),
            "--device", effective_device,
            "--amp", "auto",
            "--drop-truncated-sentences",
            "--output-dir", str(eval_dir),
        ]
        if prefix_cache_dir is not None and job.adapt_backbone_layers > 0:
            eval_cmd.extend(["--prefix-cache-dir", str(prefix_cache_dir)])
        _run_cmd(eval_cmd, dry_run=dry_run, gpu_id=gpu_id, hf_offline=hf_offline)
    if not dry_run:
        LOGGER.info("[%d/%d]%s Finished %s (%.1fs)", job_idx, total_jobs, gpu_tag, job.run_id, time.perf_counter() - t0)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    plan_path = _resolve_input_path(args.plan)
    human_splits_dir = _resolve_input_path(args.human_splits_dir)
    counterfactual_file = _resolve_input_path(args.counterfactual_file)
    hybrid_file = _resolve_input_path(args.hybrid_file)
    output_root = _resolve_output_root(args.output_root, args.profile)

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seen_models: List[str] = list(plan["seen_models"])
    unseen_models: List[str] = list(plan["unseen_models"])

    geom_script = str((REPO_ROOT / "scripts" / "analyze_gips_geometry.py").resolve())
    train_script = str((REPO_ROOT / "scripts" / "train_gips_dora.py").resolve())
    eval_script = str((REPO_ROOT / "scripts" / "evaluate_detector.py").resolve())

    geom_jobs, train_jobs = build_profile_jobs(args.profile)
    if args.epochs_override is not None or args.min_epochs_override is not None or args.qwen_batch_size is not None:
        updated_jobs: List[TrainEvalJob] = []
        for j in train_jobs:
            ep = int(args.epochs_override) if args.epochs_override is not None else j.epochs
            mep = int(args.min_epochs_override) if args.min_epochs_override is not None else j.min_epochs
            bs, accum = j.batch_size, j.grad_accum_steps
            if args.qwen_batch_size is not None and "qwen" in j.encoder_model.lower():
                eff_bs = bs * accum
                bs = int(args.qwen_batch_size)
                accum = max(1, eff_bs // bs)
            updated_jobs.append(TrainEvalJob(**{
                **j.__dict__,
                "epochs": ep,
                "min_epochs": min(mep, ep),
                "batch_size": bs,
                "grad_accum_steps": accum,
            }))
        train_jobs = updated_jobs
    py = sys.executable

    geometry_ran_successfully = False
    if not args.skip_geometry:
        geom_out = output_root / "geometry"
        for job in geom_jobs:
            expected_files = [
                geom_out / f"r{r}_{'centered' if c else 'uncentered'}" / "geometry_proof.json"
                for c in job.centers
                for r in job.ranks
            ]
            if all(p.is_file() for p in expected_files):
                LOGGER.info("Skipping completed geometry sweep: %s", job.run_id)
                continue
            center_flags = ["centered" if c else "uncentered" for c in job.centers]
            cmd = [
                py,
                geom_script,
                "--encoder-model", job.encoder_model,
                "--human-splits-dir", str(human_splits_dir),
                "--counterfactual-files", str(counterfactual_file),
                "--seen-models", *seen_models,
                "--unseen-models", *unseen_models,
                "--ranks", *(str(r) for r in job.ranks),
                "--centers", *center_flags,
                "--amp", "auto",
                "--drop-truncated-sentences",
                "--adapt-backbone-layers", str(job.adapt_backbone_layers),
                "--batch-size", str(job.batch_size),
                "--device", args.device,
                "--output-dir", str(geom_out),
            ]
            cmd.append("--directional-gips" if job.directional_gips else "--no-directional-gips")
            if job.quantization != "none":
                cmd.extend(["--quantization", job.quantization])
            _run_cmd(cmd, dry_run=args.dry_run)
            if not args.dry_run:
                geometry_ran_successfully = True

    if not args.only_geometry:
        gpu_workers = [None] if args.dry_run else _detect_parallel_gpus(args.parallel_gpus, args.device)
        if len(gpu_workers) > 1:
            LOGGER.info("Detected %d GPUs (%s): executing %d train+eval jobs in parallel", len(gpu_workers), gpu_workers, len(train_jobs))
            gpu_queue: queue.Queue[Optional[int]] = queue.Queue()
            for gid in gpu_workers:
                gpu_queue.put(gid)

            def _worker(item: Tuple[int, TrainEvalJob]) -> None:
                job_idx, job = item
                gid = gpu_queue.get()
                try:
                    _run_train_and_eval_job(
                        job,
                        job_idx=job_idx,
                        total_jobs=len(train_jobs),
                        py=py,
                        train_script=train_script,
                        eval_script=eval_script,
                        human_splits_dir=human_splits_dir,
                        counterfactual_file=counterfactual_file,
                        hybrid_file=hybrid_file,
                        seen_models=seen_models,
                        unseen_models=unseen_models,
                        output_root=output_root,
                        device_arg=args.device,
                        skip_geometry=args.skip_geometry,
                        dry_run=args.dry_run,
                        gpu_id=gid,
                        hf_offline=geometry_ran_successfully,
                        prefix_cache_dir=args.prefix_cache_dir,
                    )
                finally:
                    gpu_queue.put(gid)

            with ThreadPoolExecutor(max_workers=len(gpu_workers)) as pool:
                futures = [pool.submit(_worker, (idx, job)) for idx, job in enumerate(train_jobs, start=1)]
                for fut in as_completed(futures):
                    fut.result()
        else:
            for idx, job in enumerate(train_jobs, start=1):
                _run_train_and_eval_job(
                    job,
                    job_idx=idx,
                    total_jobs=len(train_jobs),
                    py=py,
                    train_script=train_script,
                    eval_script=eval_script,
                    human_splits_dir=human_splits_dir,
                    counterfactual_file=counterfactual_file,
                    hybrid_file=hybrid_file,
                    seen_models=seen_models,
                    unseen_models=unseen_models,
                    output_root=output_root,
                    device_arg=args.device,
                    skip_geometry=args.skip_geometry,
                    dry_run=args.dry_run,
                    gpu_id=None,
                    hf_offline=geometry_ran_successfully,
                    prefix_cache_dir=args.prefix_cache_dir,
                )

    if not args.dry_run:
        aggregated_groups = 0
        if not args.only_geometry:
            summary = aggregate_paper_results(output_root)
            aggregated_groups = len(summary["groups"])
        reports_zip = _package_reports_zip(output_root, args.profile) if args.package_reports else None
        kaggle_working = Path("/kaggle/working")
        if reports_zip is not None and kaggle_working.is_dir() and reports_zip.parent != kaggle_working:
            shutil.copy2(reports_zip, kaggle_working / reports_zip.name)
        _print_markdown_highlights(output_root)
        print(json.dumps({
            "profile": args.profile,
            "output_root": str(output_root),
            "aggregated_groups": aggregated_groups,
            "summary_markdown": str(output_root / "PAPER_RESULTS_SUMMARY.md") if not args.only_geometry else None,
            "reports_zip": str(reports_zip) if reports_zip else None,
        }, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({
            "profile": args.profile,
            "output_root": str(output_root),
            "geometry_jobs": 0 if args.skip_geometry else len(geom_jobs),
            "train_eval_jobs": 0 if args.only_geometry else len(train_jobs),
        }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
