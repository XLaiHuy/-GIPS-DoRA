#!/usr/bin/env python3
"""Gate 1 Cached L4 Benchmark: verify cached/standalone parity, Qwen VRAM, baselines, and 32-run budget."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import gzip
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_detector import evaluate_checkpoint  # noqa: E402
from src.models.baselines import SentenceTfidfSvmDetector, train_neural_baseline  # noqa: E402
from src.models.detector import GIPSDoRADetector  # noqa: E402
from src.models.dora import inject_gips_dora_into_backbone  # noqa: E402
from src.training.gips_pipeline import (  # noqa: E402
    _enable_cuda_fast_math,
    _encode_batch,
    _resolve_amp_dtype,
    _sentence_char_spans,
    _stratified_subsample,
    _tokenize_with_offsets,
    load_hf_tokenizer_and_backbone,
    load_split_examples,
    load_text_pipeline,
    resolve_effective_max_length,
    resolve_sent_nhead,
    train_gips_dora,
)
from src.training.prefix_cache import (  # noqa: E402
    SuffixBackboneRunner,
    ensure_split_prefix_cache,
    set_backbone_adapter_train_mode,
    verify_split_backbone_parity,
)

LOGGER = logging.getLogger("gate1_benchmark")


def _bench_nvme(nvme_dir: Path) -> Dict[str, Any]:
    nvme_dir.mkdir(parents=True, exist_ok=True)
    probe_file = nvme_dir / "_nvme_io_probe.bin"
    size_bytes = 512 * 1024 * 1024  # 512 MiB
    buf = os.urandom(1024 * 1024)
    t0 = time.perf_counter()
    with probe_file.open("wb") as f:
        for _ in range(512):
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    write_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with probe_file.open("rb") as f:
        while f.read(4 * 1024 * 1024):
            pass
    read_s = time.perf_counter() - t1
    probe_file.unlink(missing_ok=True)
    return {
        "nvme_mounted": os.path.ismount("/mnt/nvme"),
        "free_gib": round(shutil.disk_usage(nvme_dir).free / (1024**3), 2),
        "write_mb_s": round((size_bytes / (1024 * 1024)) / max(1e-6, write_s), 1),
        "read_mb_s": round((size_bytes / (1024 * 1024)) / max(1e-6, read_s), 1),
    }


def _build_paired_smoke_dataset(
    smoke_root: Path,
    human_splits_dir: Path,
    cf_file: Path,
    hybrid_file: Path,
    plan: Dict[str, Any],
) -> tuple[Path, Path, Path]:
    """Create a source-paired smoke subset preserving all 5 seen + 9 unseen models."""
    seen = set(plan["seen_models"])
    unseen = set(plan["unseen_models"])
    cf_by_split_model: Dict[str, Dict[str, list[dict[str, Any]]]] = {
        "train": defaultdict(list),
        "dev": defaultdict(list),
        "test": defaultdict(list),
    }
    with cf_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("completion_status") != "complete":
                continue
            sp = str(rec.get("split", ""))
            model = str(rec.get("model_name") or rec.get("generator_model") or "")
            if (sp in ("train", "dev") and model in seen) or (sp == "test" and model in unseen):
                cf_by_split_model[sp][model].append(rec)

    selected_cf: list[dict[str, Any]] = []
    needed_sources: Dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}
    for sp, models, cap in (
        ("train", sorted(seen), 18),
        ("dev", sorted(seen), 6),
        ("test", sorted(unseen), 6),
    ):
        for model in models:
            rows = cf_by_split_model[sp][model]
            p_rows = [r for r in rows if r.get("label_type") == "P"][: cap // 2]
            g_rows = [r for r in rows if r.get("label_type") == "G"][: cap - len(p_rows)]
            picked = p_rows + g_rows
            if not picked:
                raise RuntimeError(f"Smoke subset missing counterfactuals for split={sp}, model={model}")
            selected_cf.extend(picked)
            for rec in picked:
                needed_sources[sp].add(str(rec.get("source_passage_id") or rec.get("source_chunk_id")))

    splits_out = smoke_root / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "dev", "test"):
        src_path = human_splits_dir / f"{sp}.jsonl.gz"
        dst_path = splits_out / f"{sp}.jsonl.gz"
        with gzip.open(src_path, "rt", encoding="utf-8") as fin, gzip.open(dst_path, "wt", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec.get("chunk_id") or rec.get("passage_id") or "")
                if pid in needed_sources[sp]:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cf_out = smoke_root / "cf_smoke.jsonl"
    cf_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected_cf),
        encoding="utf-8",
    )

    hybrid_counts = {"train": 0, "dev": 0, "test": 0}
    selected_hybrids: list[str] = []
    with hybrid_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            sp = str(rec.get("split", ""))
            if sp not in needed_sources or hybrid_counts[sp] >= 16:
                continue
            model = str(rec.get("model_name") or "")
            allowed = seen if sp in ("train", "dev") else unseen
            src_id = str(rec.get("source_passage_id") or "")
            if model in allowed and src_id in needed_sources[sp]:
                selected_hybrids.append(json.dumps(rec, ensure_ascii=False) + "\n")
                hybrid_counts[sp] += 1
    hyb_out = smoke_root / "hybrid_smoke.jsonl"
    hyb_out.write_text("".join(selected_hybrids), encoding="utf-8")
    LOGGER.info(
        "Built paired smoke dataset: cf=%d hybrids=%s sources=%s",
        len(selected_cf),
        hybrid_counts,
        {k: len(v) for k, v in needed_sources.items()},
    )
    return splits_out, cf_out, hyb_out


def _bench_backbone_cached_and_parity(
    *,
    encoder_model: str,
    quantization: str,
    batch_sizes_to_probe: List[int],
    train_subset: list,
    dev_subset: list,
    test_subset: list,
    plan: Dict[str, Any],
    cache_root: Path,
    human_splits_dir: Path,
    cf_file: Path,
    hybrid_file: Path,
    device: torch.device,
) -> Dict[str, Any]:
    LOGGER.info("=== Benchmarking %s (quant=%s) ===", encoder_model, quantization)
    tokenizer, encoder = load_hf_tokenizer_and_backbone(
        encoder_model, device=device, quantization=quantization
    )
    amp_dtype = _resolve_amp_dtype(device, "auto")
    max_len = resolve_effective_max_length(encoder.config, 512)
    hidden_dim_val = getattr(encoder.config, "hidden_size", None)
    if hidden_dim_val is None:
        hidden_dim_val = getattr(encoder.config, "d_model")
    hidden_dim = int(hidden_dim_val)

    parity_static = verify_split_backbone_parity(
        encoder,
        tokenizer,
        adapt_backbone_layers=4,
        device=device,
        amp_dtype=amp_dtype,
        tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
        max_length=max_len,
    )

    with tempfile.TemporaryDirectory(dir=str(cache_root)) as tmp_cache_str:
        tmp_cache = Path(tmp_cache_str)
        # Measure cached prefix build throughput on stratified subsets
        t_build0 = time.perf_counter()
        train_rdr, probe, train_info = ensure_split_prefix_cache(
            cache_root=tmp_cache,
            split_name="train",
            examples=train_subset,
            tokenizer=tokenizer,
            encoder=encoder,
            encoder_model=encoder_model,
            quantization=quantization,
            adapt_backbone_layers=4,
            max_length=max_len,
            batch_size=32,
            device=device,
            drop_truncated_sentences=True,
            amp_dtype=amp_dtype,
            tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
            span_fn=_sentence_char_spans,
        )
        dev_rdr, _, _ = ensure_split_prefix_cache(
            cache_root=tmp_cache,
            split_name="dev",
            examples=dev_subset,
            tokenizer=tokenizer,
            encoder=encoder,
            encoder_model=encoder_model,
            quantization=quantization,
            adapt_backbone_layers=4,
            max_length=max_len,
            batch_size=32,
            device=device,
            drop_truncated_sentences=True,
            amp_dtype=amp_dtype,
            tokenize_fn=lambda tok, txts, ml: _tokenize_with_offsets(tok, txts, max_length=ml),
            span_fn=_sentence_char_spans,
        )
        build_elapsed = time.perf_counter() - t_build0
        build_seqs_per_s = (len(train_subset) + len(dev_subset)) / max(1e-6, build_elapsed)

        # Verify longest real batches VRAM + end-to-end cached vs standalone emission/marginal/grad parity
        inject_gips_dora_into_backbone(
            encoder, None, rank=16, num_layers=4, adapter_mode="dora", seed=42
        )
        if quantization != "nf4":
            encoder.to(device)
        detector = GIPSDoRADetector(
            hidden_dim=hidden_dim,
            rank=16,
            num_tags=3,
            adapter_mode="dora",
            adapter_seed=42,
            sent_nhead=resolve_sent_nhead(hidden_dim, "auto"),
            sent_norm_first=True,
        ).to(device)
        suffix_runner = SuffixBackboneRunner(encoder, probe, adapt_backbone_layers=4)
        longest_train = sorted(train_subset, key=lambda x: len(x.text), reverse=True)

        # Cached vs standalone logit + CRF marginal + suffix grad parity on mixed-length padded batch
        mixed_batch = [longest_train[0], longest_train[-1]]
        set_backbone_adapter_train_mode(encoder, 4)
        detector.eval()
        encoder.eval()
        amp_enabled = amp_dtype is not None and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            emb_full, spans_f, lbls_f, mask_f, _ = _encode_batch(
                mixed_batch, tokenizer, encoder, max_length=max_len, device=device,
                include_labels=True, require_encoder_grad=True, drop_truncated_sentences=True, amp_dtype=amp_dtype,
            )
            out_full = detector(emb_full, spans_f, labels=lbls_f, mask=mask_f)
            marg_full = detector.crf.marginal_probabilities(out_full.emissions.float(), mask_f)
            grad_full = torch.autograd.grad(
                out_full.loss,
                [p for p in encoder.parameters() if p.requires_grad][0],
                retain_graph=False,
            )[0].detach()

            cached_h, lengths, spans_c, lbls_c, mask_c, _, _, _ = train_rdr.fetch_batch(mixed_batch, device)
            emb_suf = suffix_runner.forward_suffix(cached_h, lengths, require_grad=True, amp_dtype=amp_dtype)
            out_suf = detector(emb_suf, spans_c, labels=lbls_c, mask=mask_c)
            marg_suf = detector.crf.marginal_probabilities(out_suf.emissions.float(), mask_c)
            grad_suf = torch.autograd.grad(
                out_suf.loss,
                [p for p in encoder.parameters() if p.requires_grad][0],
                retain_graph=False,
            )[0].detach()

        marginal_max_diff = float((marg_full - marg_suf).abs().max().item())
        grad_max_diff = float((grad_full - grad_suf).abs().max().item())

        vram_results: Dict[str, Any] = {}
        eval_bs = 32 if "qwen" in encoder_model.lower() else 64
        for bs in batch_sizes_to_probe:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            opt = torch.optim.AdamW(
                [p for p in list(detector.parameters()) + list(encoder.parameters()) if p.requires_grad],
                lr=1.5e-4,
            )
            try:
                # Probe worst-case longest sequences + stratified throughput
                set_backbone_adapter_train_mode(encoder, 4)
                detector.train()
                worst_batch = longest_train[:bs]
                cached_h, lengths, spans_w, lbls_w, mask_w, sl_w, _, _ = train_rdr.fetch_batch(worst_batch, device)
                emb_w = suffix_runner.forward_suffix(cached_h, lengths, require_grad=True, amp_dtype=amp_dtype)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out_w = detector(emb_w, spans_w, labels=lbls_w, mask=mask_w, sentence_lengths=sl_w, decode=False)
                out_w.loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                worst_reserved_gib = float(torch.cuda.max_memory_reserved(device) / (1024**3))

                # Stratified cached epoch timing across train_subset
                torch.cuda.synchronize(device)
                t_ep0 = time.perf_counter()
                ordered_idx = sorted(range(len(train_subset)), key=lambda i: train_rdr.token_length_of(train_subset[i].passage_id))
                for start in range(0, len(ordered_idx), bs):
                    b_ex = [train_subset[i] for i in ordered_idx[start:start + bs]]
                    c_h, lens_b, sp_b, lb_b, mk_b, sl_b, _, _ = train_rdr.fetch_batch(b_ex, device)
                    emb_b = suffix_runner.forward_suffix(c_h, lens_b, require_grad=True, amp_dtype=amp_dtype)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_b = detector(emb_b, sp_b, labels=lb_b, mask=mk_b, sentence_lengths=sl_b, decode=False)
                    out_b.loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                train_s = time.perf_counter() - t_ep0

                # Eval throughput on dev_subset
                detector.eval()
                encoder.eval()
                torch.cuda.synchronize(device)
                t_dev0 = time.perf_counter()
                with torch.no_grad():
                    for start in range(0, len(dev_subset), eval_bs):
                        b_ex = dev_subset[start:start + eval_bs]
                        c_h, lens_b, sp_b, lb_b, mk_b, sl_b, _, _ = dev_rdr.fetch_batch(b_ex, device)
                        emb_b = suffix_runner.forward_suffix(c_h, lens_b, require_grad=False, amp_dtype=amp_dtype)
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            out_b = detector(emb_b, sp_b, labels=lb_b, mask=mk_b, sentence_lengths=sl_b, decode=True)
                        _ = detector.crf.marginal_probabilities(out_b.emissions.float(), mk_b)
                torch.cuda.synchronize(device)
                dev_s = time.perf_counter() - t_dev0
                vram_results[str(bs)] = {
                    "ok": True,
                    "worst_reserved_gib": round(worst_reserved_gib, 3),
                    "train_seq_per_s": round(len(train_subset) / max(1e-6, train_s), 2),
                    "eval_seq_per_s": round(len(dev_subset) / max(1e-6, dev_s), 2),
                }
            except torch.OutOfMemoryError as exc:
                vram_results[str(bs)] = {"ok": False, "error": str(exc)}
            finally:
                del opt
                gc.collect()
                torch.cuda.empty_cache()

        train_rdr.close()
        dev_rdr.close()

    del detector, encoder, tokenizer, suffix_runner
    gc.collect()
    torch.cuda.empty_cache()

    # Full 1-epoch mini-run + checkpoint write/reload/Stage-5 eval test (only once per quantization)
    t_ckpt0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=str(cache_root)) as run_tmp_str:
        run_tmp = Path(run_tmp_str)
        pcache = run_tmp / "pcache"
        pcache.mkdir(parents=True, exist_ok=True)
        run_dir = run_tmp / "run"
        manifest = train_gips_dora(
            human_splits_dir=human_splits_dir,
            counterfactual_files=[cf_file],
            hybrid_files=[hybrid_file],
            train_generator_models=plan["seen_models"],
            test_generator_models=plan["unseen_models"],
            encoder_model=encoder_model,
            output_dir=run_dir,
            rank=16,
            batch_size=8 if "qwen" in encoder_model.lower() else 16,
            eval_batch_size=32,
            epochs=1,
            min_epochs=1,
            patience=1,
            learning_rate=1.5e-4,
            head_lr=7.5e-5,
            seed=42,
            device_name="cuda:0",
            adapt_backbone_layers=4,
            balance_classes=True,
            adapter_mode="gips_dora_soft",
            gips_reg_lambda=0.15,
            directional_gips=True,
            anchor_schedule="cosine",
            sent_nhead="auto",
            sent_norm_first=True,
            quantization=quantization,
            evaluate_test=False,
            prefix_cache_dir=pcache,
            cleanup_latest_on_complete=True,
        )
        eval_rep = evaluate_checkpoint(
            checkpoint_path=run_dir / "checkpoint.pt",
            human_splits_dir=human_splits_dir,
            counterfactual_files=[cf_file],
            hybrid_files=[hybrid_file],
            split="test",
            generator_models=plan["unseen_models"],
            batch_size=32,
            device="cuda:0",
            prefix_cache_dir=pcache,
        )
        pipe = load_text_pipeline(run_dir / "checkpoint.pt", device="cuda:0")
        pred_sample = pipe.predict_passage(["Đây là câu kiểm tra reload độc lập trên CUDA."])
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    smoke_s = time.perf_counter() - t_ckpt0

    return {
        "encoder_model": encoder_model,
        "quantization": quantization,
        "parity_static": parity_static,
        "marginal_max_diff": round(marginal_max_diff, 7),
        "suffix_grad_max_diff": round(grad_max_diff, 7),
        "build_seqs_per_s": round(build_seqs_per_s, 2),
        "batch_probes": vram_results,
        "reload_smoke_seconds": round(smoke_s, 1),
        "smoke_dev_f1": round(float(manifest["best_dev_macro_f1"]), 4),
        "smoke_eval_unseen_models": len(eval_rep.get("per_generator_ood", {})),
        "smoke_predict_ratio_g": pred_sample["ai_ratio_g"],
    }


def _bench_baselines(train_subset: list, dev_subset: list, device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    svm = SentenceTfidfSvmDetector(seed=42)
    svm.fit(train_subset[:1200], dev_subset[:400])
    svm_s = time.perf_counter() - t0
    proj_svm_s = svm_s * (36812 / 1200.0) * 1.1  # linear-ish scaling safety factor

    t1 = time.perf_counter()
    train_neural_baseline(
        arch="textcnn", train_examples=train_subset, dev_examples=dev_subset,
        seed=42, epochs=1, batch_size=64, device=str(device), balance_classes=True,
    )
    cnn_ep_s = (time.perf_counter() - t1) * (36812 / max(1, len(train_subset)))

    t2 = time.perf_counter()
    train_neural_baseline(
        arch="bilstm_crf", train_examples=train_subset, dev_examples=dev_subset,
        seed=42, epochs=1, batch_size=64, device=str(device), balance_classes=True,
    )
    lstm_ep_s = (time.perf_counter() - t2) * (36812 / max(1, len(train_subset)))

    # 3 SVM runs + 3 TextCNN (avg 10 epochs) + 3 BiLSTM-CRF (avg 10 epochs)
    total_baselines_h = (3 * proj_svm_s + 3 * 10 * cnn_ep_s + 3 * 10 * lstm_ep_s) / 3600.0
    return {
        "proj_svm_single_s": round(proj_svm_s, 1),
        "proj_textcnn_epoch_s": round(cnn_ep_s, 1),
        "proj_bilstm_epoch_s": round(lstm_ep_s, 1),
        "proj_9_baselines_hours": round(total_baselines_h, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument("--counterfactual-file", type=Path, default=Path("data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl"))
    parser.add_argument("--hybrid-file", type=Path, default=Path("data/hybrid_stage2_v4/hybrid_sequences.jsonl"))
    parser.add_argument("--nvme-dir", type=Path, default=Path("/mnt/nvme/gate1_bench"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/gate1_cached_l4_benchmark.json"))
    parser.add_argument("--hourly-rate-usd", type=float, default=0.85)
    parser.add_argument("--max-budget-usd", type=float, default=18.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    splits, _ = load_split_examples(
        args.human_splits_dir,
        [args.counterfactual_file],
        hybrid_files=[args.hybrid_file],
        evaluate_test=True,
        train_generator_models=plan["seen_models"],
        test_generator_models=plan["unseen_models"],
    )
    train_sub = _stratified_subsample(splits["train"], 512, 42)
    dev_sub = _stratified_subsample(splits["dev"], 256, 43)
    test_sub = _stratified_subsample(splits["test"], 256, 44)

    nvme_stats = _bench_nvme(args.nvme_dir)
    base_stats = _bench_baselines(train_sub, dev_sub, device)
    smoke_splits_dir, smoke_cf_file, smoke_hybrid_file = _build_paired_smoke_dataset(
        args.nvme_dir / "smoke_data",
        args.human_splits_dir,
        args.counterfactual_file,
        args.hybrid_file,
        plan,
    )
    xlmr_stats = _bench_backbone_cached_and_parity(
        encoder_model="FacebookAI/xlm-roberta-large",
        quantization="none",
        batch_sizes_to_probe=[16],
        train_subset=train_sub,
        dev_subset=dev_sub,
        test_subset=test_sub,
        plan=plan,
        cache_root=args.nvme_dir,
        human_splits_dir=smoke_splits_dir,
        cf_file=smoke_cf_file,
        hybrid_file=smoke_hybrid_file,
        device=device,
    )
    qwen_bf16_stats = _bench_backbone_cached_and_parity(
        encoder_model="Qwen/Qwen2.5-3B",
        quantization="bf16",
        batch_sizes_to_probe=[16, 8],
        train_subset=train_sub,
        dev_subset=dev_sub,
        test_subset=test_sub,
        plan=plan,
        cache_root=args.nvme_dir,
        human_splits_dir=smoke_splits_dir,
        cf_file=smoke_cf_file,
        hybrid_file=smoke_hybrid_file,
        device=device,
    )
    qwen_nf4_stats = _bench_backbone_cached_and_parity(
        encoder_model="Qwen/Qwen2.5-3B",
        quantization="nf4",
        batch_sizes_to_probe=[8],
        train_subset=train_sub,
        dev_subset=dev_sub,
        test_subset=test_sub,
        plan=plan,
        cache_root=args.nvme_dir,
        human_splits_dir=smoke_splits_dir,
        cf_file=smoke_cf_file,
        hybrid_file=smoke_hybrid_file,
        device=device,
    )

    # Select optimal safe Qwen BS (BS16 if worst_reserved <= 18.0 GiB else BS8)
    q16 = qwen_bf16_stats["batch_probes"].get("16", {})
    q8 = qwen_bf16_stats["batch_probes"].get("8", {})
    use_q16 = bool(q16.get("ok") and float(q16.get("worst_reserved_gib", 99.0)) <= 18.0)
    rec_qwen_bs = 16 if use_q16 else 8
    q_rate = q16 if use_q16 else q8

    xlmr_probe = xlmr_stats["batch_probes"]["16"]
    nf4_probe = qwen_nf4_stats["batch_probes"]["8"]
    total_n_ex = 36812 + 14435 + 40897

    def _project_hours(epochs_per_run: int) -> Dict[str, Any]:
        xlmr_cache_h = (total_n_ex / xlmr_stats["build_seqs_per_s"]) / 3600.0
        xlmr_ep_h = (36812 / xlmr_probe["train_seq_per_s"] + 14435 / xlmr_probe["eval_seq_per_s"]) / 3600.0
        xlmr_test_h = (40897 / xlmr_probe["eval_seq_per_s"]) / 3600.0
        xlmr_total_h = xlmr_cache_h + 13 * (epochs_per_run * xlmr_ep_h + xlmr_test_h) + 0.15

        qwen_cache_h = 2 * (total_n_ex / qwen_bf16_stats["build_seqs_per_s"]) / 3600.0  # bf16 + nf4 caches
        q_ep_h = (36812 / q_rate["train_seq_per_s"] + 14435 / q_rate["eval_seq_per_s"]) / 3600.0
        q_test_h = (40897 / q_rate["eval_seq_per_s"]) / 3600.0
        nf4_ep_h = (36812 / nf4_probe["train_seq_per_s"] + 14435 / nf4_probe["eval_seq_per_s"]) / 3600.0
        nf4_test_h = (40897 / nf4_probe["eval_seq_per_s"]) / 3600.0
        qwen_total_h = qwen_cache_h + 9 * (epochs_per_run * q_ep_h + q_test_h) + (epochs_per_run * nf4_ep_h + nf4_test_h) + 0.25

        # Add 15% overhead buffer (checkpoint I/O, downloads, aggregate/bootstrap)
        subtotal_h = base_stats["proj_9_baselines_hours"] + xlmr_total_h + qwen_total_h
        grand_h = subtotal_h * 1.15
        return {
            "epochs": epochs_per_run,
            "baselines_h": round(base_stats["proj_9_baselines_hours"], 2),
            "xlmr_13runs_h": round(xlmr_total_h, 2),
            "qwen_10runs_h": round(qwen_total_h, 2),
            "total_with_15pct_buffer_h": round(grand_h, 2),
            "projected_cost_usd": round(grand_h * float(args.hourly_rate_usd), 2),
        }

    proj_10 = _project_hours(10)
    proj_8 = _project_hours(8)
    parity_ok = (
        xlmr_stats["marginal_max_diff"] < 1e-2
        and qwen_bf16_stats["marginal_max_diff"] < 2e-2
        and qwen_nf4_stats["marginal_max_diff"] < 2e-2
    )
    if not parity_ok:
        gate_action = "ABORT_PARITY_FAILURE"
        chosen_epochs = 0
    elif proj_10["projected_cost_usd"] <= float(args.max_budget_usd):
        gate_action = "PROCEED_FULL_STUDY"
        chosen_epochs = 10
    elif proj_8["projected_cost_usd"] <= float(args.max_budget_usd):
        gate_action = "PROCEED_FULL_STUDY_8EP"
        chosen_epochs = 8
    else:
        gate_action = "ABORT_OVER_BUDGET"
        chosen_epochs = 0

    report = {
        "gate_action": gate_action,
        "recommended_epochs": chosen_epochs,
        "recommended_min_epochs": 6 if chosen_epochs == 10 else (5 if chosen_epochs == 8 else 0),
        "recommended_qwen_batch_size": rec_qwen_bs,
        "parity_ok": parity_ok,
        "nvme": nvme_stats,
        "baselines": base_stats,
        "xlmr_large": xlmr_stats,
        "qwen25_3b_bf16": qwen_bf16_stats,
        "qwen25_3b_nf4": qwen_nf4_stats,
        "projection_10_epochs": proj_10,
        "projection_8_epochs": proj_8,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if gate_action.startswith("PROCEED") else 3


if __name__ == "__main__":
    raise SystemExit(main())
