#!/usr/bin/env python3
"""Train the sentence-level GIPS-DoRA detector with a caller-selected backbone."""

import argparse
import json
import logging
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.models.dora import VALID_ADAPTER_MODES
from src.training.gips_pipeline import train_gips_dora


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-model", required=True, help="Hugging Face model id or local checkpoint path")
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--counterfactual-files",
        type=Path,
        nargs="+",
        default=[Path("data/counterfactual_real/counterfactual_records.jsonl")],
        help="Canonical counterfactual JSONL files containing P/G records for train/dev/test",
    )
    parser.add_argument(
        "--hybrid-files",
        type=Path,
        nargs="*",
        default=[],
        help="Optional mixed H/P/G sentence sequences to train the CRF transition behavior",
    )
    parser.add_argument(
        "--train-generator-models",
        nargs="+",
        default=None,
        help="Optional exact P/G model IDs allowed in train and dev; excludes other IDs from GIPS and fitting",
    )
    parser.add_argument(
        "--test-generator-models",
        nargs="+",
        default=None,
        help="Optional exact P/G model IDs reserved for test; must be disjoint from --train-generator-models",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/gips_dora"))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device string")
    parser.add_argument(
        "--minimum-generator-families",
        type=int,
        default=2,
        help="Minimum number of distinct training model IDs used to form GIPS",
    )
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Do not evaluate the held-out test split; dev remains the checkpoint-selection split",
    )
    parser.add_argument(
        "--center-gips",
        action="store_true",
        help="Center each generator PairDiff matrix by subtracting its column mean before SVD",
    )
    parser.add_argument(
        "--adapt-backbone-layers",
        type=int,
        default=0,
        help="Number of final transformer encoder layers whose attention projections get GIPS-DoRA adapters (0 = frozen backbone + projection head only)",
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Apply inverse-frequency class weights per training sequence in the CRF loss",
    )
    parser.add_argument(
        "--adapter-mode",
        choices=list(VALID_ADAPTER_MODES),
        default="gips_dora",
        help="PEFT adapter ablation mode (default: gips_dora)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from output_dir/latest_checkpoint.pt if present",
    )
    parser.add_argument(
        "--cache-frozen-features",
        action="store_true",
        help="Precompute and cache frozen encoder outputs when adapt_backbone_layers == 0",
    )
    parser.add_argument(
        "--drop-truncated-sentences",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop trailing sentences truncated beyond --max-length instead of raising (default: True)",
    )
    parser.add_argument(
        "--gips-basis-path",
        type=Path,
        default=None,
        help="Optional precomputed q_gips_basis.npy to reuse without re-running encoder SVD",
    )
    parser.add_argument(
        "--amp",
        choices=["auto", "bf16", "fp16", "off"],
        default="auto",
        help="Automatic mixed precision mode on CUDA (default: auto)",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--lr-scheduler", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--gips-reg-lambda", type=float, default=0.1)
    parser.add_argument(
        "--layer-aligned-gips",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract per-layer Q_GIPS aligned to each adapted backbone layer (default: True)",
    )
    parser.add_argument("--gips-layer-bases-path", type=Path, default=None)
    parser.add_argument("--gips-module-bases-path", type=Path, default=None)
    parser.add_argument(
        "--quantization",
        choices=["none", "bf16", "nf4"],
        default="none",
        help="Optional backbone loading precision/quantization (none, bf16, nf4)",
    )
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-dev-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--directional-gips", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--anchor-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--anchor-min-ratio", type=float, default=0.1)
    parser.add_argument("--anchor-warmup-ratio", type=float, default=0.2)
    parser.add_argument("--sent-nhead", default=None, help="Integer head count or 'auto' (head_dim=128)")
    parser.add_argument("--sent-norm-first", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prefix-cache-dir", type=Path, default=None)
    parser.add_argument("--cleanup-latest-on-complete", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    manifest = train_gips_dora(
        human_splits_dir=args.human_splits_dir,
        counterfactual_files=args.counterfactual_files,
        hybrid_files=args.hybrid_files,
        train_generator_models=args.train_generator_models,
        test_generator_models=args.test_generator_models,
        encoder_model=args.encoder_model,
        output_dir=args.output_dir,
        rank=args.rank,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        patience=args.patience,
        seed=args.seed,
        device_name=args.device,
        minimum_generator_families=args.minimum_generator_families,
        evaluate_test=not args.skip_test_eval,
        center_gips=args.center_gips,
        adapt_backbone_layers=args.adapt_backbone_layers,
        balance_classes=args.balance_classes,
        adapter_mode=args.adapter_mode,
        resume=args.resume,
        cache_frozen_features=args.cache_frozen_features,
        drop_truncated_sentences=args.drop_truncated_sentences,
        gips_basis_path=args.gips_basis_path,
        amp_mode=args.amp,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler=args.lr_scheduler,
        grad_accum_steps=args.grad_accum_steps,
        gips_reg_lambda=args.gips_reg_lambda,
        layer_aligned_gips=args.layer_aligned_gips,
        gips_layer_bases_path=args.gips_layer_bases_path,
        gips_module_bases_path=args.gips_module_bases_path,
        quantization=args.quantization,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_test_examples=args.max_test_examples,
        eval_batch_size=args.eval_batch_size,
        head_lr=args.head_lr,
        min_epochs=args.min_epochs,
        directional_gips=args.directional_gips,
        anchor_schedule=args.anchor_schedule,
        anchor_min_ratio=args.anchor_min_ratio,
        anchor_warmup_ratio=args.anchor_warmup_ratio,
        sent_nhead=args.sent_nhead,
        sent_norm_first=args.sent_norm_first,
        prefix_cache_dir=args.prefix_cache_dir,
        cleanup_latest_on_complete=args.cleanup_latest_on_complete,
    )
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "best_epoch": manifest["best_epoch"],
        "best_dev_macro_f1": manifest["best_dev_macro_f1"],
        "test_metrics": manifest["test_metrics"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
