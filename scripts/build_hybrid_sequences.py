#!/usr/bin/env python3
"""Build Stage 3 mixed-authorship H/P/G hybrid sequences compatible with train_gips_dora.py."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.counterfactual.hybrid import HybridSequenceSynthesizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_clean_v2"))
    parser.add_argument(
        "--counterfactual-files",
        type=Path,
        nargs="+",
        required=True,
        help="Stage 2 counterfactual JSONL files",
    )
    parser.add_argument("--output", type=Path, default=Path("data/hybrid_clean_v2/hybrid_sequences.jsonl"))
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-multi-boundary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit H-P-G-H and H-G sequences alongside H-P-H and H-G-H (default: True)",
    )
    args = parser.parse_args()

    synth = HybridSequenceSynthesizer(seed=args.seed)
    records = synth.synthesize(
        human_splits_dir=args.human_splits_dir,
        counterfactual_files=args.counterfactual_files,
        max_per_split=args.max_per_split,
        include_multi_boundary=args.include_multi_boundary,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

    token_lengths = sorted(int(r.get("approx_tokens", 0)) for r in records)
    p99_approx = token_lengths[min(len(token_lengths) - 1, int(0.99 * len(token_lengths)))] if token_lengths else 0
    max_approx = token_lengths[-1] if token_lengths else 0
    summary = {
        "output": str(args.output),
        "total_sequences": len(records),
        "by_split": dict(Counter(r["split"] for r in records)),
        "by_pattern": dict(Counter(r["pattern"] for r in records)),
        "by_model": dict(Counter(r.get("model_name", "") for r in records)),
        "boundary_index_histogram": dict(
            sorted(Counter(b for r in records for b in r.get("boundary_indices", [])).items())
        ),
        "max_approx_tokens": max_approx,
        "p99_approx_tokens": p99_approx,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
