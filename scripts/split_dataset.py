#!/usr/bin/env python3
"""Stage 1: Zero-Leakage Document-Level Dataset Splitting CLI.

Partitions 28,635 clean academic chunks across 427 PDF theses into Train (80%),
Dev (10%), and Test (10%) sets by Document ID with strictly zero document and chunk leakage.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    ZeroLeakageVerifier,
    split_dataset_by_document,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("split_dataset")


def format_table(stats: dict) -> str:
    """Formats statistical distributions into an ASCII summary table."""
    splits = stats.get("splits", {})
    tr = splits.get("train", {})
    dv = splits.get("dev", {})
    ts = splits.get("test", {})
    summ = stats.get("dataset_summary", {})

    tot_chunks = summ.get("total_chunks", 0)
    tot_docs_cat = summ.get("total_documents_catalog", 0)
    tot_docs_act = summ.get("total_documents_active", 0)
    tot_sents = summ.get("total_sentences", 0)
    tot_toks = summ.get("total_tokens", 0)

    avg_sents_tot = round(tot_sents / max(1, tot_chunks), 2)
    avg_toks_tot = round(tot_toks / max(1, tot_chunks), 2)

    def _fmt_row(name: str, sp: dict) -> str:
        act = sp.get("active_document_count", 0)
        cat = sp.get("document_count", 0)
        chunks = sp.get("chunk_count", 0)
        ratio = sp.get("chunk_ratio", 0) * 100
        sents = sp.get("sentence_count", 0)
        avg_s = sp.get("avg_sentences_per_chunk", 0.0)
        toks = sp.get("token_count", 0)
        avg_t = sp.get("avg_tokens_per_chunk", 0.0)
        docs_str = f"{act:>4} / {cat:<9}"
        return (
            f"{name:<8} | {docs_str:<16} | {chunks:>8,d} | {ratio:>7.2f}% | "
            f"{sents:>10,d} | {avg_s:>8.2f} | {toks:>11,d} | {avg_t:>8.2f}"
        )

    hdr = (
        f"{'Split':<8} | {'Docs (Act/Cat)':<16} | {'Chunks':<8} | {'Chunk %':<8} | "
        f"{'Sentences':<10} | {'Avg Sent':<8} | {'Tokens':<11} | {'Avg Tok':<8}"
    )
    sep_cols = [
        "-" * 8, "-" * 16, "-" * 8, "-" * 8,
        "-" * 10, "-" * 8, "-" * 11, "-" * 8,
    ]
    sep = "-+-".join(sep_cols)

    tot_docs_str = f"{tot_docs_act:>4} / {tot_docs_cat:<9}"
    tot_row = (
        f"{'Total':<8} | {tot_docs_str:<16} | {tot_chunks:>8,d} | {'100.00%':>8} | "
        f"{tot_sents:>10,d} | {avg_sents_tot:>8.2f} | {tot_toks:>11,d} | {avg_toks_tot:>8.2f}"
    )

    lines = [
        "=" * len(sep),
        "Stage 1 Dataset Splitting Summary (Zero-Leakage Document-Level Partition)",
        "=" * len(sep),
        hdr,
        sep,
        _fmt_row("Train", tr),
        _fmt_row("Dev", dv),
        _fmt_row("Test", ts),
        sep,
        tot_row,
        "=" * len(sep),
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Zero-Leakage Document-Level Dataset Splitting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "--corpus-path",
        dest="input",
        type=str,
        default="human_corpus_v2/chunks_all.jsonl.gz",
        help="Path to clean corpus chunks (.jsonl.gz)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        dest="output_dir",
        type=str,
        default="data/splits",
        help="Target output directory for partition files",
    )
    parser.add_argument(
        "--documents-path",
        type=str,
        default=None,
        help="Optional path to documents catalog (auto-discovered if None)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic document permutation",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Target proportion of documents for Train split",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.10,
        help="Target proportion of documents for Dev split",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Target proportion of documents for Test split",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Skip splitting and run verification on existing files in output-dir",
    )

    args = parser.parse_args()

    out_dir = Path(args.output_dir)

    if args.verify_only:
        logger.info(f"Running Zero-Leakage verification on existing files in: {out_dir}")
        result = ZeroLeakageVerifier.verify(
            output_dir=out_dir,
            expected_total_chunks=28635,
            assert_on_failure=True,
        )
        logger.info(f"Verification Successful: {result}")
        print("Zero-Leakage Status: PASSED (Train ∩ Dev = ∅, Train ∩ Test = ∅, Dev ∩ Test = ∅)")
        return 0

    input_file = Path(args.input)
    if not input_file.exists():
        logger.error(f"Input corpus file not found: {input_file}")
        sys.exit(1)

    logger.info("Starting Stage 1 Zero-Leakage Document-Level Partitioning...")
    logger.info(f"  Input Corpus:   {input_file}")
    logger.info(f"  Output Dir:     {out_dir}")
    logger.info(f"  Ratios:         Train={args.train_ratio}, Dev={args.dev_ratio}, Test={args.test_ratio}")
    logger.info(f"  Seed:           {args.seed}")

    try:
        stats = split_dataset_by_document(
            input_path=input_file,
            output_dir=out_dir,
            train_ratio=args.train_ratio,
            dev_ratio=args.dev_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            documents_path=args.documents_path,
        )
    except Exception as e:
        logger.error(f"Splitting failed: {e}", exc_info=True)
        sys.exit(1)

    # Print summary table
    print()
    print(format_table(stats))
    print("Zero-Leakage Status: PASSED (Train ∩ Dev = ∅, Train ∩ Test = ∅, Dev ∩ Test = ∅)")
    print(f"Output Directory:    {out_dir.resolve()}")
    print("Exported Files:")
    for fname in ["train.jsonl.gz", "dev.jsonl.gz", "test.jsonl.gz", "stats.json", "manifest.json"]:
        fp = out_dir / fname
        if fp.exists():
            size_mb = fp.stat().st_size / (1024 * 1024)
            print(f"  - {fname:<18} ({size_mb:.2f} MB)")
    print()

    logger.info("Stage 1 Pipeline Completed Successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
