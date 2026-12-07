#!/usr/bin/env python3
"""Package minimal portable GPU bundle (code, splits, Wave 1 counterfactuals, Stage 3 hybrids) into a single zip."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_GPU = "\n".join([
    "torch>=2.5,<3.0",
    "transformers>=4.46,<4.52",
    "sentencepiece>=0.2.0,<0.3",
    "protobuf>=4.25,<6.0",
    "scikit-learn>=1.5,<1.7",
    "numpy>=1.26,<2.3",
    "scipy>=1.13,<1.16",
    "tqdm>=4.66,<5.0",
    "bitsandbytes>=0.43.0,<0.47",
    "accelerate>=0.30.0,<1.6",
    "python-dotenv>=1.0,<2.0",
    "httpx>=0.27,<0.29",
]) + "\n"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_jsonl_lines(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                count += 1
    return count


def _collect_code_files(root: Path, subdir: str) -> List[Path]:
    base = root / subdir
    if not base.is_dir():
        raise FileNotFoundError(f"Required directory not found: {base}")
    files: List[Path] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        files.append(path)
    return files


def build_gpu_bundle(
    *,
    repo_root: Path = REPO_ROOT,
    output_zip: Path,
    human_splits_dir: Path,
    counterfactual_file: Path,
    hybrid_file: Path,
    plan_file: Path,
    extra_files: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Create a self-contained portable GPU bundle zip with integrity manifest."""
    required_files = [
        plan_file,
        human_splits_dir / "train.jsonl.gz",
        human_splits_dir / "dev.jsonl.gz",
        human_splits_dir / "test.jsonl.gz",
        counterfactual_file,
        hybrid_file,
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required bundle input missing: {path}")
    optional_extras = [Path(p) for p in extra_files]
    for path in optional_extras:
        if not path.is_file():
            raise FileNotFoundError(f"Requested extra bundle input missing: {path}")

    code_files = _collect_code_files(repo_root, "src") + _collect_code_files(repo_root, "scripts")
    all_disk_files = code_files + required_files + optional_extras

    manifest_files: Dict[str, Dict[str, Any]] = {}
    data_line_counts: Dict[str, int] = {}

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_name(f"{output_zip.name}.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in all_disk_files:
            arcname = file_path.resolve().relative_to(repo_root.resolve()).as_posix()
            zf.write(file_path, arcname=arcname)
            entry: Dict[str, Any] = {
                "bytes": int(file_path.stat().st_size),
                "sha256": _sha256_file(file_path),
            }
            if file_path.name.endswith((".jsonl", ".jsonl.gz")):
                n_lines = _count_jsonl_lines(file_path)
                entry["lines"] = n_lines
                data_line_counts[arcname] = n_lines
            manifest_files[arcname] = entry

        req_bytes = REQUIREMENTS_GPU.encode("utf-8")
        zf.writestr("requirements_gpu.txt", req_bytes)
        manifest_files["requirements_gpu.txt"] = {
            "bytes": len(req_bytes),
            "sha256": _sha256_bytes(req_bytes),
        }

        manifest_payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "file_count": len(manifest_files),
            "data_line_counts": data_line_counts,
            "files": manifest_files,
        }
        zf.writestr(
            "bundle_manifest.json",
            (json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

    os.replace(tmp_zip, output_zip)
    zip_bytes = int(output_zip.stat().st_size)
    return {
        "output": str(output_zip),
        "zip_size_mb": round(zip_bytes / (1024 * 1024), 2),
        "file_count": len(manifest_files) + 1,
        "data_line_counts": data_line_counts,
    }


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/gips_dora_gpu_bundle.zip"))
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument(
        "--counterfactual-file",
        type=Path,
        default=Path("data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl"),
    )
    parser.add_argument(
        "--hybrid-file",
        type=Path,
        default=Path("data/hybrid_stage2_v4/hybrid_sequences.jsonl"),
    )
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    parser.add_argument("--extra-files", type=Path, nargs="*", default=[])
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    resolve = lambda p: p if p.is_absolute() else (REPO_ROOT / p)
    summary = build_gpu_bundle(
        repo_root=REPO_ROOT,
        output_zip=resolve(args.output),
        human_splits_dir=resolve(args.human_splits_dir),
        counterfactual_file=resolve(args.counterfactual_file),
        hybrid_file=resolve(args.hybrid_file),
        plan_file=resolve(args.plan),
        extra_files=[resolve(p) for p in args.extra_files],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
