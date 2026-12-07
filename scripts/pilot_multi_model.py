#!/usr/bin/env python3
"""Reproducible, Dev-only multi-model P/G generation pilot."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Optional

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from dotenv import load_dotenv  # noqa: E402

from scripts.run_counterfactual_gen import (  # noqa: E402
    CLAIM_EXTRACTOR_MODEL,
    close_providers,
    iter_split_chunks,
    resolve_claim_extractor_pool,
    select_alternating_claim_extractor,
    sha256_file,
    validate_existing_output,
)
from src.counterfactual import MissingAPIKeyError, ModelRouter  # noqa: E402
from src.counterfactual.engine import CounterfactualEngine  # noqa: E402
from src.counterfactual.skeleton_cache import ClaimSkeletonCache  # noqa: E402

logger = logging.getLogger("counterfactual_pilot")
DEFAULT_PLAN = Path("configs/generation_plan.json")
DEFAULT_SPLITS_DIR = Path("data/splits")
DEFAULT_OUTPUT_DIR = Path("data/counterfactual_multi_model_pilot")
DEFAULT_INTERVENTIONS = ("p_light", "p_medium", "p_heavy", "g_independent")


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--max-samples", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument(
        "--interventions",
        nargs="+",
        choices=DEFAULT_INTERVENTIONS,
        default=None,
    )
    parser.add_argument("--workers", type=positive_int, default=2)
    parser.add_argument("--model-workers", type=positive_int, default=2)
    parser.add_argument("--rpm", type=positive_int, default=None)
    parser.add_argument("--claim-extractors", nargs="+", default=None)
    parser.add_argument("--fallback-claim-extractor", type=str, default=None)
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline mock providers")
    return parser.parse_args(argv)


def _length_stratum(chunk: Dict[str, Any], thresholds: Dict[str, int]) -> str:
    recorded = str(chunk.get("length_tier") or chunk.get("token_bucket") or "").lower()
    if recorded in {"short", "medium", "long"}:
        return recorded
    try:
        token_count = int(chunk.get("approx_tokens") or 0)
    except (TypeError, ValueError):
        token_count = 0
    if token_count <= 0:
        token_count = max(1, len(str(chunk.get("text", "")).split()))
    if token_count <= int(thresholds.get("short_max_tokens", 96)):
        return "short"
    if token_count <= int(thresholds.get("medium_max_tokens", 160)):
        return "medium"
    return "long"


def select_stratified_dev_chunks(
    chunks: Iterable[Dict[str, Any]],
    limit: int,
    seed: int,
    length_thresholds: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Pick a deterministic, approximately even sample across topic/length strata."""
    if limit < 1:
        raise ValueError("Pilot sample limit must be positive")
    thresholds = length_thresholds or {}
    strata = defaultdict(list)
    for chunk in chunks:
        chunk_id = str(
            chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id", "")
        )
        if not chunk_id:
            raise ValueError("Dev chunk is missing its chunk_id")
        topic = str(chunk.get("topic_cluster") or "unknown")
        length = _length_stratum(chunk, thresholds)
        strata[(topic, length)].append(chunk)

    for key, rows in strata.items():
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{seed}\0{key[0]}\0{key[1]}\0{row.get('chunk_id') or row.get('passage_id') or row.get('source_passage_id')}".encode(
                    "utf-8"
                )
            ).digest()
        )
    stratum_order = sorted(
        strata,
        key=lambda key: hashlib.sha256(f"{seed}\0{key[0]}\0{key[1]}".encode("utf-8")).digest(),
    )
    selected = []
    positions = {key: 0 for key in stratum_order}
    while len(selected) < limit:
        added_this_round = False
        for key in stratum_order:
            position = positions[key]
            if position >= len(strata[key]):
                continue
            selected.append(strata[key][position])
            positions[key] += 1
            added_this_round = True
            if len(selected) >= limit:
                break
        if not added_this_round:
            break
    return selected


def _load_plan(path: Path) -> Dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError(f"Generation plan must be a JSON object: {path}")
    return plan


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                records.append(value)
    return records


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    mock_mode = args.mock or os.getenv("GIPS_TEST_MODE", "0") == "1"
    if args.env_file is not None and not args.env_file.is_file():
        logger.error("Environment file does not exist: %s", args.env_file)
        return 2
    if args.env_file is not None:
        load_dotenv(dotenv_path=args.env_file)
    else:
        load_dotenv()
        if Path("configs/.env").exists():
            load_dotenv(dotenv_path=Path("configs/.env"))

    try:
        plan = _load_plan(args.plan)
        seed = args.seed if args.seed is not None else int(plan.get("seed", 42))
        models = list(dict.fromkeys(
            args.models or list(plan.get("seen_models", [])) + list(plan.get("unseen_models", []))
        ))
        interventions = list(dict.fromkeys(args.interventions or plan.get("p_interventions", [])))
        if args.interventions is None and plan.get("include_g_independent", False):
            interventions.append("g_independent")
        if not models:
            raise ValueError("Generation plan has no models")
        if not interventions:
            raise ValueError("Generation plan has no interventions")
        unknown = set(interventions) - set(DEFAULT_INTERVENTIONS)
        if unknown:
            raise ValueError(f"Unsupported interventions: {sorted(unknown)}")
        needs_claim_extractor = any(
            task in ("g", "g_independent") for task in interventions
        )
        extractor_pool = (
            resolve_claim_extractor_pool(
                args.claim_extractors,
                fallback_extractor=args.fallback_claim_extractor,
                mock_mode=mock_mode,
            )
            if needs_claim_extractor
            else []
        )
        use_shared_extractor = needs_claim_extractor and len(models) > 1
        default_fallback_extractor = args.fallback_claim_extractor or (
            extractor_pool[1] if len(extractor_pool) > 1 else (extractor_pool[0] if extractor_pool else None)
        )

        dev_path = args.splits_dir / "dev.jsonl.gz"
        if not dev_path.exists():
            dev_path = args.splits_dir / "dev.jsonl"
        if not dev_path.exists():
            raise FileNotFoundError(f"Dev split not found under {args.splits_dir}")
        source_sha256 = sha256_file(dev_path)
        selected = select_stratified_dev_chunks(
            iter_split_chunks(args.splits_dir, "dev"),
            limit=args.max_samples,
            seed=seed,
            length_thresholds=plan.get("length_tiers", {}),
        )
        if not selected:
            raise ValueError("Dev split contains no chunks for the pilot")
        selected_ids = [
            str(chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id"))
            for chunk in selected
        ]
        output_dir = args.output_dir
        records_path = output_dir / "counterfactual_records.jsonl"
        quarantine_path = output_dir / "quarantine.jsonl"
        output_dir.mkdir(parents=True, exist_ok=True)

        router = ModelRouter(
            force_mock=mock_mode,
            strict=not mock_mode,
            env_file=args.env_file,
        )
        provider_models = list(dict.fromkeys(models + extractor_pool))
        providers = {}
        try:
            for model in provider_models:
                providers[model] = router.get_provider(model, rpm_limit=args.rpm)
            validate_existing_output(
                output_dir,
                expect_mock=mock_mode,
                requested_tasks=interventions,
            )
        except (MissingAPIKeyError, ValueError) as exc:
            close_providers(providers)
            logger.error("Pilot preflight failed (%s): %s", type(exc).__name__, exc)
            return 1

        records_path.touch(exist_ok=True)
        quarantine_path.touch(exist_ok=True)

        pilot_manifest = {
            "schema_version": 1,
            "split": "dev",
            "source_sha256": source_sha256,
            "seed": seed,
            "sample_limit": args.max_samples,
            "selected_chunk_ids": selected_ids,
            "models": models,
            "interventions": interventions,
            "claim_extractor_model": extractor_pool if use_shared_extractor else "assigned_model",
            "fallback_extractor_model": default_fallback_extractor,
            "mock_mode": mock_mode,
        }
        manifest_path = output_dir / "pilot_manifest.json"
        if manifest_path.exists():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing_manifest != pilot_manifest:
                close_providers(providers)
                logger.error(
                    "Pilot settings or selected Dev chunks changed. Use a new --output-dir to avoid mixing runs."
                )
                return 2
        else:
            manifest_path.write_text(
                json.dumps(pilot_manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        engine = CounterfactualEngine(
            router=router,
            checkpoint_dir=output_dir / "checkpoints",
            quarantine_path=quarantine_path,
            skeleton_cache=ClaimSkeletonCache(output_dir / "claim_skeletons.sqlite3"),
        )
        shared_map = {}
        fallback_map = {}
        if use_shared_extractor:
            for chunk_id in selected_ids:
                primary_ext, fallback_ext = select_alternating_claim_extractor(chunk_id, extractor_pool)
                shared_map[("dev", chunk_id)] = primary_ext
                chosen_fb = (
                    args.fallback_claim_extractor
                    if (args.fallback_claim_extractor and args.fallback_claim_extractor != primary_ext)
                    else fallback_ext
                )
                if chosen_fb and chosen_fb != primary_ext:
                    fallback_map[("dev", chunk_id)] = chosen_fb
        extractor_providers = (
            {ext: providers[ext] for ext in extractor_pool if ext in providers}
            if needs_claim_extractor
            else {}
        )
        fallback_provider = (
            providers.get(default_fallback_extractor)
            if needs_claim_extractor and default_fallback_extractor
            else None
        )

        def run_model(model: str) -> tuple[str, int]:
            count = engine.run_batch_generation(
                chunks=selected,
                model_name=model,
                tasks=interventions,
                split_name="dev",
                output_path=records_path,
                quarantine_path=quarantine_path,
                rpm_limit=args.rpm,
                provider=providers[model],
                retain_results=False,
                max_workers=args.workers,
                claim_extractor_model_by_chunk=shared_map,
                claim_extractor_providers=extractor_providers,
                fallback_model_name=default_fallback_extractor,
                fallback_provider=fallback_provider,
                fallback_claim_extractor_by_chunk=fallback_map,
            )
            return model, count

        errors = []
        total_new = 0
        try:
            with ThreadPoolExecutor(max_workers=args.model_workers) as executor:
                futures = {executor.submit(run_model, model): model for model in models}
                for future in as_completed(futures):
                    model = futures[future]
                    try:
                        _completed_model, count = future.result()
                    except Exception as exc:
                        errors.append((model, exc))
                        logger.error("Pilot failed for %s: %s", model, exc)
                        continue
                    total_new += count
                    logger.info("Pilot completed %s: %d new records", model, count)
        finally:
            for model, provider in providers.items():
                logger.info(
                    "Usage model=%s requests=%d errors=%d input_tokens=%d output_tokens=%d",
                    model,
                    provider.total_calls,
                    provider.total_errors,
                    provider.total_input_tokens,
                    provider.total_output_tokens,
                )
            close_providers(providers)

        success_records = _read_jsonl(records_path)
        quarantined_records = _read_jsonl(quarantine_path)
        summary = {
            "pilot_manifest": manifest_path.name,
            "split": "dev",
            "selected_chunks": len(selected),
            "records_total": len(success_records),
            "quarantined_total": len(quarantined_records),
            "new_records_this_run": total_new,
            "by_model_intervention": {},
        }
        for record in success_records:
            key = f"{record.get('model_name', 'unknown')}::{record.get('intervention_type', 'unknown')}"
            summary["by_model_intervention"].setdefault(key, {"success": 0, "quarantined": 0})["success"] += 1
        for record in quarantined_records:
            key = f"{record.get('model_name', 'unknown')}::{record.get('intervention_type', 'unknown')}"
            summary["by_model_intervention"].setdefault(key, {"success": 0, "quarantined": 0})["quarantined"] += 1
        (output_dir / "pilot_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "Pilot artifacts: %s (%d records), %s (%d quarantined)",
            records_path,
            len(success_records),
            quarantine_path,
            len(quarantined_records),
        )
        return 1 if errors else 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.error("Pilot preflight failed: %s", exc)
        return 2


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    raise SystemExit(main())
