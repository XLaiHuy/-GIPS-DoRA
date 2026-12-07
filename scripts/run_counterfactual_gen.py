#!/usr/bin/env python3
"""CLI Runner for GIPS-DoRA Stage 2 Counterfactual Generation Engine.

Usage:
    # Run with Mock Provider for dev set (5 samples)
    python scripts/run_counterfactual_gen.py --split dev --mock --max-samples 5

    # Run for train set with Llama 3.3 70B (uses W&B API if WANDB_API_KEY in .env)
    python scripts/run_counterfactual_gen.py --split train --model meta-llama/Llama-3.3-70B-Instruct

    # Run for all seen models
    python scripts/run_counterfactual_gen.py --split train --group seen
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Optional

# Ensure UTF-8 stdout when the current stream supports rewrapping.
if (getattr(sys.stdout, "encoding", None) or "").lower() != "utf-8" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Ensure repository root is in sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from dotenv import load_dotenv  # noqa: E402

from src.counterfactual import (  # noqa: E402
    CounterfactualEngine,
    MissingAPIKeyError,
    ModelRouter,
)
from src.counterfactual.skeleton_cache import ClaimSkeletonCache  # noqa: E402
from src.counterfactual.claims import (  # noqa: E402
    CLAIM_EXTRACTOR_VERSION,
    SEMANTIC_REPRESENTATION_VERSION,
)
from src.counterfactual.prompts import (  # noqa: E402
    GENERATION_PROMPT_VERSION,
    PROMPT_TEMPLATE_VERSION,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("counterfactual_gen")
CLAIM_EXTRACTOR_MODEL = "gpt-6-luna"
DEFAULT_CLAIM_EXTRACTORS = ("gpt-6-luna", "deepseek-ai/DeepSeek-V4.1-Flash")


def select_alternating_claim_extractor(
    chunk_id: str,
    extractors: tuple[str, ...] | list[str] = DEFAULT_CLAIM_EXTRACTORS,
) -> tuple[str, Optional[str]]:
    """Deterministically alternate primary/fallback claim extractors by chunk_id hash."""
    pool = [m for m in extractors if m]
    if not pool:
        return CLAIM_EXTRACTOR_MODEL, None
    if len(pool) == 1:
        return pool[0], None
    idx = hashlib.sha256(chunk_id.encode("utf-8")).digest()[0] % len(pool)
    return pool[idx], pool[(idx + 1) % len(pool)]


def resolve_claim_extractor_pool(
    requested_extractors: Optional[List[str]] = None,
    fallback_extractor: Optional[str] = None,
    mock_mode: bool = False,
) -> List[str]:
    """Resolve available primary/fallback claim extractors cleanly from CLI or env."""
    if requested_extractors:
        pool = list(dict.fromkeys(requested_extractors))
        if fallback_extractor and fallback_extractor not in pool:
            pool.append(fallback_extractor)
        return pool
    if mock_mode:
        pool = list(DEFAULT_CLAIM_EXTRACTORS)
    else:
        from src.counterfactual.router import MODEL_REGISTRY, _is_valid_api_key
        pool = []
        for candidate in DEFAULT_CLAIM_EXTRACTORS:
            desc = MODEL_REGISTRY.get(candidate)
            if desc and _is_valid_api_key(os.getenv(desc.env_key_var)):
                pool.append(candidate)
        if not pool:
            pool = list(DEFAULT_CLAIM_EXTRACTORS)
    if fallback_extractor and fallback_extractor not in pool:
        pool.append(fallback_extractor)
    return pool


def non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _is_mock_family(family: str) -> bool:
    return "mock" in (family or "").lower()


def validate_existing_output(
    output_dir: Path,
    expect_mock: bool,
    requested_tasks: Optional[List[str]] = None,
) -> None:
    """Rejects malformed, mixed-provider, or duplicate-ID output before resuming."""
    validate_g_contract = requested_tasks is None or "g_independent" in requested_tasks
    artifacts = []
    main_output = output_dir / "counterfactual_records.jsonl"
    if main_output.exists():
        artifacts.append(main_output)
    artifacts.extend(sorted(output_dir.glob("counterfactual_*.jsonl")))
    checkpoint_dir = output_dir / "checkpoints"
    if checkpoint_dir.exists():
        artifacts.extend(sorted(checkpoint_dir.glob("*.jsonl")))

    seen_paths = set()
    for path in artifacts:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        ids = set()
        generation_keys = set()
        with path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc.msg}") from exc

                record_id = record.get("record_id")
                generator_family = str(record.get("generator_family", ""))
                provider_family = str(record.get("provider_family") or generator_family)
                if not record_id or not generator_family or not provider_family:
                    raise ValueError(f"Missing record_id, generator_family, or provider_family in {path}:{line_no}")
                if _is_mock_family(provider_family) != expect_mock:
                    mode = "mock" if expect_mock else "real-provider"
                    raise ValueError(
                        f"{path} contains provider family {provider_family!r}, which cannot be resumed in {mode} mode. "
                        "Choose an empty output directory."
                    )
                if record.get("prompt_template_version") != PROMPT_TEMPLATE_VERSION:
                    raise ValueError(
                        f"{path} contains records from prompt version "
                        f"{record.get('prompt_template_version')!r}; current version is "
                        f"{PROMPT_TEMPLATE_VERSION!r}. Use a new --output-dir to preserve the old run."
                    )
                if validate_g_contract and (
                    record.get("intervention_type") == "g_independent"
                    and record.get("claim_extractor_version") != CLAIM_EXTRACTOR_VERSION
                ):
                    raise ValueError(
                        f"{path} contains legacy G records without the current structured-claim contract. "
                        "Use a new --output-dir to preserve the old run."
                    )
                if validate_g_contract and record.get("intervention_type") == "g_independent":
                    if record.get("semantic_representation_version") != SEMANTIC_REPRESENTATION_VERSION:
                        raise ValueError(
                            f"{path} contains G records from semantic representation "
                            f"{record.get('semantic_representation_version')!r}; current version is "
                            f"{SEMANTIC_REPRESENTATION_VERSION!r}. Use a new --output-dir to preserve the old run."
                        )
                    if record.get("generation_prompt_version") != GENERATION_PROMPT_VERSION:
                        raise ValueError(
                            f"{path} contains G records from generation prompt contract "
                            f"{record.get('generation_prompt_version')!r}; current version is "
                            f"{GENERATION_PROMPT_VERSION!r}. Use a new --output-dir to preserve the old run."
                        )
                if record_id in ids:
                    raise ValueError(f"Duplicate record_id {record_id!r} in {path}")
                ids.add(record_id)

                key = (
                    record.get("source_passage_id"),
                    record.get("intervention_type"),
                    record.get("model_name"),
                    provider_family,
                )
                if key in generation_keys:
                    raise ValueError(f"Duplicate generation key {key!r} in {path}")
                generation_keys.add(key)


def load_split_chunks(
    splits_dir: Path,
    split_name: str,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Loads chunks from split file (.jsonl.gz or .jsonl)."""
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be non-negative")
    gz_path = splits_dir / f"{split_name}.jsonl.gz"
    plain_path = splits_dir / f"{split_name}.jsonl"

    if max_samples == 0:
        logger.info("Loaded 0 chunks because --max-samples=0.")
        return []

    if gz_path.exists():
        target_path = gz_path
        is_gz = True
    elif plain_path.exists():
        target_path = plain_path
        is_gz = False
    else:
        raise FileNotFoundError(
            f"Split file for '{split_name}' not found in {splits_dir}. "
            f"Looked for: {gz_path.name} and {plain_path.name}"
        )

    chunks = []
    logger.info(f"Loading chunks from: {target_path}")
    open_handler = gzip.open(target_path, "rt", encoding="utf-8") if is_gz else open(target_path, "r", encoding="utf-8")
    with open_handler as f:
        for line in f:
            if not line.strip():
                continue
            chunks.append(json.loads(line))
            if max_samples is not None and len(chunks) >= max_samples:
                break

    logger.info(f"Loaded {len(chunks)} chunks for split '{split_name}'.")
    return chunks


def iter_split_chunks(splits_dir: Path, split_name: str) -> Iterator[Dict[str, Any]]:
    """Stream a split from disk so generation does not retain the source corpus in RAM."""
    gz_path = splits_dir / f"{split_name}.jsonl.gz"
    plain_path = splits_dir / f"{split_name}.jsonl"
    if gz_path.exists():
        target_path, is_gz = gz_path, True
    elif plain_path.exists():
        target_path, is_gz = plain_path, False
    else:
        raise FileNotFoundError(
            f"Split file for '{split_name}' not found in {splits_dir}. "
            f"Looked for: {gz_path.name} and {plain_path.name}"
        )

    logger.info("Streaming chunks from: %s", target_path)
    count = 0
    open_handler = gzip.open(target_path, "rt", encoding="utf-8") if is_gz else open(target_path, "r", encoding="utf-8")
    with open_handler as stream:
        for line in stream:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                raise ValueError(f"Expected an object in {target_path} at record {count + 1}")
            count += 1
            yield chunk
    logger.info("Streamed %d chunks for split '%s'.", count, split_name)


def sync_model_output(
    canonical_path: Path,
    mirror_path: Path,
    split_name: str,
    model_name: str,
) -> int:
    """Rebuild missing split/model mirror rows from the authoritative JSONL stream."""
    if not canonical_path.exists():
        return 0
    existing_ids = set()
    if mirror_path.exists():
        with mirror_path.open("r", encoding="utf-8") as mirror:
            for line in mirror:
                if line.strip():
                    record = json.loads(line)
                    if record.get("record_id"):
                        existing_ids.add(record["record_id"])

    added = 0
    with canonical_path.open("r", encoding="utf-8") as canonical:
        with mirror_path.open("a", encoding="utf-8") as mirror:
            for line in canonical:
                if not line.strip():
                    continue
                record = json.loads(line)
                record_id = record.get("record_id")
                if (
                    record.get("split") == split_name
                    and record.get("model_name") == model_name
                    and record_id
                    and record_id not in existing_ids
                ):
                    mirror.write(line if line.endswith("\n") else line + "\n")
                    mirror.flush()
                    existing_ids.add(record_id)
                    added += 1
    return added


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_quarantined_keys(quarantine_path: Path) -> set[tuple[str, str, str, str]]:
    """Load previously quarantined (split, chunk_id, model_name, task) keys."""
    if not quarantine_path.is_file():
        return set()
    quarantined: set[tuple[str, str, str, str]] = set()
    with quarantine_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            split = row.get("split")
            cid = row.get("source_passage_id") or row.get("chunk_id")
            model = row.get("model_name")
            task = row.get("intervention_type")
            if all(isinstance(v, str) and v for v in (split, cid, model, task)):
                quarantined.add((split, cid, model, task))
    return quarantined


def load_assignment_manifest(
    manifest_path: Path,
    splits_dir: Path,
    target_splits: List[str],
    max_samples: Optional[int] = None,
    assignment_kinds: Optional[List[str]] = None,
    manifest_models: Optional[List[str]] = None,
) -> tuple[Dict[str, Any], Dict[tuple, set], Dict[str, int]]:
    """Read and validate planned chunk/model/task jobs before provider setup."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Assignment manifest not found: {manifest_path}")

    header = None
    grouped = defaultdict(set)
    chunk_order: Dict[str, List[str]] = {split: [] for split in target_splits}
    seen_chunks = {split: set() for split in target_splits}
    seen_jobs = set()
    request_counts = defaultdict(int)

    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if header is None:
                if row.get("record_type") != "manifest_header":
                    raise ValueError("First manifest line must be a manifest_header")
                header = row
                continue
            if row.get("record_type") != "assignment":
                raise ValueError(f"Unexpected manifest row type at {line_number}")
            split = row.get("split")
            if split not in target_splits:
                continue
            if assignment_kinds:
                kind = row.get("assignment_kind")
                if kind not in assignment_kinds:
                    continue
            chunk_id = row.get("chunk_id")
            model = row.get("model_name")
            task = row.get("intervention_type")
            if manifest_models and model not in manifest_models:
                continue
            if not all(isinstance(value, str) and value for value in (split, chunk_id, model, task)):
                raise ValueError(f"Invalid assignment fields at {manifest_path}:{line_number}")
            if task not in ("p_light", "p_medium", "p_heavy", "g_independent"):
                raise ValueError(f"Unsupported intervention {task!r} at {manifest_path}:{line_number}")
            job_key = (split, chunk_id, model, task)
            if job_key in seen_jobs:
                raise ValueError(f"Duplicate assignment {job_key!r} at {manifest_path}:{line_number}")
            seen_jobs.add(job_key)
            if chunk_id not in seen_chunks[split]:
                seen_chunks[split].add(chunk_id)
                chunk_order[split].append(chunk_id)
            grouped[(split, model, task)].add(chunk_id)
            request_counts[split] += 2 if task == "g_independent" else 1

    if header is None:
        raise ValueError("Assignment manifest is empty")

    hashes = header.get("source_sha256", {})
    for split in target_splits:
        path_gz = splits_dir / f"{split}.jsonl.gz"
        path_plain = splits_dir / f"{split}.jsonl"
        source_path = path_gz if path_gz.exists() else path_plain
        expected = hashes.get(source_path.name)
        if not expected:
            raise ValueError(f"Manifest has no source hash for {source_path.name}")
        actual = sha256_file(source_path)
        if actual != expected:
            raise ValueError(
                f"Source split changed since manifest creation: {source_path} "
                f"(manifest={expected}, current={actual}). Rebuild the manifest."
            )

    if max_samples is not None:
        selected_ids = {
            split: set(chunk_order[split][:max_samples])
            for split in target_splits
        }
        grouped = defaultdict(set, {
            key: ids & selected_ids[key[0]]
            for key, ids in grouped.items()
            if ids & selected_ids[key[0]]
        })
        request_counts = defaultdict(int)
        for (split, _model, task), ids in grouped.items():
            request_counts[split] += len(ids) * (2 if task == "g_independent" else 1)

    return header, grouped, dict(request_counts)


def build_shared_g_extractor_map(
    manifest_groups: Dict[tuple, set],
    extractor_model: str = CLAIM_EXTRACTOR_MODEL,
) -> Dict[tuple[str, str], str]:
    """Map G chunks assigned to multiple writers to one shared extractor."""
    assigned_models = defaultdict(set)
    for (split, model, task), chunk_ids in manifest_groups.items():
        if task != "g_independent":
            continue
        for chunk_id in chunk_ids:
            assigned_models[(split, chunk_id)].add(model)
    return {
        key: extractor_model
        for key, models in assigned_models.items()
        if len(models) > 1
    }


def build_alternating_g_extractor_maps(
    manifest_groups: Dict[tuple, set],
    extractors: List[str] | tuple[str, ...] = DEFAULT_CLAIM_EXTRACTORS,
    explicit_fallback: Optional[str] = None,
) -> tuple[Dict[tuple[str, str], str], Dict[tuple[str, str], str]]:
    """Map every G chunk deterministically 50/50 across primary extractors with cross-fallback."""
    primary_map: Dict[tuple[str, str], str] = {}
    fallback_map: Dict[tuple[str, str], str] = {}
    for (split, _model, task), chunk_ids in manifest_groups.items():
        if task != "g_independent":
            continue
        for chunk_id in chunk_ids:
            key = (split, chunk_id)
            if key in primary_map:
                continue
            primary, fallback = select_alternating_claim_extractor(chunk_id, extractors)
            primary_map[key] = primary
            chosen_fb = explicit_fallback if (explicit_fallback and explicit_fallback != primary) else fallback
            if chosen_fb and chosen_fb != primary:
                fallback_map[key] = chosen_fb
    return primary_map, fallback_map


def iter_assigned_chunks(
    splits_dir: Path,
    split_name: str,
    wanted_chunk_ids: set,
) -> Iterator[Dict[str, Any]]:
    found = set()
    for chunk in iter_split_chunks(splits_dir, split_name):
        chunk_id = chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id", "")
        if chunk_id in wanted_chunk_ids:
            found.add(chunk_id)
            # The source release has no topic field; carry a truthful broad
            # domain label instead of silently calling every passage software engineering.
            chunk.setdefault("topic_cluster", "computer_science_and_information_technology")
            yield chunk
    if found != wanted_chunk_ids:
        missing = sorted(wanted_chunk_ids - found)
        raise ValueError(f"Manifest references {len(missing)} missing chunks in {split_name}: {missing[:5]}")


def close_providers(providers: Dict[str, Any]) -> None:
    closed = set()
    for provider in providers.values():
        if id(provider) in closed:
            continue
        closed.add(id(provider))
        try:
            provider.close()
        except Exception as exc:
            logger.warning("Could not close provider client cleanly: %s", exc)


def interleave_groups_by_rate_key(groups: List[tuple], providers: Dict[str, Any]) -> List[tuple]:
    """Schedule distinct API keys early so independent providers make progress together."""
    buckets = defaultdict(list)
    for group in groups:
        provider = providers[group[1]]
        buckets[provider.rate_limit_key].append(group)
    ordered = []
    keys = sorted(buckets)
    while any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key]:
                ordered.append(buckets[key].pop(0))
    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GIPS-DoRA Stage 2 Counterfactual Generation CLI"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "dev", "test", "all"],
        help="Target split to process (default: train)",
    )
    parser.add_argument(
        "--splits-dir",
        "--splits_dir",
        dest="splits_dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory containing Stage 1 split files (default: data/splits)",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Output directory (default: data/counterfactual_real or data/counterfactual_mock)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Deterministic chunk/model/task assignment manifest generated by create_assignment_manifest.py",
    )
    parser.add_argument(
        "--assignment-kind",
        dest="assignment_kind",
        nargs="+",
        choices=["anchor", "distributed", "matched_test"],
        default=None,
        help="Filter manifest assignments by assignment_kind (e.g. Wave 1: anchor matched_test)",
    )
    parser.add_argument(
        "--manifest-models",
        dest="manifest_models",
        nargs="+",
        default=None,
        help="Optional subset of model names to execute when using --manifest",
    )
    parser.add_argument(
        "--skip-quarantined",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip manifest jobs already recorded in output_dir/quarantine.jsonl (default: True; use --no-skip-quarantined to retry them)",
    )
    parser.add_argument(
        "--claim-extractors",
        nargs="+",
        default=None,
        help="Claim extractor model pool for 50/50 alternating G extraction (default: gpt-6-luna + DeepSeek-V4.1-Flash)",
    )
    parser.add_argument(
        "--fallback-claim-extractor",
        type=str,
        default=None,
        help="Explicit fallback claim extractor model when primary extraction fails",
    )
    parser.add_argument(
        "--reuse-any-cached-skeleton",
        action="store_true",
        help="Reuse already-validated claim skeletons in SQLite across any prior extractor for identical source/prompt",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Technical model name or group name ('seen', 'unseen', 'all')",
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        choices=["seen", "unseen", "extensible", "all"],
        help="Model group to execute",
    )
    parser.add_argument(
        "--interventions",
        nargs="+",
        default=["p_light", "p_medium", "p_heavy", "g_independent"],
        help="List of interventions to run (default: p_light p_medium p_heavy g_independent)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force Mock LLM Provider for offline/smoke testing without calling external APIs",
    )
    parser.add_argument(
        "--max-samples",
        "--max_samples",
        dest="max_samples",
        type=non_negative_int,
        default=None,
        help="Cap distinct chunks per split; with a manifest, keep all planned model/task rows for those chunks",
    )
    parser.add_argument(
        "--workers",
        type=positive_int,
        default=os.getenv("GENERATION_WORKERS", "4"),
        help="Concurrent chunk jobs within each split/model/task group",
    )
    parser.add_argument(
        "--model-workers",
        type=positive_int,
        default=os.getenv("GENERATION_MODEL_WORKERS", "4"),
        help="Concurrent manifest groups across models/tasks; shared API-key caps still apply",
    )
    parser.add_argument(
        "--rpm",
        type=positive_int,
        default=None,
        help="Override rate limit RPM (requests per minute)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for LLM generation",
    )
    parser.add_argument(
        "--env-file",
        "--env_file",
        dest="env_file",
        type=Path,
        default=None,
        help="Path to custom .env file",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mock_mode = args.mock or os.getenv("GIPS_TEST_MODE", "0") == "1"

    # Load environment
    if args.env_file is not None and not args.env_file.is_file():
        logger.error("Environment file does not exist: %s", args.env_file)
        return 2
    if args.env_file is not None:
        load_dotenv(dotenv_path=args.env_file)
    else:
        load_dotenv()
        if Path("configs/.env").exists():
            load_dotenv(dotenv_path=Path("configs/.env"))

    # Resolve splits to run
    if args.split == "all":
        target_splits = ["train", "dev", "test"]
    else:
        target_splits = [args.split]

    if args.max_samples == 0:
        logger.info("No work requested because --max-samples=0.")
        return 0

    manifest_groups = None
    request_counts = {}
    if args.manifest is not None:
        if args.group or args.model:
            logger.error("Use either --manifest or --model/--group; do not combine them.")
            return 2
        try:
            manifest_header, manifest_groups, request_counts = load_assignment_manifest(
                args.manifest,
                args.splits_dir,
                target_splits,
                max_samples=args.max_samples,
                assignment_kinds=args.assignment_kind,
                manifest_models=args.manifest_models,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error("Manifest preflight failed: %s", exc)
            return 2
        present_models = {key[1] for key, ids in manifest_groups.items() if ids}
        preferred_order = list(manifest_header.get("seen_models", [])) + list(
            manifest_header.get("unseen_models", [])
        )
        models = [model for model in preferred_order if model in present_models]
        models.extend(sorted(present_models - set(models)))
        planned_tasks = sorted(
            {key[2] for key, ids in manifest_groups.items() if ids},
            key=lambda task: ("p_light", "p_medium", "p_heavy", "g_independent").index(task),
        )
        if not models:
            logger.error("The selected split(s) have no assignments in %s", args.manifest)
            return 2
        logger.info("Manifest: %s (seed=%s)", args.manifest, manifest_header.get("seed"))
        logger.info("Planned tasks: %s", planned_tasks)
        logger.info("Base API requests by split: %s", request_counts)
        if manifest_header.get("base_api_requests_by_provider"):
            logger.info(
                "Base API requests by provider (before retries): %s",
                manifest_header["base_api_requests_by_provider"],
            )
            logger.info(
                "Rate-limit lower bound in minutes by provider: %s",
                manifest_header.get("rate_limit_lower_bound_minutes_by_provider", {}),
            )
    else:
        # Resolve models for the legacy direct-run interface.
        if args.group:
            models = ModelRouter.get_models_for_group(args.group)
        elif args.model:
            if args.model in ("seen", "unseen", "extensible", "all"):
                models = ModelRouter.get_models_for_group(args.model)
            else:
                models = [args.model]
        else:
            default_model = os.getenv("DEFAULT_TRAIN_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
            models = [default_model]

    requested_tasks = planned_tasks if manifest_groups is not None else args.interventions
    needs_claim_extractor = any(
        task in ("g", "g_independent") for task in requested_tasks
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
    if manifest_groups is not None and needs_claim_extractor:
        shared_g_extractor_map, fallback_g_extractor_map = build_alternating_g_extractor_maps(
            manifest_groups,
            extractors=extractor_pool,
            explicit_fallback=args.fallback_claim_extractor,
        )
    else:
        shared_g_extractor_map, fallback_g_extractor_map = {}, {}
    default_fallback_extractor = args.fallback_claim_extractor or (
        extractor_pool[1] if len(extractor_pool) > 1 else (extractor_pool[0] if extractor_pool else None)
    )
    provider_models = list(models)
    for ext_model in extractor_pool:
        if ext_model not in provider_models:
            provider_models.append(ext_model)

    logger.info(f"Target splits: {target_splits}")
    logger.info(f"Target models: {models}")
    if needs_claim_extractor:
        logger.info(
            "Claim extractors: %s; shared/mapped G chunks: %d",
            extractor_pool,
            len(shared_g_extractor_map),
        )
    if manifest_groups is None:
        logger.info(f"Target interventions: {args.interventions}")
    logger.info("Concurrent chunk workers per model: %d", args.workers)
    logger.info("Concurrent manifest groups: %d", args.model_workers)
    logger.info(f"Mock mode forced: {mock_mode}")

    if manifest_groups is None and not args.interventions:
        logger.info("No work requested; exiting without resolving providers or creating output files.")
        return 0

    output_dir = args.output_dir or Path(
        "data/counterfactual_mock" if mock_mode else "data/counterfactual_real"
    )

    # Resolve every provider before creating output files or spending API credits.
    router = ModelRouter(
        force_mock=mock_mode,
        strict=not mock_mode,
        env_file=args.env_file,
    )
    providers = {}
    try:
        for model in provider_models:
            providers[model] = router.get_provider(model, rpm_limit=args.rpm)
        validate_existing_output(
            output_dir,
            expect_mock=mock_mode,
            requested_tasks=requested_tasks,
        )
    except (MissingAPIKeyError, ValueError) as exc:
        close_providers(providers)
        logger.error("Preflight failed (%s): %s", type(exc).__name__, exc)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    engine = CounterfactualEngine(
        router=router,
        checkpoint_dir=checkpoints_dir,
        quarantine_path=output_dir / "quarantine.jsonl",
        skeleton_cache=ClaimSkeletonCache(output_dir / "claim_skeletons.sqlite3"),
        reuse_any_cached_skeleton=args.reuse_any_cached_skeleton,
    )
    claim_extractor_providers = (
        {ext_model: providers[ext_model] for ext_model in extractor_pool if ext_model in providers}
        if needs_claim_extractor
        else {}
    )
    fallback_provider = (
        providers.get(default_fallback_extractor)
        if needs_claim_extractor and default_fallback_extractor
        else None
    )

    total_records = 0
    unified_output_file = output_dir / "counterfactual_records.jsonl"

    try:
        if manifest_groups is not None:
            if args.skip_quarantined:
                quarantined_keys = load_quarantined_keys(output_dir / "quarantine.jsonl")
                skipped_q = 0
                if quarantined_keys:
                    for key, chunk_ids in manifest_groups.items():
                        group_split, group_model, task = key
                        to_skip = {
                            cid for cid in chunk_ids
                            if (group_split, cid, group_model, task) in quarantined_keys
                        }
                        if to_skip:
                            chunk_ids -= to_skip
                            skipped_q += len(to_skip)
                    if skipped_q:
                        logger.info(
                            "Skipped %d previously quarantined manifest jobs (--skip-quarantined)",
                            skipped_q,
                        )
            jobs = [
                (key[0], key[1], key[2], chunk_ids)
                for key, chunk_ids in manifest_groups.items()
                if chunk_ids
            ]
            jobs = interleave_groups_by_rate_key(jobs, providers)

            def run_manifest_group(job: tuple) -> int:
                group_split, group_model, task, chunk_ids = job
                logger.info(
                    "Starting %s for %d chunks in %s with %s",
                    task,
                    len(chunk_ids),
                    group_split,
                    group_model,
                )
                return engine.run_batch_generation(
                    chunks=lambda s=group_split, ids=chunk_ids: iter_assigned_chunks(
                        args.splits_dir, s, ids
                    ),
                    model_name=group_model,
                    tasks=[task],
                    split_name=group_split,
                    output_path=unified_output_file,
                    temperature=args.temperature,
                    rpm_limit=args.rpm,
                    provider=providers[group_model],
                    retain_results=False,
                    max_workers=args.workers,
                    claim_extractor_model_by_chunk=shared_g_extractor_map,
                    claim_extractor_providers=claim_extractor_providers,
                    fallback_model_name=default_fallback_extractor,
                    fallback_provider=fallback_provider,
                    fallback_claim_extractor_by_chunk=fallback_g_extractor_map,
                )

            generation_errors = []
            with ThreadPoolExecutor(max_workers=args.model_workers) as executor:
                futures = {executor.submit(run_manifest_group, job): job for job in jobs}
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        generated_count = future.result()
                    except Exception as exc:
                        generation_errors.append((job, exc))
                        logger.error(
                            "Generation group failed (%s/%s/%s): %s. "
                            "Completed rows remain checkpointed for resume.",
                            job[0], job[1], job[2], exc,
                        )
                        continue
                    total_records += generated_count
                    logger.info(
                        "Completed %s/%s/%s: %d new records",
                        job[0], job[1], job[2], generated_count,
                    )

            # Repair model mirrors after all parallel writers have stopped.
            for split in target_splits:
                split_models = [
                    model for model in models
                    if any(key[0] == split and key[1] == model and ids for key, ids in manifest_groups.items())
                ]
                for model in split_models:
                    safe_model = model.replace("/", "_").replace(":", "_")
                    model_split_file = output_dir / f"counterfactual_{split}_{safe_model}.jsonl"
                    sync_model_output(unified_output_file, model_split_file, split, model)

            if generation_errors:
                logger.error(
                    "%d generation groups failed; fix the reported issue and rerun the same command to resume.",
                    len(generation_errors),
                )
                return 1
        else:
            for split in target_splits:
                for model in models:
                    safe_model = model.replace("/", "_").replace(":", "_")
                    model_split_file = output_dir / f"counterfactual_{split}_{safe_model}.jsonl"
                    logger.info("Starting generation for split='%s', model='%s'", split, model)

                    generated_count = engine.run_batch_generation(
                        chunks=lambda split_name=split: iter_split_chunks(args.splits_dir, split_name),
                        model_name=model,
                        tasks=args.interventions,
                        split_name=split,
                        output_path=unified_output_file,
                        max_samples=args.max_samples,
                        temperature=args.temperature,
                        rpm_limit=args.rpm,
                        provider=providers[model],
                        retain_results=False,
                        max_workers=args.workers,
                        claim_extractor_providers=claim_extractor_providers,
                        fallback_model_name=default_fallback_extractor,
                        fallback_provider=fallback_provider,
                    )
                    sync_model_output(unified_output_file, model_split_file, split, model)
                    logger.info(
                        "Completed split='%s', model='%s': %d new records",
                        split, model, generated_count,
                    )
                    total_records += generated_count
    finally:
        for model, provider in providers.items():
            logger.info(
                "Provider usage: model=%s attempts=%d errors=%d input_tokens=%d "
                "cached_input_tokens=%d output_tokens=%d usage_reports=%d",
                model,
                provider.total_calls,
                provider.total_errors,
                provider.total_input_tokens,
                provider.total_cached_input_tokens,
                provider.total_output_tokens,
                provider.usage_reports,
            )
        close_providers(providers)

    logger.info("Counterfactual generation completed. Total new records: %d", total_records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
