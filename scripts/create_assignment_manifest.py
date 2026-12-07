#!/usr/bin/env python3
"""Create a deterministic, stratified Stage 2 generation assignment manifest."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.counterfactual.router import MODEL_REGISTRY

LOGGER = logging.getLogger("assignment_manifest")
SPLITS = ("train", "dev", "test")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_rank(seed: int, *parts: object) -> str:
    value = "\0".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _chunk_id(row: Dict[str, Any]) -> str:
    value = row.get("chunk_id") or row.get("passage_id") or row.get("source_passage_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every split row must contain a non-empty chunk_id or passage_id")
    return value.strip()


def _length_tier(tokens: int, settings: Dict[str, Any]) -> str:
    short_max = int(settings["short_max_tokens"])
    medium_max = int(settings["medium_max_tokens"])
    if short_max < 1 or medium_max <= short_max:
        raise ValueError("length_tiers must satisfy 0 < short_max_tokens < medium_max_tokens")
    if tokens <= short_max:
        return "short"
    if tokens <= medium_max:
        return "medium"
    return "long"


def _read_split(path: Path, split: str, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {split} split file: {path}")
    records: List[Dict[str, Any]] = []
    seen_ids = set()
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            source = json.loads(line)
            chunk_id = _chunk_id(source)
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id {chunk_id!r} in {path}:{line_number}")
            seen_ids.add(chunk_id)
            document_id = source.get("document_id") or source.get("source_document_id")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"Missing document_id in {path}:{line_number} ({chunk_id})")
            tokens = source.get("approx_tokens")
            if not isinstance(tokens, (int, float)) or int(tokens) < 1:
                tokens = max(1, len(str(source.get("text", "")).split()))
            topic = source.get("topic_cluster") or config["topic_fallback"]
            records.append({
                "chunk_id": chunk_id,
                "document_id": str(document_id),
                "topic_cluster": str(topic),
                "length_tier": _length_tier(int(tokens), config["length_tiers"]),
            })
    return records


def _strata(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = (row["topic_cluster"], row["document_id"], row["length_tier"])
        grouped[key].append(row)
    return grouped


def _proportional_quotas(
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]], target: int
) -> Dict[Tuple[str, str, str], int]:
    total = sum(len(rows) for rows in groups.values())
    if target < 0 or target > total:
        raise ValueError(f"Anchor count {target} must be between 0 and {total}")
    if not target or not total:
        return {key: 0 for key in groups}

    quotas: Dict[Tuple[str, str, str], int] = {}
    remainders = []
    assigned = 0
    for key, rows in groups.items():
        base, remainder = divmod(len(rows) * target, total)
        quotas[key] = base
        assigned += base
        remainders.append((remainder, key))

    remainders.sort(key=lambda item: (-item[0], item[1]))
    remaining = target - assigned
    for _, key in remainders:
        if remaining == 0:
            break
        if quotas[key] < len(groups[key]):
            quotas[key] += 1
            remaining -= 1
    if remaining:
        raise RuntimeError("Could not allocate the requested anchor count")
    return quotas


def _select_anchors(
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    count: int,
    seed: int,
    split: str,
) -> set:
    quotas = _proportional_quotas(grouped, count)
    selected = set()
    for key, rows in grouped.items():
        ranked = sorted(rows, key=lambda row: _stable_rank(seed, split, "anchor", row["chunk_id"]))
        selected.update(row["chunk_id"] for row in ranked[:quotas[key]])
    return selected


def _assignment(
    split: str,
    row: Dict[str, Any],
    model: str,
    p_task: str,
    task: str,
    kind: str,
    seed: int,
) -> Dict[str, Any]:
    pair_id = hashlib.sha256(
        f"{split}\0{row['chunk_id']}\0{model}".encode("utf-8")
    ).hexdigest()[:20]
    return {
        "record_type": "assignment",
        "split": split,
        "chunk_id": row["chunk_id"],
        "document_id": row["document_id"],
        "topic_cluster": row["topic_cluster"],
        "length_tier": row["length_tier"],
        "model_name": model,
        "intervention_type": task,
        "paired_p_intervention": p_task,
        "pair_id": pair_id,
        "assignment_kind": kind,
        "seed": seed,
    }


def _make_split_assignments(
    split: str,
    records: List[Dict[str, Any]],
    models: Sequence[str],
    anchor_count: int,
    config: Dict[str, Any],
    seed: int,
    test_matched: bool = False,
) -> List[Dict[str, Any]]:
    if not records:
        raise ValueError(f"The {split} split contains no chunks")
    if not models:
        raise ValueError(f"No models are configured for the {split} split")
    if len(set(models)) != len(models):
        raise ValueError(f"Duplicate model names configured for {split}")

    grouped = _strata(records)
    anchors = _select_anchors(grouped, anchor_count, seed, split)
    p_tasks = list(config["p_interventions"])
    if not p_tasks or any(task not in ("p_light", "p_medium", "p_heavy") for task in p_tasks):
        raise ValueError("p_interventions must contain valid P tasks")
    include_g = bool(config.get("include_g_independent", True))
    rows: List[Dict[str, Any]] = []

    for key in sorted(grouped):
        stratum_rows = sorted(
            grouped[key], key=lambda row: _stable_rank(seed, split, "order", row["chunk_id"])
        )
        offset = int(_stable_rank(seed, split, "cycle", *key)[:12], 16)
        anchor_rows = [row for row in stratum_rows if row["chunk_id"] in anchors]
        distributed_rows = [row for row in stratum_rows if row["chunk_id"] not in anchors]

        if test_matched:
            for index, row in enumerate(stratum_rows):
                p_task = p_tasks[(offset + index) % len(p_tasks)]
                for model in models:
                    rows.append(_assignment(split, row, model, p_task, p_task, "matched_test", seed))
                    if include_g:
                        rows.append(_assignment(split, row, model, p_task, "g_independent", "matched_test", seed))
            continue

        for index, row in enumerate(anchor_rows):
            p_task = p_tasks[(offset + index) % len(p_tasks)]
            for model in models:
                rows.append(_assignment(split, row, model, p_task, p_task, "anchor", seed))
                if include_g:
                    rows.append(_assignment(split, row, model, p_task, "g_independent", "anchor", seed))

        pairs = [(model, p_task) for model in models for p_task in p_tasks]
        pair_offset = offset % len(pairs)
        for index, row in enumerate(distributed_rows):
            model, p_task = pairs[(pair_offset + index) % len(pairs)]
            rows.append(_assignment(split, row, model, p_task, p_task, "distributed", seed))
            if include_g:
                rows.append(_assignment(split, row, model, p_task, "g_independent", "distributed", seed))

    # Put the same source chunks together while making the first N rows a
    # deterministic hash sample rather than the first passages in corpus order.
    rows.sort(key=lambda row: (
        _stable_rank(seed, split, "manifest-order", row["chunk_id"]),
        row["model_name"],
        row["intervention_type"],
    ))
    return rows


def build_manifest(config: Dict[str, Any], splits_dir: Path, seed: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    seen_models = list(config["seen_models"])
    unseen_models = list(config["unseen_models"])
    split_records: Dict[str, List[Dict[str, Any]]] = {}
    source_hashes: Dict[str, str] = {}
    for split in SPLITS:
        path_gz = splits_dir / f"{split}.jsonl.gz"
        path_plain = splits_dir / f"{split}.jsonl"
        path = path_gz if path_gz.exists() else path_plain
        split_records[split] = _read_split(path, split, config)
        source_hashes[path.name] = _sha256_file(path)

    train_count = int(config.get("train_anchor_chunks", 0))
    dev_count = int(config.get("dev_anchor_chunks", 0))
    train_rows = _make_split_assignments("train", split_records["train"], seen_models, train_count, config, seed)
    dev_rows = _make_split_assignments("dev", split_records["dev"], seen_models, dev_count, config, seed)
    test_matched = bool(config.get("match_unseen_models_on_test", True))
    test_matched_cap = config.get("test_matched_chunks")
    test_source_records = split_records["test"]
    if test_matched and test_matched_cap is not None:
        cap = int(test_matched_cap)
        if cap < 1:
            raise ValueError("test_matched_chunks must be positive when configured")
        if cap < len(test_source_records):
            selected_ids = _select_anchors(_strata(test_source_records), cap, seed, "test")
            test_source_records = [row for row in test_source_records if row["chunk_id"] in selected_ids]
    test_anchor = 0 if test_matched else int(config.get("test_anchor_chunks", 0))
    test_rows = _make_split_assignments(
        "test", test_source_records, unseen_models, test_anchor, config, seed, test_matched=test_matched
    )
    assignments = train_rows + dev_rows + test_rows

    duplicate_keys = set()
    counts = Counter()
    request_counts_by_model = Counter()
    request_counts_by_provider = Counter()
    provider_rpm = {}
    for row in assignments:
        key = (row["split"], row["chunk_id"], row["model_name"], row["intervention_type"])
        if key in duplicate_keys:
            raise ValueError(f"Duplicate assignment: {key}")
        duplicate_keys.add(key)
        counts[(row["split"], row["model_name"], row["intervention_type"])] += 1
    for (_, model, task), count in counts.items():
        requests = count * (2 if task == "g_independent" else 1)
        descriptor = MODEL_REGISTRY.get(model)
        provider_type = descriptor.provider_type if descriptor else "wandb"
        rpm = descriptor.default_rpm if descriptor else 30
        request_counts_by_model[model] += requests
        request_counts_by_provider[provider_type] += requests
        provider_rpm[provider_type] = min(provider_rpm.get(provider_type, rpm), rpm)

    settings_payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    header = {
        "record_type": "manifest_header",
        "schema_version": int(config.get("schema_version", 1)),
        "seed": seed,
        "plan_sha256": hashlib.sha256(settings_payload.encode("utf-8")).hexdigest(),
        "source_sha256": source_hashes,
        "source_chunk_counts": {split: len(rows) for split, rows in split_records.items()},
        "stratification_fields": ["topic_cluster_if_present", "document_id", "length_tier"],
        "topic_fallback": config["topic_fallback"],
        "seen_models": seen_models,
        "unseen_models": unseen_models,
        "train_anchor_chunks": train_count,
        "dev_anchor_chunks": dev_count,
        "test_matched_chunks": len(test_source_records) if test_matched else None,
        "matched_unseen_models_on_test": test_matched,
        "assignment_counts": {
            f"{split}|{model}|{task}": count
            for (split, model, task), count in sorted(counts.items())
        },
        "base_api_requests": sum(
            count * (2 if task == "g_independent" else 1)
            for (_, _, task), count in counts.items()
        ),
        "base_api_requests_by_model": dict(sorted(request_counts_by_model.items())),
        "base_api_requests_by_provider": dict(sorted(request_counts_by_provider.items())),
        "conservative_rpm_by_provider": dict(sorted(provider_rpm.items())),
        "rate_limit_lower_bound_minutes_by_provider": {
            provider: (requests * 60 + provider_rpm[provider] - 1) // provider_rpm[provider]
            for provider, requests in sorted(request_counts_by_provider.items())
        },
    }
    return header, assignments


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/generation_plan.json"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/generation_assignment_manifest.jsonl"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--summary-only", action="store_true", help="Build and report without writing the manifest")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42) if args.seed is None else args.seed)
    header, assignments = build_manifest(config, args.splits_dir, seed)
    print(json.dumps(header, ensure_ascii=False, indent=2))
    if args.summary_only:
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
        for row in assignments:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    LOGGER.info("Wrote %d assignments to %s", len(assignments), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
