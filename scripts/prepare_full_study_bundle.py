#!/usr/bin/env python3
"""1-click post-Wave-2 pipeline: 12-model zero-leakage audit, Clean Hybrid v4 build, and GPU bundle packaging."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.package_gpu_bundle import build_gpu_bundle  # noqa: E402
from src.counterfactual.hybrid import HybridSequenceSynthesizer  # noqa: E402
from src.counterfactual.router import MODEL_REGISTRY  # noqa: E402
from src.counterfactual.text_sanitize import (  # noqa: E402
    canonical_compare_key,
    detect_corrupt_record_reason,
    has_markdown_artifacts,
    normalize_surface_typography,
    strip_markdown_artifacts,
)


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            yield json.loads(stripped)


def deduplicate_counterfactual_file(src_path: Path, dst_path: Path) -> Dict[str, Any]:
    """Deduplicate counterfactual records by (split, source_chunk_id, intervention_type, model_name), keeping latest."""
    deduped: List[Dict[str, Any]] = []
    index_by_key: Dict[Tuple[str, str, str, str], int] = {}
    duplicates_by_model: Counter[str] = Counter()
    total_input = 0
    duplicates_removed = 0

    for rec in _iter_jsonl(src_path):
        total_input += 1
        sp = str(rec.get("split", ""))
        cid = str(rec.get("source_chunk_id") or rec.get("chunk_id") or "")
        iv = str(rec.get("intervention_type", ""))
        mn = str(rec.get("model_name", ""))
        key = (sp, cid, iv, mn)
        if key in index_by_key:
            duplicates_removed += 1
            duplicates_by_model[mn] += 1
            deduped[index_by_key[key]] = rec
        else:
            index_by_key[key] = len(deduped)
            deduped.append(rec)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for rec in deduped:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(dst_path)

    return {
        "source": str(src_path),
        "output": str(dst_path),
        "total_input": total_input,
        "total_output": len(deduped),
        "duplicates_removed": duplicates_removed,
        "duplicates_by_model": dict(sorted(duplicates_by_model.items())),
    }


def sanitize_counterfactual_file(
    src_path: Path,
    dst_path: Path,
    *,
    plan_path: Optional[Path] = None,
    human_splits_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Filter counterfactual records to plan allowlist, drop corrupt/unchanged rows, and normalize formatting."""
    seen_set: Set[str] = set()
    test_allowed_set: Set[str] = set()
    if plan_path is not None:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        seen_set = {str(m) for m in plan.get("seen_models", [])}
        test_allowed_set = {
            str(m) for m in [*plan.get("unseen_models", []), *plan.get("cross_version_models", [])]
        }

    human_norm_by_key: Dict[Tuple[str, str], str] = {}
    if human_splits_dir is not None:
        for sp_name in ("train", "dev", "test"):
            gz = human_splits_dir / f"{sp_name}.jsonl.gz"
            plain = human_splits_dir / f"{sp_name}.jsonl"
            hp = gz if gz.exists() else plain
            if hp.is_file():
                for hrec in _iter_jsonl(hp):
                    cid_h = str(hrec.get("chunk_id") or hrec.get("passage_id") or "")
                    if cid_h:
                        human_norm_by_key[(sp_name, cid_h)] = canonical_compare_key(str(hrec.get("text") or ""))

    kept: List[Dict[str, Any]] = []
    dropped_out_of_plan_by_model: Counter[str] = Counter()
    dropped_corrupt_by_reason: Counter[str] = Counter()
    dropped_corrupt_by_model: Counter[str] = Counter()
    markdown_stripped_count = 0
    total_input = 0

    for rec in _iter_jsonl(src_path):
        total_input += 1
        sp = str(rec.get("split", ""))
        mn = str(rec.get("model_name") or rec.get("generator_model") or "")

        if plan_path is not None:
            if sp in ("train", "dev"):
                allowed = mn in seen_set
            elif sp == "test":
                allowed = mn in test_allowed_set
            else:
                allowed = False
            if not allowed:
                dropped_out_of_plan_by_model[f"{sp}:{mn}"] += 1
                continue

        raw_text = str(rec.get("text") or "")
        corrupt_reason = detect_corrupt_record_reason(raw_text)
        if corrupt_reason is not None:
            dropped_corrupt_by_reason[corrupt_reason] += 1
            dropped_corrupt_by_model[mn] += 1
            continue

        label_type = str(rec.get("label_type") or "").upper()
        qmetrics = rec.get("quality_metrics")
        if label_type == "P" and isinstance(qmetrics, dict) and qmetrics.get("unsupported_numeric_anchors"):
            dropped_corrupt_by_reason["p_unsupported_numeric_anchor"] += 1
            dropped_corrupt_by_model[mn] += 1
            continue

        if has_markdown_artifacts(raw_text):
            markdown_stripped_count += 1
        clean_text = strip_markdown_artifacts(raw_text)

        cid_src = str(rec.get("source_chunk_id") or rec.get("chunk_id") or rec.get("source_passage_id") or "")
        if human_norm_by_key and (sp, cid_src) in human_norm_by_key and canonical_compare_key(clean_text) == human_norm_by_key[(sp, cid_src)]:
            dropped_corrupt_by_reason["unchanged_from_human"] += 1
            dropped_corrupt_by_model[mn] += 1
            continue

        raw_sents = rec.get("sentences")
        if isinstance(raw_sents, list) and raw_sents:
            sanitized_sents: List[Any] = []
            sent_texts: List[str] = []
            for item in raw_sents:
                if isinstance(item, dict):
                    s_val = strip_markdown_artifacts(str(item.get("text") or item.get("sentence_text") or ""))
                    if s_val:
                        updated_item = dict(item)
                        updated_item["text"] = s_val
                        sanitized_sents.append(updated_item)
                        sent_texts.append(s_val)
                elif isinstance(item, str):
                    s_val = strip_markdown_artifacts(item)
                    if s_val:
                        sanitized_sents.append(s_val)
                        sent_texts.append(s_val)

            # Verify every sanitized sentence remains an ordered substring of clean_text
            cursor = 0
            aligned = bool(sent_texts)
            for st in sent_texts:
                idx = clean_text.find(st, cursor)
                if idx < 0:
                    aligned = False
                    break
                cursor = idx + len(st)
            if sent_texts and not aligned:
                clean_text = normalize_surface_typography(" ".join(sent_texts))
            rec["sentences"] = sanitized_sents
            rec["sentence_count"] = len(sanitized_sents)

        rec["text"] = clean_text
        kept.append(rec)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f"{dst_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for rec in kept:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(dst_path)

    return {
        "source": str(src_path),
        "output": str(dst_path),
        "total_input": total_input,
        "total_output": len(kept),
        "dropped_out_of_plan_total": sum(dropped_out_of_plan_by_model.values()),
        "dropped_out_of_plan_by_model": dict(sorted(dropped_out_of_plan_by_model.items())),
        "dropped_corrupt_total": sum(dropped_corrupt_by_reason.values()),
        "dropped_corrupt_by_reason": dict(sorted(dropped_corrupt_by_reason.items())),
        "dropped_corrupt_by_model": dict(sorted(dropped_corrupt_by_model.items())),
        "markdown_stripped_count": markdown_stripped_count,
    }


def _canonical_creator_family(model_name: str) -> str:
    """Resolve true model creator family (avoiding API gateway collisions like 'openrouter')."""
    lowered = model_name.strip().lower()
    if "/" in lowered:
        org = lowered.split("/", 1)[0]
        alias = {
            "meta-llama": "llama",
            "deepseek-ai": "deepseek",
            "minimaxai": "minimax",
            "mistralai": "mistral",
            "moonshotai": "kimi",
            "anthropic": "claude",
            "google": "gemma",
            "qwen": "qwen",
            "nvidia": "nemotron",
            "poolside": "poolside",
            "thudm": "glm",
            "z-ai": "glm",
            "microsoft": "phi",
            "openai": "openai",
        }
        return alias.get(org, org)
    if lowered.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return "openai"
    if lowered.startswith("gemini"):
        return "gemini"
    desc = MODEL_REGISTRY.get(model_name)
    if desc and desc.family not in {"openrouter", "wandb_generic"}:
        return desc.family
    return lowered


def audit_dataset_integrity(
    *,
    plan_path: Path,
    human_splits_dir: Path,
    counterfactual_file: Path,
    quarantine_file: Optional[Path] = None,
    min_seen_pass_ratio: float = 0.70,
    min_unseen_pass_ratio: float = 0.70,
) -> Dict[str, Any]:
    """Audit splits, zero-leakage guarantees, and per-model pass/quarantine completeness."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seen_models: List[str] = list(plan.get("seen_models", []))
    unseen_models: List[str] = list(plan.get("unseen_models", []))
    cross_version_models: List[str] = list(plan.get("cross_version_models", []))

    issues: List[str] = []
    warnings: List[str] = []

    # 1. Human split integrity & doc/pdf/chunk non-overlap across train/dev/test
    split_docs: Dict[str, Set[str]] = {}
    split_pdfs: Dict[str, Set[str]] = {}
    split_chunks: Dict[str, Set[str]] = {}
    split_counts: Dict[str, int] = {}
    missing_doc_id_count = 0
    missing_pdf_sha_count = 0
    missing_chunk_id_count = 0
    for split_name in ("train", "dev", "test"):
        split_file = human_splits_dir / f"{split_name}.jsonl.gz"
        if not split_file.is_file():
            issues.append(f"Missing human split file: {split_file}")
            split_docs[split_name] = set()
            split_pdfs[split_name] = set()
            split_chunks[split_name] = set()
            split_counts[split_name] = 0
            continue
        docs: Set[str] = set()
        pdfs: Set[str] = set()
        chunks: Set[str] = set()
        n_rows = 0
        for rec in _iter_jsonl(split_file):
            n_rows += 1
            doc_val = rec.get("document_id") or rec.get("source_document_id") or rec.get("doc_id")
            if doc_val:
                docs.add(str(doc_val))
            else:
                missing_doc_id_count += 1
            if rec.get("pdf_sha256"):
                pdfs.add(str(rec["pdf_sha256"]))
            else:
                missing_pdf_sha_count += 1
            if rec.get("chunk_id"):
                chunks.add(str(rec["chunk_id"]))
            else:
                missing_chunk_id_count += 1
        split_docs[split_name] = docs
        split_pdfs[split_name] = pdfs
        split_chunks[split_name] = chunks
        split_counts[split_name] = n_rows

    if missing_doc_id_count > 0:
        issues.append(f"Human records missing document_id/doc_id identifier: {missing_doc_id_count}")
    if missing_pdf_sha_count > 0:
        issues.append(f"Human records missing pdf_sha256 identifier: {missing_pdf_sha_count}")
    if missing_chunk_id_count > 0:
        issues.append(f"Human records missing chunk_id identifier: {missing_chunk_id_count}")

    doc_overlaps: Dict[str, int] = {}
    pdf_overlaps: Dict[str, int] = {}
    chunk_overlaps: Dict[str, int] = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        d_ov = len(split_docs[a] & split_docs[b])
        p_ov = len(split_pdfs[a] & split_pdfs[b])
        c_ov = len(split_chunks[a] & split_chunks[b])
        doc_overlaps[f"{a}__{b}"] = d_ov
        pdf_overlaps[f"{a}__{b}"] = p_ov
        chunk_overlaps[f"{a}__{b}"] = c_ov
        if d_ov > 0:
            issues.append(f"Document leakage detected between {a} and {b}: {d_ov} shared document_id(s)")
        if p_ov > 0:
            issues.append(f"PDF leakage detected between {a} and {b}: {p_ov} shared pdf_sha256(s)")
        if c_ov > 0:
            issues.append(f"Chunk leakage detected between {a} and {b}: {c_ov} shared chunk_id(s)")

    # 2. Seen vs Unseen model & family non-overlap (cross-version explicitly isolated)
    seen_set = set(seen_models)
    unseen_set = set(unseen_models)
    direct_overlap = sorted(seen_set & unseen_set)
    if direct_overlap:
        issues.append(f"Direct model overlap between seen and unseen: {direct_overlap}")

    seen_families = {_canonical_creator_family(m): m for m in seen_models}
    family_collisions: List[Dict[str, str]] = []
    for um in unseen_models:
        ufam = _canonical_creator_family(um)
        if ufam in seen_families:
            family_collisions.append({
                "family": ufam,
                "seen_model": seen_families[ufam],
                "unseen_model": um,
            })
            issues.append(
                f"Creator family leakage ({ufam}): seen '{seen_families[ufam]}' vs unseen '{um}'"
            )

    # 3. Pass & quarantine accounting + duplicate key + out-of-plan + text-corruption check
    pass_counts: Counter[Tuple[str, str]] = Counter()
    tier_counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    cf_chunk_splits: Dict[str, Set[str]] = defaultdict(set)
    seen_cf_keys: Set[Tuple[str, str, str, str]] = set()
    duplicates_by_model: Counter[str] = Counter()
    duplicate_key_count = 0
    corrupt_counts: Counter[str] = Counter()
    markdown_record_count = 0
    for rec in _iter_jsonl(counterfactual_file):
        sp = str(rec.get("split", ""))
        mn = str(rec.get("model_name", ""))
        iv = str(rec.get("intervention_type", "unknown"))
        cid = rec.get("source_chunk_id") or rec.get("chunk_id")
        cf_key = (sp, str(cid or ""), iv, mn)
        if cf_key in seen_cf_keys:
            duplicate_key_count += 1
            duplicates_by_model[mn] += 1
        else:
            seen_cf_keys.add(cf_key)
        pass_counts[(sp, mn)] += 1
        tier_counts[(sp, mn)][iv] += 1
        if cid:
            cf_chunk_splits[sp].add(str(cid))
        # Verify counterfactual chunk matches its human split assignment
        if sp in split_chunks and cid and str(cid) not in split_chunks[sp]:
            issues.append(f"Counterfactual chunk {cid} in split '{sp}' not present in human '{sp}' split")
        rec_text = rec.get("text")
        if isinstance(rec_text, str) and rec_text.strip():
            c_reason = detect_corrupt_record_reason(rec_text)
            if c_reason is not None:
                corrupt_counts[c_reason] += 1
            if has_markdown_artifacts(rec_text):
                markdown_record_count += 1
        qm = rec.get("quality_metrics")
        if str(rec.get("label_type") or "").upper() == "P" and isinstance(qm, dict) and qm.get("unsupported_numeric_anchors"):
            corrupt_counts["p_unsupported_numeric_anchor"] += 1

    if duplicate_key_count > 0:
        issues.append(
            f"Duplicate counterfactual keys detected ({duplicate_key_count}): {dict(sorted(duplicates_by_model.items()))}"
        )

    corrupt_record_count = int(sum(corrupt_counts.values()))
    if corrupt_record_count > 0:
        issues.append(f"Corrupt counterfactual records detected ({corrupt_record_count}): {dict(sorted(corrupt_counts.items()))}")
    if markdown_record_count > 0:
        issues.append(f"Counterfactual records with unstripped Markdown detected: {markdown_record_count}")

    quar_counts: Counter[Tuple[str, str]] = Counter()
    if quarantine_file is not None and quarantine_file.is_file():
        for rec in _iter_jsonl(quarantine_file):
            sp = str(rec.get("split", ""))
            mn = str(rec.get("model_name", ""))
            quar_counts[(sp, mn)] += 1

    if not cross_version_models and pass_counts.get(("test", "MiniMaxAI/MiniMax-M3"), 0) > 0:
        if "MiniMaxAI/MiniMax-M3" not in unseen_set and "MiniMaxAI/MiniMax-M3" not in seen_set:
            cross_version_models = ["MiniMaxAI/MiniMax-M3"]

    test_allowed_set = unseen_set | set(cross_version_models)
    out_of_plan_by_model: Dict[str, int] = {}
    for (sp, mn), cnt in sorted(pass_counts.items()):
        allowed = (sp in ("train", "dev") and mn in seen_set) or (sp == "test" and mn in test_allowed_set)
        if not allowed:
            out_of_plan_by_model[f"{sp}:{mn}"] = int(cnt)
    out_of_plan_count = int(sum(out_of_plan_by_model.values()))
    if out_of_plan_count > 0:
        issues.append(f"Out-of-plan counterfactual models detected ({out_of_plan_count}): {out_of_plan_by_model}")

    # 4. Completeness per role (Seen -> train+dev; Unseen/Cross-Version -> test)
    model_rows: List[Dict[str, Any]] = []

    def _inspect_role(model_name: str, role: str, expected_splits: Sequence[str], min_ratio: float) -> None:
        for sp in expected_splits:
            p_n = int(pass_counts[(sp, model_name)])
            q_n = int(quar_counts[(sp, model_name)])
            tot = p_n + q_n
            pass_ratio = float(p_n / tot) if tot > 0 else 0.0
            status = "OK"
            if p_n == 0:
                status = "MISSING"
                issues.append(f"Missing counterfactual pass records for {role} model '{model_name}' in split '{sp}'")
            elif tot > 0 and pass_ratio < min_ratio:
                status = "LOW_PASS_RATIO"
                warnings.append(
                    f"Low pass ratio for {model_name} ({sp}): {p_n}/{tot} ({pass_ratio:.1%} < {min_ratio:.0%})"
                )
            model_rows.append({
                "role": role,
                "split": sp,
                "model_name": model_name,
                "family": _canonical_creator_family(model_name),
                "pass_count": p_n,
                "quarantine_count": q_n,
                "total_attempted": tot,
                "pass_ratio": pass_ratio,
                "tiers": dict(sorted(tier_counts[(sp, model_name)].items())),
                "status": status,
            })

    for m in seen_models:
        _inspect_role(m, "seen", ("train", "dev"), min_seen_pass_ratio)
    for m in unseen_models:
        _inspect_role(m, "unseen", ("test",), min_unseen_pass_ratio)
    for m in cross_version_models:
        _inspect_role(m, "cross_version", ("test",), min_unseen_pass_ratio)

    return {
        "schema_version": 1,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "plan_path": str(plan_path),
        "human_splits_dir": str(human_splits_dir),
        "counterfactual_file": str(counterfactual_file),
        "quarantine_file": str(quarantine_file) if quarantine_file else None,
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "human_split_counts": split_counts,
        "doc_overlaps": doc_overlaps,
        "pdf_overlaps": pdf_overlaps,
        "chunk_overlaps": chunk_overlaps,
        "family_collisions": family_collisions,
        "seen_models": seen_models,
        "unseen_models": unseen_models,
        "cross_version_models": cross_version_models,
        "total_pass_records": sum(pass_counts.values()),
        "total_quarantine_records": sum(quar_counts.values()),
        "duplicate_key_count": duplicate_key_count,
        "duplicates_by_model": dict(sorted(duplicates_by_model.items())),
        "out_of_plan_count": out_of_plan_count,
        "out_of_plan_by_model": out_of_plan_by_model,
        "corrupt_record_count": corrupt_record_count,
        "corrupt_counts": dict(sorted(corrupt_counts.items())),
        "markdown_record_count": markdown_record_count,
        "model_breakdown": model_rows,
    }


def render_audit_markdown(audit: Dict[str, Any]) -> str:
    """Render audit result dictionary as paper-ready Markdown tables."""
    status_badge = "PASS (0 Leakage, Complete)" if audit["passed"] else "FAILED / PARTIAL"
    n_seen = len(audit.get("seen_models", []))
    n_unseen = len(audit.get("unseen_models", []))
    n_cv = len(audit.get("cross_version_models", []))
    cv_suffix = f" (+{n_cv} Cross-Version)" if n_cv else ""
    lines = [
        f"# {n_seen} Seen -> {n_unseen} Unseen{cv_suffix} Dataset Audit",
        "",
        f"- **Overall Gate:** **{status_badge}**",
        f"- **Audited At:** `{audit['audited_at']}`",
        f"- **Total Passed Counterfactuals:** `{audit['total_pass_records']}` | **Quarantined:** `{audit['total_quarantine_records']}`",
        f"- **Duplicate Counterfactual Keys:** `{audit.get('duplicate_key_count', 0)}`",
        f"- **Out-of-Plan / Corrupt / Markdown Records:** `{audit.get('out_of_plan_count', 0)}` / `{audit.get('corrupt_record_count', 0)}` / `{audit.get('markdown_record_count', 0)}`",
        f"- **Cross-Split Doc Overlaps:** `{audit['doc_overlaps']}`",
        f"- **Cross-Split Chunk Overlaps:** `{audit['chunk_overlaps']}`",
        f"- **Seen/Unseen Family Collisions:** `{len(audit['family_collisions'])}`",
        "",
        "## Model & Split Breakdown",
        "",
        "| Role | Split | Model | Family | Pass | Quar | Pass Rate | p_light | p_med | p_heavy | g_ind | Status |",
        "| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in audit["model_breakdown"]:
        tiers = row["tiers"]
        lines.append(
            f"| {row['role']} | {row['split']} | `{row['model_name']}` | `{row['family']}` | "
            f"{row['pass_count']} | {row['quarantine_count']} | {row['pass_ratio']:.1%} | "
            f"{tiers.get('p_light', 0)} | {tiers.get('p_medium', 0)} | "
            f"{tiers.get('p_heavy', 0)} | {tiers.get('g_independent', 0)} | {row['status']} |"
        )
    if audit["issues"]:
        lines.extend(["", "## Blocking Issues", ""])
        for iss in audit["issues"]:
            lines.append(f"- {iss}")
    if audit["warnings"]:
        lines.extend(["", "## Warnings", ""])
        for w in audit["warnings"]:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/generation_plan_5seen_9unseen_vllm.json"))
    parser.add_argument("--human-splits-dir", type=Path, default=Path("data/splits_stage2_ready"))
    parser.add_argument(
        "--counterfactual-file",
        type=Path,
        default=Path("data/counterfactual_stage2_v2/counterfactual_records.jsonl"),
    )
    parser.add_argument(
        "--quarantine-file",
        type=Path,
        default=Path("data/counterfactual_stage2_v2/quarantine.jsonl"),
    )
    parser.add_argument("--hybrid-output", type=Path, default=Path("data/hybrid_stage2_v4/hybrid_sequences.jsonl"))
    parser.add_argument("--bundle-output", type=Path, default=Path("outputs/gips_dora_gpu_bundle.zip"))
    parser.add_argument("--audit-output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--min-seen-pass-ratio", type=float, default=0.70)
    parser.add_argument("--min-unseen-pass-ratio", type=float, default=0.70)
    parser.add_argument(
        "--dedup-output",
        type=Path,
        default=Path("data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl"),
    )
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--skip-hybrid", action="store_true")
    parser.add_argument("--skip-bundle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    effective_cf = args.counterfactual_file
    if not args.no_dedup:
        dedup_summary = deduplicate_counterfactual_file(args.counterfactual_file, args.dedup_output)
        print("Dedup summary:", json.dumps(dedup_summary, ensure_ascii=False))
        sanitize_summary = sanitize_counterfactual_file(
            args.dedup_output,
            args.dedup_output,
            plan_path=args.plan,
            human_splits_dir=args.human_splits_dir,
        )
        print("Sanitize summary:", json.dumps(sanitize_summary, ensure_ascii=False))
        effective_cf = args.dedup_output

    audit = audit_dataset_integrity(
        plan_path=args.plan,
        human_splits_dir=args.human_splits_dir,
        counterfactual_file=effective_cf,
        quarantine_file=args.quarantine_file,
        min_seen_pass_ratio=args.min_seen_pass_ratio,
        min_unseen_pass_ratio=args.min_unseen_pass_ratio,
    )
    args.audit_output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.audit_output_dir / "DATA_AUDIT_5SEEN_7UNSEEN.json"
    md_path = args.audit_output_dir / "DATA_AUDIT_5SEEN_7UNSEEN.md"
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = render_audit_markdown(audit)
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)

    if not audit["passed"] and not args.allow_partial:
        print("Audit gate FAILED. Re-run with --allow-partial only for diagnostics.", file=sys.stderr)
        return 1

    if not args.skip_hybrid:
        synth = HybridSequenceSynthesizer(seed=args.seed)
        records = synth.synthesize(
            human_splits_dir=args.human_splits_dir,
            counterfactual_files=[effective_cf],
            include_multi_boundary=True,
            include_hp_single_boundary=True,
        )
        args.hybrid_output.parent.mkdir(parents=True, exist_ok=True)
        with args.hybrid_output.open("w", encoding="utf-8") as stream:
            for rec in records:
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
        hybrid_summary = {
            "output": str(args.hybrid_output),
            "total_sequences": len(records),
            "by_split": dict(Counter(r["split"] for r in records)),
            "by_pattern": dict(Counter(r["pattern"] for r in records)),
        }
        print("Hybrid v4 summary:", json.dumps(hybrid_summary, ensure_ascii=False))

    if not args.skip_bundle:
        manifest = build_gpu_bundle(
            repo_root=REPO_ROOT,
            output_zip=args.bundle_output,
            human_splits_dir=args.human_splits_dir,
            counterfactual_file=effective_cf,
            hybrid_file=args.hybrid_output,
            plan_file=args.plan,
        )
        print("Built GPU bundle:", json.dumps({
            "bundle": str(args.bundle_output),
            "file_count": manifest["file_count"],
            "data_line_counts": manifest["data_line_counts"],
        }, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
