#!/usr/bin/env python3
"""Build and verify Kaggle Usability-10/10 Dataset, Checkpoints, and GitHub-Release bundles.

Features:
  - Sanitizes human, counterfactual, and non-CS OOD JSONL schemas to remove internal
    PDF-extraction coordinates and API retry plumbing while maintaining bit-exact
    loader parity (36,812 / 14,435 / 40,897 examples; 372,545 sentences).
  - Regenerates clean anonymized manifests (`human/manifest.json`, `ood_non_cs/manifest.json`)
    stripping all legacy PDF filenames (including real thesis filenames/student IDs) and
    local filesystem paths.
  - Emits Kaggle Explorer CSV previews (`benchmark_overview.csv`, `generator_summary.csv`),
    Gebru et al. `DATASHEET.md`, `DATA_CARD.md`, MLCommons `croissant.jsonld` v1.0, and
    full Kaggle 10/10 `dataset-metadata.json` (title <= 50 chars, subtitle <= 80 chars,
    rich description, keywords, and `resources[]` schemas).
  - Enforces automated parity, Zero-PII / Zero-Filename, metadata, Croissant JSON-LD,
    and SHA-256 verification gates via `--verify`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.gips_pipeline import load_split_examples  # noqa: E402

STUDY_ROOT = REPO_ROOT / "outputs" / "full_study_gcp"
BUNDLES_ROOT = REPO_ROOT / "release_bundles"
DATASET_BUNDLE = BUNDLES_ROOT / "kaggle_dataset_gips_dora"
CKPT_BUNDLE = BUNDLES_ROOT / "kaggle_checkpoints_gips_dora"
FLAGSHIP_BUNDLE = BUNDLES_ROOT / "github_release_flagships"

SRC_HUMAN_DIR = REPO_ROOT / "data" / "splits_stage2_ready"
SRC_CF_DEDUP = REPO_ROOT / "data" / "counterfactual_stage2_v2" / "counterfactual_records_dedup.jsonl"
SRC_HYBRID_V4 = REPO_ROOT / "data" / "hybrid_stage2_v4" / "hybrid_sequences.jsonl"
SRC_OOD_NON_CS = REPO_ROOT / "data" / "ood_non_cs"
SRC_PLAN = REPO_ROOT / "configs" / "generation_plan_5seen_9unseen_vllm.json"
CKPT_MANIFEST_PATH = REPO_ROOT / "checkpoints" / "CHECKPOINT_MANIFEST.json"

HUMAN_KEEP_KEYS = (
    "passage_id",
    "document_id",
    "split",
    "label",
    "text",
    "sentences",
    "sentence_count",
    "approx_tokens",
    "text_sha256",
    "topic_cluster",
)

CF_KEEP_KEYS = (
    "record_id",
    "source_passage_id",
    "source_document_id",
    "split",
    "label_type",
    "label_id",
    "intervention_type",
    "model_name",
    "generator_family",
    "topic_cluster",
    "prompt_template_version",
    "claim_extractor_version",
    "text",
    "sentences",
    "sentence_count",
    "approx_tokens",
)

FORBIDDEN_SANITIZED_KEYS = {
    "bbox",
    "font_size",
    "source_start",
    "source_end",
    "offset",
    "sentence_ids",
    "paragraph_ids",
    "source_spans",
    "heading_path",
    "section_id",
    "run_id",
    "token_budget_method",
    "status",
    "ready",
    "pdf_sha256",
    "provider_family",
    "retry_attempts",
    "claim_extraction_retry_attempts",
    "claim_extraction_fallback_from_model",
    "claim_extraction_fallback_reason",
    "prompt_hash",
    "claim_extraction_prompt_hash",
    "created_at",
    "generation_parameters",
    "file",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_sha256sums(root: Path, *, exclude: set[str] | None = None) -> Path:
    excluded = exclude or {"SHA256SUMS.txt"}
    lines: List[str] = []
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        if rel in excluded or f.name == "SHA256SUMS.txt":
            continue
        lines.append(f"{_sha256_file(f)}  {rel}")
    out = root / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _verify_sha256sums(root: Path) -> int:
    sums_file = root / "SHA256SUMS.txt"
    if not sums_file.is_file():
        raise FileNotFoundError(f"Missing {sums_file}")
    count = 0
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        target = root / rel.strip()
        if not target.is_file():
            raise AssertionError(f"Missing file listed in {sums_file}: {rel}")
        actual = _sha256_file(target)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {target}: {actual} != {expected}")
        count += 1
    return count


def _copy_if_changed(src: Path, dst: Path, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        if expected_sha256 is not None and _sha256_file(dst) == expected_sha256:
            return
        if expected_sha256 is None and _sha256_file(dst) == _sha256_file(src):
            return
    shutil.copy2(src, dst)


def sanitize_human_record(rec: Dict[str, Any], *, split_override: str | None = None) -> Dict[str, Any]:
    """Strip internal PDF extraction fields while keeping exact loader passage_id parity."""
    passage_id = str(rec.get("chunk_id") or rec.get("passage_id") or rec.get("source_passage_id") or "")
    document_id = str(rec.get("document_id") or rec.get("source_document_id") or "")
    out: Dict[str, Any] = {
        "passage_id": passage_id,
        "document_id": document_id,
        "split": str(split_override or rec.get("split") or ""),
        "label": str(rec.get("label") or "human_written"),
        "text": rec["text"],
        "sentences": list(rec.get("sentences") or []),
        "sentence_count": int(rec.get("sentence_count") or len(rec.get("sentences") or [])),
        "approx_tokens": int(rec.get("approx_tokens") or 0),
    }
    if rec.get("text_sha256"):
        out["text_sha256"] = str(rec["text_sha256"])
    topic = rec.get("topic_cluster") or rec.get("topic")
    if topic:
        out["topic_cluster"] = str(topic)
    return out


def sanitize_counterfactual_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Strip internal LLM API/retry plumbing while keeping full GIPS contract parity."""
    out: Dict[str, Any] = {}
    for key in CF_KEEP_KEYS:
        if key == "source_passage_id":
            val = rec.get("source_passage_id") or rec.get("source_chunk_id")
        elif key == "source_document_id":
            val = rec.get("source_document_id") or rec.get("document_id")
        elif key == "model_name":
            val = rec.get("model_name") or rec.get("generator_model")
        elif key == "topic_cluster":
            val = rec.get("topic_cluster") or rec.get("topic")
        else:
            val = rec.get(key)
        if val is not None and val != "":
            out[key] = val
    return out


def _sanitize_human_jsonl_gz(src: Path, dst: Path, *, split_override: str | None = None) -> Dict[str, Any]:
    docs: Counter[str] = Counter()
    passages = 0
    sents = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rt", encoding="utf-8") as fin, gzip.open(dst, "wt", encoding="utf-8", compresslevel=6) as fout:
        for line in fin:
            if not line.strip():
                continue
            clean = sanitize_human_record(json.loads(line), split_override=split_override)
            fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
            docs[clean["document_id"]] += 1
            passages += 1
            sents += len(clean["sentences"])
    return {"documents": len(docs), "passages": passages, "sentences": sents, "doc_chunks": dict(sorted(docs.items()))}


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_croissant_jsonld(kaggle_user: str, dataset_stats: Dict[str, Any], github_user: str = "XLaiHuy") -> Dict[str, Any]:
    """Generate MLCommons Croissant 1.0 JSON-LD metadata for Kaggle / HuggingFace / Google Dataset Search."""
    slug = f"{kaggle_user}/gips-dora-vietnamese-hpg-benchmark"

    def _file_obj(rel: str, fmt: str, desc: str) -> Dict[str, Any]:
        p = DATASET_BUNDLE / rel
        return {
            "@type": "cr:FileObject",
            "@id": rel,
            "name": Path(rel).name,
            "contentUrl": rel,
            "encodingFormat": fmt,
            "contentSize": f"{p.stat().st_size} B",
            "sha256": _sha256_file(p),
            "description": desc,
        }

    file_specs = [
        ("benchmark_overview.csv", "text/csv", "Split-level summary across Train, Dev, and Unseen OOD Test."),
        ("generator_summary.csv", "text/csv", "Per-generator counterfactual counts across 5 Seen and 9 Unseen LLMs."),
        ("dataset_stats.json", "application/json", "Machine-readable corpus statistics and split breakdown."),
        ("human/train.jsonl.gz", "application/gzip", "Sanitized human thesis passages (Train split, 294 docs)."),
        ("human/dev.jsonl.gz", "application/gzip", "Sanitized human thesis passages (Dev split, 39 docs)."),
        ("human/test.jsonl.gz", "application/gzip", "Sanitized human thesis passages (Test split, 37 docs)."),
        ("counterfactual/train.jsonl", "application/x-ndjson", "Sanitized P/G counterfactuals from 5 Seen LLMs (Train split)."),
        ("counterfactual/dev.jsonl", "application/x-ndjson", "Sanitized P/G counterfactuals from 5 Seen LLMs (Dev split)."),
        ("counterfactual/test.jsonl", "application/x-ndjson", "Sanitized P/G counterfactuals from 9 Unseen OOD LLMs (Test split)."),
        ("hybrid/train.jsonl", "application/x-ndjson", "Symmetric 7-pattern hybrid segmentation sequences (Train split)."),
        ("hybrid/dev.jsonl", "application/x-ndjson", "Symmetric 7-pattern hybrid segmentation sequences (Dev split)."),
        ("hybrid/test.jsonl", "application/x-ndjson", "Symmetric 7-pattern hybrid segmentation sequences (Test split)."),
        ("ood_non_cs/non_cs_chunks.jsonl.gz", "application/gzip", "Held-out non-CS domain-shift sanity passages (9 docs)."),
    ]
    distributions = [_file_obj(rel, fmt, desc) for rel, fmt, desc in file_specs]

    def _field(fid: str, name: str, dtype: str, source_file: str, col: str, desc: str) -> Dict[str, Any]:
        return {
            "@type": "cr:Field",
            "@id": fid,
            "name": name,
            "dataType": dtype,
            "description": desc,
            "source": {
                "fileObject": {"@id": source_file},
                "extract": {"column": col} if source_file.endswith(".csv") else {"jsonPath": f"$.{col}"},
            },
        }

    record_sets = [
        {
            "@type": "cr:RecordSet",
            "@id": "benchmark_overview",
            "name": "benchmark_overview",
            "description": "Aggregate document, passage, sequence, and H/P/G sentence counts by split.",
            "field": [
                _field("bo/split", "split", "sc:Text", "benchmark_overview.csv", "split", "Dataset split name"),
                _field("bo/docs", "documents", "sc:Integer", "benchmark_overview.csv", "documents", "Unique anonymized documents"),
                _field("bo/total_sent", "total_sentences", "sc:Integer", "benchmark_overview.csv", "total_sentences", "Total labeled sentences"),
                _field("bo/pool", "generator_pool", "sc:Text", "benchmark_overview.csv", "generator_pool", "Seen vs Unseen LLM pool"),
            ],
        },
        {
            "@type": "cr:RecordSet",
            "@id": "human_passages",
            "name": "human_passages",
            "description": "Pre-ChatGPT (2007-2022) Vietnamese CS academic passages (class H).",
            "field": [
                _field("hp/pid", "passage_id", "sc:Text", "human/train.jsonl.gz", "passage_id", "Unique passage identifier"),
                _field("hp/did", "document_id", "sc:Text", "human/train.jsonl.gz", "document_id", "Anonymized SHA-256 thesis ID"),
                _field("hp/split", "split", "sc:Text", "human/train.jsonl.gz", "split", "Document-disjoint split"),
                _field("hp/text", "text", "sc:Text", "human/train.jsonl.gz", "text", "Vietnamese academic passage text"),
                _field("hp/sents", "sentences", "sc:Text", "human/train.jsonl.gz", "sentences", "Ordered list of sentence strings"),
            ],
        },
        {
            "@type": "cr:RecordSet",
            "@id": "counterfactual_passages",
            "name": "counterfactual_passages",
            "description": "Matched P (paraphrased) and G (independent) LLM counterfactual passages.",
            "field": [
                _field("cf/rid", "record_id", "sc:Text", "counterfactual/train.jsonl", "record_id", "Unique counterfactual record ID"),
                _field("cf/spid", "source_passage_id", "sc:Text", "counterfactual/train.jsonl", "source_passage_id", "Paired human passage_id"),
                _field("cf/ltype", "label_type", "sc:Text", "counterfactual/train.jsonl", "label_type", "Class label P or G"),
                _field("cf/tier", "intervention_type", "sc:Text", "counterfactual/train.jsonl", "intervention_type", "p_light, p_medium, p_heavy, or g_independent"),
                _field("cf/model", "model_name", "sc:Text", "counterfactual/train.jsonl", "model_name", "Generator LLM identifier"),
                _field("cf/text", "text", "sc:Text", "counterfactual/train.jsonl", "text", "Generated Vietnamese passage"),
            ],
        },
        {
            "@type": "cr:RecordSet",
            "@id": "hybrid_sequences",
            "name": "hybrid_sequences",
            "description": "Mixed-provenance 7-pattern hybrid sequences for sentence-level classification and boundary localization.",
            "field": [
                _field("hyb/sid", "sequence_id", "sc:Text", "hybrid/train.jsonl", "sequence_id", "Unique hybrid sequence ID"),
                _field("hyb/pat", "pattern", "sc:Text", "hybrid/train.jsonl", "pattern", "Boundary pattern (H-P, P-H, H-G, G-H, H-P-H, H-G-H, H-P-G-H)"),
                _field("hyb/lbls", "sentence_labels", "sc:Integer", "hybrid/train.jsonl", "sentence_labels", "Per-sentence integer labels {0=H, 1=P, 2=G}"),
                _field("hyb/bnd", "boundary_indices", "sc:Integer", "hybrid/train.jsonl", "boundary_indices", "Transition sentence indices"),
                _field("hyb/text", "text", "sc:Text", "hybrid/train.jsonl", "text", "Full hybrid document passage"),
            ],
        },
    ]

    return {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "citeAs": "cr:citeAs",
            "column": "cr:column",
            "conformsTo": "dct:conformsTo",
            "cr": "http://mlcommons.org/croissant/",
            "data": {"@id": "cr:data", "@type": "@json"},
            "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
            "dct": "http://purl.org/dc/terms/",
            "extract": "cr:extract",
            "field": "cr:field",
            "fileObject": "cr:fileObject",
            "format": "cr:format",
            "jsonPath": "cr:jsonPath",
            "recordSet": "cr:recordSet",
            "sc": "https://schema.org/",
            "source": "cr:source",
        },
        "@type": "sc:Dataset",
        "name": "GIPS-DoRA Vietnamese AI-Text H/P/G Benchmark",
        "description": (
            f"Pre-ChatGPT (2007-2022) Vietnamese academic human-vs-AI provenance and boundary segmentation benchmark "
            f"containing {dataset_stats['total_sentences']:,} labeled sentences across {dataset_stats['counterfactual']['total_records']:,} "
            f"counterfactuals and {dataset_stats['hybrid']['total_sequences']:,} 7-pattern hybrid sequences generated by 14 LLMs "
            f"(5 Seen Train/Dev, 9 Unseen OOD Test)."
        ),
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "url": f"https://www.kaggle.com/datasets/{slug}",
        "version": "1.0.0",
        "inLanguage": "vi",
        "creator": {"@type": "Person", "name": github_user, "url": f"https://github.com/{github_user}"},
        "citeAs": (
            f"@misc{{gips_dora_vietnamese_2026, author={{{github_user}}}, "
            "title={GIPS-DoRA Vietnamese Academic AI-Text Provenance & Hybrid Segmentation Benchmark}, year={2026}}"
        ),
        "distribution": distributions,
        "recordSet": record_sets,
    }


def _build_datasheet_md(human_stats: Dict[str, Any], cf_counts: Counter[str], hyb_counts: Counter[str], total_sents: int, kaggle_user: str, github_user: str = "XLaiHuy") -> str:
    return f"""# Datasheet: GIPS-DoRA Vietnamese Academic AI-Text Provenance & Hybrid Benchmark

Prepared following **Datasheets for Datasets** (Gebru et al., *Communications of the ACM*, 2021) and **Data Statements for Natural Language Processing** (Bender & Friedman, *TACL*, 2018).

---

## 1. Motivation
- **Purpose:** Enable rigorous, leakage-free evaluation of sentence-level AI-text provenance classification (**H** = Human, **P** = AI-Paraphrased, **G** = AI-Generated) and mixed-authorship boundary localization in **Academic Vietnamese** (`vi`).
- **Creators & Codebase:** Built for the **GIPS-DoRA** project (`https://github.com/{github_user}/-GIPS-DoRA`).

## 2. Composition
- **Size & Split Counts:** `{total_sents:,}` total labeled sentences across `{sum(human_stats[s]['passages'] for s in ('train','dev','test')):,}` human passages (`370` CS theses), `{sum(cf_counts.values()):,}` paired counterfactuals, `{sum(hyb_counts.values()):,}` 7-pattern hybrid sequences, plus `624` non-CS OOD sanity passages (`9` docs under `ood_non_cs/`).
  - **Train:** `{human_stats['train']['documents']}` docs | `{human_stats['train']['passages']:,}` H | `{cf_counts['train']:,}` CF (`5` Seen LLMs) | `{hyb_counts['train']:,}` Hybrids
  - **Dev:** `{human_stats['dev']['documents']}` docs | `{human_stats['dev']['passages']:,}` H | `{cf_counts['dev']:,}` CF (`5` Seen LLMs) | `{hyb_counts['dev']:,}` Hybrids
  - **Test (OOD):** `{human_stats['test']['documents']}` docs | `{human_stats['test']['passages']:,}` H | `{cf_counts['test']:,}` CF (`9` Held-Out Unseen LLMs) | `{hyb_counts['test']:,}` Hybrids
- **Anonymization & Confidentiality:** Every thesis is keyed exclusively by an irreversible **SHA-256 `document_id`**. All front covers, institutional headers, author/advisor names, student IDs, acknowledgements, references, raw source PDFs, and original filenames have been completely removed.

## 3. Collection Process
- **Pre-ChatGPT Temporal Assurance:** Human passages were extracted from `507` publicly accessible Vietnamese CS/IT academic theses and capstone reports published between **2007 and 2022**, predating mainstream generative LLM usage.
- **Counterfactual Tiers:** `4` structured interventions (`p_light`, `p_medium`, `p_heavy` $\to$ `P`; fact-tuple grounded `g_independent` $\to$ `G`) generated across `14` distinct LLMs partitioned cleanly into `5` Seen (`Train/Dev`) and `9` Unseen OOD (`Test`).

## 4. Preprocessing, Cleaning & Anti-Leakage Audits
- Layout audit via PyMuPDF (`427` clean PDFs, `97.9%` chunk replay pass rate), followed by Stage-2 filtering dropping broken glyphs, `< 48` approximate tokens, `< 2` sentences, glued syllables, and isolating `5-gram` shingle (`Jaccard >= 0.80`) near-duplicates.
- Document-disjoint train/dev/test splitting (`SHA-256 document_id`) was executed **before** any counterfactual generation.
- Length-only logistic regression control achieves only **`0.2908`** 3-class Macro-F1 on Test, confirming minimal surface-length shortcut bias.
- Internal PDF bounding boxes, API provider routing metadata, and original PDF filenames are stripped from this Kaggle release (`--verify` Zero-PII Gate).

## 5. Uses & Ethical Safeguards
- **Intended Uses:** Research on out-of-distribution AI-text detection, sentence-level boundary segmentation, probability calibration, and low-FPR (`1% / 5%` Human FPR) selective abstention.
- **Out-of-Scope / Prohibited Uses:** Commercial resale or automated punitive academic-integrity decisions without human-in-the-loop review and calibrated abstention thresholds.

## 6. Distribution & Machine-Readable Formats
- Hosted on Kaggle (`{kaggle_user}/gips-dora-vietnamese-hpg-benchmark`) under **`CC-BY-NC-SA-4.0`**.
- Includes sanitized JSONL/JSONL.GZ splits, CSV preview tables (`benchmark_overview.csv`, `generator_summary.csv`), `dataset-metadata.json`, `croissant.jsonld` (MLCommons Croissant v1.0), and `SHA256SUMS.txt`.

## 7. Maintenance
- Version `1.0.0` (frozen benchmark aligned with the unified 38-run empirical study and `CHECKPOINT_MANIFEST.json`).
"""


def _build_dataset_bundle(kaggle_user: str, github_user: str = "XLaiHuy") -> Dict[str, Any]:
    DATASET_BUNDLE.mkdir(parents=True, exist_ok=True)
    human_out = DATASET_BUNDLE / "human"
    cf_out = DATASET_BUNDLE / "counterfactual"
    hyb_out = DATASET_BUNDLE / "hybrid"
    ood_out = DATASET_BUNDLE / "ood_non_cs"
    cfg_out = DATASET_BUNDLE / "configs"
    for d in (human_out, cf_out, hyb_out, ood_out, cfg_out):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Sanitize pre-split Human JSONL.GZ splits & stats (zero raw PDFs/bboxes)
    human_stats: Dict[str, Any] = {}
    for sp in ("train", "dev", "test"):
        st = _sanitize_human_jsonl_gz(SRC_HUMAN_DIR / f"{sp}.jsonl.gz", human_out / f"{sp}.jsonl.gz", split_override=sp)
        human_stats[sp] = {"documents": st["documents"], "passages": st["passages"], "sentences": st["sentences"]}
    _copy_if_changed(SRC_HUMAN_DIR / "stats.json", human_out / "stats.json")
    human_manifest = {
        "schema_version": 2,
        "anonymized": True,
        "splits": human_stats,
        "sha256": {
            "train.jsonl.gz": _sha256_file(human_out / "train.jsonl.gz"),
            "dev.jsonl.gz": _sha256_file(human_out / "dev.jsonl.gz"),
            "test.jsonl.gz": _sha256_file(human_out / "test.jsonl.gz"),
            "stats.json": _sha256_file(human_out / "stats.json"),
        },
    }
    (human_out / "manifest.json").write_text(json.dumps(human_manifest, indent=2) + "\n", encoding="utf-8")

    # 2. Sanitize & split counterfactual_records_dedup.jsonl cleanly into train/dev/test
    cf_counts: Counter[str] = Counter()
    cf_models: Dict[str, Counter[str]] = {"train": Counter(), "dev": Counter(), "test": Counter()}
    cf_tiers: Dict[str, Counter[str]] = {"train": Counter(), "dev": Counter(), "test": Counter()}
    cf_handles = {
        sp: (cf_out / f"{sp}.jsonl").open("w", encoding="utf-8", newline="\n")
        for sp in ("train", "dev", "test")
    }
    try:
        with SRC_CF_DEDUP.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sp = str(rec.get("split", ""))
                if sp not in cf_handles:
                    raise ValueError(f"Unexpected split {sp!r} in {SRC_CF_DEDUP}")
                clean_rec = sanitize_counterfactual_record(rec)
                cf_handles[sp].write(json.dumps(clean_rec, ensure_ascii=False) + "\n")
                cf_counts[sp] += 1
                cf_models[sp][str(clean_rec.get("model_name") or "?")] += 1
                cf_tiers[sp][str(clean_rec.get("intervention_type") or "?")] += 1
    finally:
        for h in cf_handles.values():
            h.close()

    expected_cf = {"train": 7716, "dev": 3852, "test": 11801}
    for sp, exp in expected_cf.items():
        if cf_counts[sp] != exp:
            raise AssertionError(f"CF split {sp} count {cf_counts[sp]} != {exp}")

    # 3. Split hybrid_sequences.jsonl cleanly into train/dev/test
    hyb_counts: Counter[str] = Counter()
    hyb_patterns: Dict[str, Counter[str]] = {"train": Counter(), "dev": Counter(), "test": Counter()}
    hyb_handles = {
        sp: (hyb_out / f"{sp}.jsonl").open("w", encoding="utf-8", newline="\n")
        for sp in ("train", "dev", "test")
    }
    try:
        with SRC_HYBRID_V4.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sp = str(rec.get("split", ""))
                if sp not in hyb_handles:
                    raise ValueError(f"Unexpected split {sp!r} in {SRC_HYBRID_V4}")
                hyb_handles[sp].write(line if line.endswith("\n") else line + "\n")
                hyb_counts[sp] += 1
                hyb_patterns[sp][str(rec.get("pattern_name") or rec.get("pattern") or "?")] += 1
    finally:
        for h in hyb_handles.values():
            h.close()

    expected_hyb = {"train": 17694, "dev": 8854, "test": 27428}
    for sp, exp in expected_hyb.items():
        if hyb_counts[sp] != exp:
            raise AssertionError(f"Hybrid split {sp} count {hyb_counts[sp]} != {exp}")

    # 4. Sanitize non-CS OOD & regenerate completely anonymized ood_non_cs/manifest.json (zero student names/PDFs!)
    ood_st = _sanitize_human_jsonl_gz(SRC_OOD_NON_CS / "non_cs_chunks.jsonl.gz", ood_out / "non_cs_chunks.jsonl.gz", split_override="ood_non_cs")
    ood_manifest = {
        "schema_version": 2,
        "anonymized": True,
        "domain_label": "non_cs_ood",
        "document_count": ood_st["documents"],
        "chunks": ood_st["passages"],
        "documents": [{"document_id": did, "chunks": cnt} for did, cnt in ood_st["doc_chunks"].items()],
        "sha256": {"non_cs_chunks.jsonl.gz": _sha256_file(ood_out / "non_cs_chunks.jsonl.gz")},
    }
    (ood_out / "manifest.json").write_text(json.dumps(ood_manifest, indent=2) + "\n", encoding="utf-8")
    _copy_if_changed(SRC_PLAN, cfg_out / SRC_PLAN.name)

    # 5. Compute exact sentence class counts from loader directly on sanitized files
    plan = json.loads(SRC_PLAN.read_text(encoding="utf-8"))
    seen = list(plan["seen_models"])
    unseen = list(plan["unseen_models"])
    _, san_man = load_split_examples(
        human_out,
        [cf_out],
        hybrid_files=[hyb_out],
        evaluate_test=True,
        train_generator_models=seen,
        test_generator_models=unseen,
    )
    class_counts = san_man["class_counts"]
    total_sents = sum(sum(class_counts[sp].values()) for sp in ("train", "dev", "test"))

    dataset_stats = {
        "schema_version": 2,
        "provenance": "Pre-ChatGPT Vietnamese CS theses (2007-2022) from public university repositories; anonymized SHA-256 document_id; non-commercial research-only.",
        "total_sentences": total_sents,
        "sentence_class_counts": class_counts,
        "human": human_stats,
        "ood_non_cs": {"documents": ood_st["documents"], "chunks": ood_st["passages"], "sentences": ood_st["sentences"]},
        "counterfactual": {
            "total_records": sum(cf_counts.values()),
            "by_split": dict(cf_counts),
            "by_model": {sp: dict(sorted(c.items())) for sp, c in cf_models.items()},
            "by_tier": {sp: dict(sorted(c.items())) for sp, c in cf_tiers.items()},
        },
        "hybrid": {
            "total_sequences": sum(hyb_counts.values()),
            "by_split": dict(hyb_counts),
            "by_pattern": {sp: dict(sorted(c.items())) for sp, c in hyb_patterns.items()},
        },
    }
    (DATASET_BUNDLE / "dataset_stats.json").write_text(
        json.dumps(dataset_stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 6. Write 2 Kaggle Explorer CSV tables
    overview_rows = [
        {
            "split": sp,
            "documents": human_stats[sp]["documents"],
            "human_passages": human_stats[sp]["passages"],
            "counterfactual_records": cf_counts[sp],
            "hybrid_sequences": hyb_counts[sp],
            "total_sentences": sum(class_counts[sp].values()),
            "human_sentences": class_counts[sp]["H"],
            "paraphrased_sentences": class_counts[sp]["P"],
            "generated_sentences": class_counts[sp]["G"],
            "generator_pool": "9 Unseen OOD LLMs" if sp == "test" else "5 Seen LLMs",
        }
        for sp in ("train", "dev", "test")
    ]
    _write_csv(
        DATASET_BUNDLE / "benchmark_overview.csv",
        list(overview_rows[0].keys()),
        overview_rows,
    )

    gen_rows = []
    for m_name in seen:
        tr_c, dv_c = cf_models["train"][m_name], cf_models["dev"][m_name]
        gen_rows.append(
            {
                "role": "Seen",
                "split_scope": "train+dev",
                "model_name": m_name,
                "train_cf_count": tr_c,
                "dev_cf_count": dv_c,
                "test_cf_count": 0,
                "total_cf_count": tr_c + dv_c,
            }
        )
    for m_name in unseen:
        te_c = cf_models["test"][m_name]
        gen_rows.append(
            {
                "role": "Unseen OOD",
                "split_scope": "test",
                "model_name": m_name,
                "train_cf_count": 0,
                "dev_cf_count": 0,
                "test_cf_count": te_c,
                "total_cf_count": te_c,
            }
        )
    _write_csv(
        DATASET_BUNDLE / "generator_summary.csv",
        list(gen_rows[0].keys()),
        gen_rows,
    )

    # 7. Write DATASHEET.md, DATA_CARD.md, croissant.jsonld, and full Kaggle 10/10 dataset-metadata.json
    (DATASET_BUNDLE / "DATASHEET.md").write_text(
        _build_datasheet_md(human_stats, cf_counts, hyb_counts, total_sents, kaggle_user, github_user),
        encoding="utf-8",
    )

    data_card = f"""# GIPS-DoRA Vietnamese Academic AI-Text Provenance & Hybrid Benchmark

> Official Kaggle Dataset for **GIPS-DoRA** (`https://github.com/{github_user}/-GIPS-DoRA`). Complete 7-section ethics & collection documentation in [`DATASHEET.md`](DATASHEET.md) and machine-readable MLCommons Croissant metadata in [`croissant.jsonld`](croissant.jsonld).

## 1. Quick Summary
- **Language & Domain:** Academic Vietnamese (`vi`), `370` Computer Science theses (`2007–2022`, pre-ChatGPT) + `9` non-CS OOD documents.
- **Scale:** **`{total_sents:,}`** labeled sentences (`{class_counts['train']['H']+class_counts['dev']['H']+class_counts['test']['H']:,}` `H`, `{class_counts['train']['P']+class_counts['dev']['P']+class_counts['test']['P']:,}` `P`, `{class_counts['train']['G']+class_counts['dev']['G']+class_counts['test']['G']:,}` `G`), `{sum(cf_counts.values()):,}` counterfactuals (`5` Seen Train/Dev, `9` Unseen OOD Test), `{sum(hyb_counts.values()):,}` 7-pattern hybrid sequences.
- **Privacy & License:** Zero raw PDFs, zero filenames, zero author/PII metadata (`SHA-256 document_id` keys only). Strictly **non-commercial research (`CC-BY-NC-SA-4.0`)**.

## 2. Directory Layout & Kaggle Explorer Tables
- `benchmark_overview.csv` & `generator_summary.csv`: Interactive summary tables rendered directly in Kaggle Data Explorer.
- `human/{{train,dev,test}}.jsonl.gz`: Pre-split sanitized human thesis passages (`{human_stats['train']['passages']:,} / {human_stats['dev']['passages']:,} / {human_stats['test']['passages']:,}`).
- `counterfactual/{{train,dev,test}}.jsonl`: Sanitized 4-tier `P/G` records (`{cf_counts['train']:,} / {cf_counts['dev']:,} / {cf_counts['test']:,}`).
- `hybrid/{{train,dev,test}}.jsonl`: 7 symmetric boundary patterns (`{hyb_counts['train']:,} / {hyb_counts['dev']:,} / {hyb_counts['test']:,}`).
- `ood_non_cs/non_cs_chunks.jsonl.gz`: `9` held-out non-CS OOD documents (`{ood_st['passages']}` chunks).
- `croissant.jsonld` & `SHA256SUMS.txt`: MLCommons Croissant v1.0 schema and checksum integrity manifest.

## 3. CLI Usage
```bash
python scripts/train_gips_dora.py \\
  --human-splits-dir /kaggle/input/gips-dora-vietnamese-hpg-benchmark/human \\
  --counterfactual-files /kaggle/input/gips-dora-vietnamese-hpg-benchmark/counterfactual \\
  --hybrid-files /kaggle/input/gips-dora-vietnamese-hpg-benchmark/hybrid \\
  --encoder-model FacebookAI/xlm-roberta-large --adapter-mode gips_dora --rank 16
```
"""
    (DATASET_BUNDLE / "DATA_CARD.md").write_text(data_card, encoding="utf-8")

    croissant = _build_croissant_jsonld(kaggle_user, dataset_stats, github_user)
    (DATASET_BUNDLE / "croissant.jsonld").write_text(
        json.dumps(croissant, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    kaggle_desc = (
        "### Overview\n"
        f"The **GIPS-DoRA Vietnamese Academic AI-Text Provenance & Hybrid Benchmark** contains **{total_sents:,} labeled sentences** "
        "designed for sentence-level tri-class AI-text provenance detection (**H** = Human, **P** = AI-Paraphrased, **G** = Independently Generated AI) "
        "and mixed-authorship boundary localization under strict **Out-of-Distribution (OOD)** generator evaluation.\n\n"
        "### Zero-Leakage & OOD Evaluation Protocol\n"
        f"- **Pre-ChatGPT Human Source:** Extracted from 507 public Vietnamese CS theses (2007–2022), deduplicated via 5-gram shingle isolation (`Jaccard >= 0.80`) into **{sum(human_stats[s]['documents'] for s in ('train','dev','test'))} CS docs** (`14,799` passages) + `9` held-out non-CS OOD docs.\n"
        f"- **Document-Disjoint Splits:** Train (`294` docs / `146,444` sents), Dev (`39` docs / `59,462` sents), and Test (`37` docs / `166,639` sents) are partitioned by irreversible `SHA-256 document_id` *prior to LLM generation*.\n"
        "- **5 Seen vs. 9 Unseen LLMs:** `GPT-6-luna`, `Llama-3.3-70B-Instruct`, `DeepSeek-V4.1-Flash`, `GLM-4-9B`, and `Phi-4` appear strictly in Train/Dev (`11,568` CFs), while `Qwen3.8-27B`, `Claude-Haiku-5.5`, `Gemma-4-31B`, `Gemini-3.5-Flash-Lite`, `MiniMax-M3`, `Kimi-K2.6`, `NVIDIA-Nemotron-3-Ultra`, `Laguna-xs-2.1`, and `Mistral-small-2603` appear strictly in Test (`11,801` CFs).\n"
        "- **7 Symmetric Hybrid Patterns:** `53,976` mixed sequences (`H-P`, `P-H`, `H-G`, `G-H`, `H-P-H`, `H-G-H`, `H-P-G-H`) audited against surface-length shortcuts (`0.2908` length-only F1).\n\n"
        "### Provenance, Ethics & Schema\n"
        "- Covers, author names, student IDs, original PDF filenames, and internal extraction bounding boxes are completely stripped (**Zero-PII Verified**).\n"
        "- Code & 3D architecture figures: `https://github.com/" + github_user + "/-GIPS-DoRA`\n"
        "- Includes MLCommons `croissant.jsonld`, Gebru et al. `DATASHEET.md`, and `SHA256SUMS.txt`."
    )
    metadata = {
        "title": "GIPS-DoRA Vietnamese AI-Text H/P/G Benchmark",
        "id": f"{kaggle_user}/gips-dora-vietnamese-hpg-benchmark",
        "subtitle": "372,545 Vietnamese academic sentences (H/P/G) across 14 LLMs & 7 hybrid patterns",
        "description": kaggle_desc,
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
        "keywords": ["nlp", "text", "deep learning", "linguistics", "education"],
        "resources": [
            {
                "path": "benchmark_overview.csv",
                "description": "Split-level corpus counts across Train, Dev, and Unseen OOD Test.",
                "schema": {
                    "fields": [
                        {"name": "split", "type": "string", "description": "Dataset partition (train, dev, test)"},
                        {"name": "documents", "type": "integer", "description": "Document-disjoint thesis count"},
                        {"name": "human_passages", "type": "integer", "description": "Human-authored passages (H)"},
                        {"name": "counterfactual_records", "type": "integer", "description": "Paired P/G counterfactuals"},
                        {"name": "hybrid_sequences", "type": "integer", "description": "7-pattern mixed hybrid sequences"},
                        {"name": "total_sentences", "type": "integer", "description": "Total labeled sentences in split"},
                        {"name": "human_sentences", "type": "integer", "description": "Human sentence count (class 0)"},
                        {"name": "paraphrased_sentences", "type": "integer", "description": "AI paraphrased sentence count (class 1)"},
                        {"name": "generated_sentences", "type": "integer", "description": "AI independent sentence count (class 2)"},
                        {"name": "generator_pool", "type": "string", "description": "5 Seen LLMs or 9 Unseen OOD LLMs"},
                    ]
                },
            },
            {
                "path": "generator_summary.csv",
                "description": "Counterfactual sample distribution across all 14 LLMs (5 Seen vs 9 Unseen).",
                "schema": {
                    "fields": [
                        {"name": "role", "type": "string", "description": "Seen or Unseen OOD"},
                        {"name": "split_scope", "type": "string", "description": "Allowed split usage"},
                        {"name": "model_name", "type": "string", "description": "LLM identifier"},
                        {"name": "train_cf_count", "type": "integer", "description": "Train counterfactual count"},
                        {"name": "dev_cf_count", "type": "integer", "description": "Dev counterfactual count"},
                        {"name": "test_cf_count", "type": "integer", "description": "Test counterfactual count"},
                        {"name": "total_cf_count", "type": "integer", "description": "Total counterfactuals generated by model"},
                    ]
                },
            },
            {
                "path": "counterfactual/test.jsonl",
                "description": "Unseen OOD counterfactuals from 9 held-out LLMs (plus train.jsonl & dev.jsonl from 5 Seen LLMs).",
            },
            {
                "path": "hybrid/test.jsonl",
                "description": "Symmetric 7-pattern hybrid sequences with sentence_labels and boundary_indices (plus train.jsonl & dev.jsonl).",
            },
            {
                "path": "human/train.jsonl",
                "description": "Sanitized pre-ChatGPT Vietnamese CS thesis passages (plus dev.jsonl & test.jsonl).",
            },
            {
                "path": "croissant.jsonld",
                "description": "MLCommons Croissant v1.0 machine-readable dataset metadata.",
            },
        ],
    }
    (DATASET_BUNDLE / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_sha256sums(DATASET_BUNDLE)
    return dataset_stats


def _build_checkpoints_bundles(kaggle_user: str, github_user: str = "XLaiHuy") -> Dict[str, Any]:
    manifest = json.loads(CKPT_MANIFEST_PATH.read_text(encoding="utf-8"))
    CKPT_BUNDLE.mkdir(parents=True, exist_ok=True)
    FLAGSHIP_BUNDLE.mkdir(parents=True, exist_ok=True)

    copied_all = 0
    copied_flagships = 0
    flagship_notes: List[str] = [
        "# GIPS-DoRA Flagship Checkpoints (`seed=42`, GitHub Releases)",
        "",
        "| Asset | Backbone | Unseen OOD F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR ↑ | Size (Bytes) | SHA-256 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for entry in manifest["checkpoints"]:
        src = STUDY_ROOT / entry["source_rel_path"]
        if not src.is_file():
            raise FileNotFoundError(f"Missing checkpoint {src}")
        dst_all = CKPT_BUNDLE / entry["kaggle_rel_path"]
        _copy_if_changed(src, dst_all, expected_sha256=entry["sha256"])
        copied_all += 1

        if entry["is_flagship"]:
            dst_flag = FLAGSHIP_BUNDLE / f"{entry['run_id']}.pt"
            _copy_if_changed(src, dst_flag, expected_sha256=entry["sha256"])
            copied_flagships += 1
            m = entry["metrics"]
            flagship_notes.append(
                f"| `{dst_flag.name}` | {entry['backbone']} | "
                f"{m['unseen_macro_f1']:.4f} | {m['overall_macro_f1']:.4f} | "
                f"{m['exact_boundary_f1']:.4f} | {m['multiclass_ece_15bin']:.4f} | "
                f"{m['tpr_at_5pct_fpr']:.4f} | {entry['size_bytes']:,} | `{entry['sha256']}` |"
            )

    shutil.copy2(CKPT_MANIFEST_PATH, CKPT_BUNDLE / "CHECKPOINT_MANIFEST.json")
    (CKPT_BUNDLE / "README.md").write_text(
        (REPO_ROOT / "checkpoints" / "README.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    ckpt_desc = (
        "### Overview\n"
        "Complete archive of all **35 trained PyTorch checkpoints** (`5.19 GiB`) evaluated across the unified **GIPS-DoRA** benchmark "
        "(`XLM-RoBERTa-large`, `Qwen2.5-3B`, `BiLSTM-CRF`, and `TextCNN-CRF` across seeds `{42, 43, 44}`), accompanied by "
        "`CHECKPOINT_MANIFEST.json` and `SHA256SUMS.txt`.\n\n"
        "### Paired Resources\n"
        f"- **Dataset Bundle:** `{kaggle_user}/gips-dora-vietnamese-hpg-benchmark`\n"
        f"- **Code & Evaluation CLI:** `https://github.com/{github_user}/-GIPS-DoRA`\n"
        "- **Permitted Use:** Non-commercial academic research (`CC-BY-NC-SA-4.0`)."
    )
    ckpt_meta = {
        "title": "GIPS-DoRA Trained Checkpoints (35 Neural Runs)",
        "id": f"{kaggle_user}/gips-dora-vietnamese-checkpoints",
        "subtitle": "35 PyTorch checkpoints (XLM-R-large, Qwen2.5-3B, baselines) with SHA-256 index",
        "description": ckpt_desc,
        "isPrivate": True,
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
        "keywords": ["pytorch", "nlp", "text", "deep learning", "education"],
        "resources": [
            {
                "path": "CHECKPOINT_MANIFEST.json",
                "description": "SHA-256 index, file sizes, adapter modes, and test metrics for all 35 .pt checkpoints.",
            },
            {
                "path": "README.md",
                "description": "Flagship checkpoint guide and CLI evaluation instructions.",
            },
        ],
    }
    (CKPT_BUNDLE / "dataset-metadata.json").write_text(
        json.dumps(ckpt_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_sha256sums(CKPT_BUNDLE)

    (FLAGSHIP_BUNDLE / "RELEASE_NOTES.md").write_text("\n".join(flagship_notes) + "\n", encoding="utf-8")
    _write_sha256sums(FLAGSHIP_BUNDLE)
    return {"copied_checkpoints": copied_all, "copied_flagships": copied_flagships}


def _audit_zero_pii_and_metadata() -> Dict[str, Any]:
    """Assert zero PDF filenames, zero local paths, zero forbidden keys, and valid Kaggle/Croissant specs."""
    # 1. Zero PDF filenames / local host paths in manifests & JSON metadata
    for rel in ("human/manifest.json", "ood_non_cs/manifest.json", "dataset_stats.json", "croissant.jsonld"):
        txt = (DATASET_BUNDLE / rel).read_text(encoding="utf-8")
        if re.search(r"\.pdf\b", txt, flags=re.IGNORECASE):
            raise AssertionError(f"Zero-PII audit failed: '.pdf' reference found inside {rel}")
        for forbidden_substr in ("C:\\Users", "D:\\Documents", "reports/per_pdf_audit", "data/splits_clean_v2"):
            if forbidden_substr in txt:
                raise AssertionError(f"Zero-PII audit failed: internal path {forbidden_substr!r} in {rel}")

    ood_m = json.loads((DATASET_BUNDLE / "ood_non_cs" / "manifest.json").read_text(encoding="utf-8"))
    for doc_entry in ood_m.get("documents", []):
        if "file" in doc_entry:
            raise AssertionError("Zero-PII audit failed: 'file' key present in ood_non_cs/manifest.json")

    # 2. Validate ALL JSONL records in human/, counterfactual/, ood_non_cs/ have zero stripped keys
    checked_records = 0
    for gz_path in [
        DATASET_BUNDLE / "human" / "train.jsonl.gz",
        DATASET_BUNDLE / "human" / "dev.jsonl.gz",
        DATASET_BUNDLE / "human" / "test.jsonl.gz",
        DATASET_BUNDLE / "ood_non_cs" / "non_cs_chunks.jsonl.gz",
    ]:
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                bad = set(rec.keys()) & FORBIDDEN_SANITIZED_KEYS
                if bad:
                    raise AssertionError(f"Sanitized schema leak {sorted(bad)} in {gz_path}")
                checked_records += 1

    for cf_path in (DATASET_BUNDLE / "counterfactual").glob("*.jsonl"):
        with cf_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                bad = set(rec.keys()) & FORBIDDEN_SANITIZED_KEYS
                if bad:
                    raise AssertionError(f"Sanitized schema leak {sorted(bad)} in {cf_path}")
                checked_records += 1

    # 3. Validate Kaggle 10/10 metadata limits & Croissant JSON-LD
    for bundle_dir in (DATASET_BUNDLE, CKPT_BUNDLE):
        meta = json.loads((bundle_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
        title = meta.get("title", "")
        subtitle = meta.get("subtitle", "")
        if not (6 <= len(title) <= 50):
            raise AssertionError(f"Kaggle title length {len(title)} out of [6, 50] in {bundle_dir}")
        if not (20 <= len(subtitle) <= 80):
            raise AssertionError(f"Kaggle subtitle length {len(subtitle)} out of [20, 80] in {bundle_dir}")
        if "<kaggle-username>" in meta.get("id", ""):
            raise AssertionError(f"Placeholder username still present in {bundle_dir / 'dataset-metadata.json'}")
        if len(meta.get("description", "")) < 200:
            raise AssertionError(f"Kaggle description too short in {bundle_dir}")
        if len(meta.get("keywords", [])) < 5 or not meta.get("resources"):
            raise AssertionError(f"Kaggle keywords/resources incomplete in {bundle_dir}")

    croissant = json.loads((DATASET_BUNDLE / "croissant.jsonld").read_text(encoding="utf-8"))
    if croissant.get("conformsTo") != "http://mlcommons.org/croissant/1.0":
        raise AssertionError("Invalid Croissant conformsTo version")
    if len(croissant.get("distribution", [])) < 10 or len(croissant.get("recordSet", [])) < 4:
        raise AssertionError("Incomplete Croissant distribution or recordSet")

    for req_file in ("DATASHEET.md", "DATA_CARD.md", "benchmark_overview.csv", "generator_summary.csv"):
        if not (DATASET_BUNDLE / req_file).is_file():
            raise AssertionError(f"Missing required Kaggle release file: {req_file}")

    return {"zero_pii_audit": "PASS", "sanitized_records_checked": checked_records}


def verify_bundles() -> Dict[str, Any]:
    plan = json.loads(SRC_PLAN.read_text(encoding="utf-8"))
    seen = list(plan["seen_models"])
    unseen = list(plan["unseen_models"])

    orig_ex, orig_man = load_split_examples(
        SRC_HUMAN_DIR,
        [SRC_CF_DEDUP],
        hybrid_files=[SRC_HYBRID_V4],
        evaluate_test=True,
        train_generator_models=seen,
        test_generator_models=unseen,
    )
    kag_ex, kag_man = load_split_examples(
        DATASET_BUNDLE / "human",
        [DATASET_BUNDLE / "counterfactual"],
        hybrid_files=[DATASET_BUNDLE / "hybrid"],
        evaluate_test=True,
        train_generator_models=seen,
        test_generator_models=unseen,
    )

    for sp in ("train", "dev", "test"):
        o_list = orig_ex[sp]
        k_list = kag_ex[sp]
        if len(o_list) != len(k_list):
            raise AssertionError(f"Parity mismatch in {sp} example count: {len(o_list)} != {len(k_list)}")
        if sorted(ex.passage_id for ex in o_list) != sorted(ex.passage_id for ex in k_list):
            raise AssertionError(f"Parity mismatch in {sp} passage IDs")
    if orig_man["class_counts"] != kag_man["class_counts"]:
        raise AssertionError(
            f"Parity mismatch in class_counts: {orig_man['class_counts']} != {kag_man['class_counts']}"
        )

    pii_report = _audit_zero_pii_and_metadata()
    ds_hashes = _verify_sha256sums(DATASET_BUNDLE)
    ckpt_hashes = _verify_sha256sums(CKPT_BUNDLE)
    flag_hashes = _verify_sha256sums(FLAGSHIP_BUNDLE)

    manifest = json.loads(CKPT_MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["checkpoints"]:
        p = CKPT_BUNDLE / entry["kaggle_rel_path"]
        if not p.is_file() or p.stat().st_size != entry["size_bytes"]:
            raise AssertionError(f"Checkpoint bundle size/existence mismatch: {p}")

    ds_mb = round(sum(f.stat().st_size for f in DATASET_BUNDLE.rglob("*") if f.is_file()) / (1024 * 1024), 2)
    return {
        "parity": "EXACT_PASS",
        **pii_report,
        "class_counts": kag_man["class_counts"],
        "split_examples": {sp: len(kag_ex[sp]) for sp in ("train", "dev", "test")},
        "dataset_bundle_mb": ds_mb,
        "sha256_verified": {
            "dataset_files": ds_hashes,
            "checkpoint_files": ckpt_hashes,
            "flagship_files": flag_hashes,
        },
        "status": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify Kaggle Usability-10/10 & GitHub-Release bundles.")
    parser.add_argument("--kaggle-user", default="huyzzz2109", help="Kaggle username handle for dataset slugs.")
    parser.add_argument("--github-user", default="XLaiHuy", help="GitHub username handle for repo links and citation.")
    parser.add_argument("--verify", action="store_true", help="Run parity, Zero-PII, schema, Croissant & SHA-256 verification.")
    parser.add_argument("--verify-only", action="store_true", help="Skip building and only verify existing bundles.")
    args = parser.parse_args()

    out: Dict[str, Any] = {}
    if not args.verify_only:
        out["dataset_stats"] = _build_dataset_bundle(args.kaggle_user, args.github_user)
        out["checkpoint_bundles"] = _build_checkpoints_bundles(args.kaggle_user, args.github_user)
    if args.verify or args.verify_only:
        out["verify"] = verify_bundles()
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
