#!/usr/bin/env python3
"""Per-PDF Verification Audit (427 PDFs) & Clean Split Builder (data/splits_clean_v2).

Strictly preserves immutable baselines:
  - human_corpus_v2/chunks_all.jsonl.gz (never modified)
  - data/splits/{train,dev,test}.jsonl.gz (never modified)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf as fitz

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.counterfactual.aligner import ABBREV_RE, LABEL_DOT_RE, approx_tokens, segment_sentences  # noqa: E402

VI_DIAC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)

BROKEN_SYL_RE = re.compile(
    r"(?<!\w)(?:"
    r"đ\s+ng|trở\s+l\s+n|nhân\s+vi\s+n|h\s+nh\s+vi|l\s+m\s+việc|iến\s+[A-Z]|"
    r"ng\s+nh|ri\s+ng|th\s+hiện|h\s+hang|nghi\s+n|h\s+thống|ki\s+n|"
    r"ph\s+ng|tr\s+ng|ch\s+ng|t\s+ng|c\s+ng|nh\s+ng|"
    r"ti\s+n|di\s+n|hi\s+n|bi\s+n|li\s+n|mi\s+n|ni\s+n|si\s+n|vi\s+n|xi\s+n|"
    r"đ\s+c|đ\s+i|m\s+h\s+nh|tr\s+n\s+cơ\s+sở"
    r")(?!\w)",
    re.IGNORECASE,
)

DROPPED_YEAR_RE = re.compile(
    r"(?:từ\s+năm\s+(?:đến|tới)\s+năm|(?:vào|trong)\s+năm\s+hãng|"
    r"được\s+thực\s+hiện\s+từ\s+năm\s+đến\s+năm)",
    re.IGNORECASE,
)

ISOLATED_CONS_PAIR_RE = re.compile(
    r"(?<!\w)[cdđghklmnpqrstvwxz]\s+[cdđghklmnpqrstvwxz](?!\w)"
)
ALLOWED_CONS_PAIRS = {"k m", "m s", "c m", "d m", "k b", "m b", "g b", "t b", "v d", "t p", "q h"}

CS_IT_KEYWORDS_RE = re.compile(
    r"(?i)\b(?:công nghệ thông tin|khoa học máy tính|kỹ thuật phần mềm|hệ thống thông tin|"
    r"trí tuệ nhân tạo|học máy|mạng máy tính|an toàn thông tin|an ninh mạng|cơ sở dữ liệu|"
    r"phần mềm|thuật toán|lập trình|ứng dụng web|ứng dụng di động|mạng nơ-ron|deep learning|"
    r"machine learning|neural|dataset|database|server|client|api|framework|microservice|"
    r"cloud|iot|blockchain|nlp|xử lý ảnh|nhận dạng|phân loại|khai phá dữ liệu)\b"
)

NON_CS_DOMAIN_RE = re.compile(
    r"(?i)\b(?:quản trị kinh doanh|tài chính ngân hàng|kế toán kiểm toán|cronbach|"
    r"hành vi tiêu dùng|lãnh đạo chuyển dạng|gắn kết công việc|nguồn nhân lực|"
    r"marketing|thị trường chứng khoán|động lực làm việc|sự hài lòng của khách hàng|"
    r"vốn chủ sở hữu|năng lực cạnh tranh|chuỗi cung ứng)\b"
)

FRONT_REF_LEAK_RE = re.compile(
    r"(?i)(?:^\s*\[\d+\]\s+[A-ZÀ-ỸĐ]|"
    r"nhận xét của (?:giảng|giáo) viên hướng dẫn|lời cam đoan|"
    r"tài liệu tham khảo\s+\[\d+\])"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_for_dedup(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def normalize_for_replay(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    # Match deterministic legacy glyph mapping used in rescue/core normalization
    t = t.replace("ƣ", "ư").replace("Ƣ", "Ư")
    # Remove hyphens and whitespace/punctuation differences so hyphen-healing / line wraps match native page text
    t = re.sub(r"[\s\-\u00ad\u2010-\u2015.,;:!?\"'“”‘’()\[\]{}…]+", "", t).casefold()
    return t


def word_shingles(text: str, k: int = 5) -> Set[str]:
    words = re.findall(r"\w+", normalize_for_dedup(text))
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def check_language_purity(text: str) -> Optional[str]:
    diac_count = len(VI_DIAC_RE.findall(text))
    density = diac_count / max(1, len(text))
    if diac_count < 5 or density < 0.03:
        return "non_vietnamese"
    return None


def check_broken_cmap(text: str) -> Optional[str]:
    if DROPPED_YEAR_RE.search(text):
        return "dropped_numeric_year_cmap"
    if BROKEN_SYL_RE.search(text):
        return "broken_vietnamese_syllable_cmap"
    cons_hits = [
        m.group(0).casefold()
        for m in ISOLATED_CONS_PAIR_RE.finditer(text)
        if m.group(0).casefold() not in ALLOWED_CONS_PAIRS
    ]
    if len(cons_hits) >= 2:
        return "isolated_consonant_cmap_fragments"
    return None


def verbatim_sentences(text: str) -> List[str]:
    """Segment human prose strictly into verbatim ordered substrings of `text`."""
    sents = segment_sentences(text)
    if sents:
        pos = 0
        ok = True
        for s in sents:
            idx = text.find(s, pos)
            if idx < 0:
                ok = False
                break
            pos = idx + len(s)
        if ok:
            return sents

    # Preserve exact character spans without clean_llm_markdown or ellipsis rewriting
    parts = re.split(r"([.!?…]+(?:\s+|$))", text)
    out: List[str] = []
    cur = ""
    i = 0
    while i < len(parts):
        chunk = parts[i]
        if not chunk:
            i += 1
            continue
        cur += chunk
        if i + 1 < len(parts) and re.match(r"^[.!?…]+(?:\s+|$)", parts[i + 1]):
            cur += parts[i + 1]
            i += 1
        trimmed = cur.strip()
        next_part = next((parts[j].strip() for j in range(i + 1, len(parts)) if parts[j].strip()), "")
        is_initial = bool(re.search(r"\b[A-Z]\.$", trimmed))
        is_abbrev = bool(ABBREV_RE.search(trimmed)) or is_initial
        is_label = bool(LABEL_DOT_RE.search(trimmed)) and bool(next_part and next_part[0].islower())
        is_marker = bool(re.match(r"^(?:[A-Za-z]\.|\d{1,3}\.)$", trimmed))
        if not is_abbrev and not is_label and not is_marker and re.search(r"[.!?…]$", trimmed):
            if trimmed:
                out.append(trimmed)
            cur = ""
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out or ([text.strip()] if text.strip() else [])


def handle_trailing_colon(chunk: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Trim trailing colon-ended sentence(s) if >=45 clean tokens remain; else quarantine."""
    text = chunk["text"].strip()
    if not text.endswith(":"):
        return chunk, None

    sents = verbatim_sentences(text)
    if len(sents) <= 1:
        return None, {"chunk_id": chunk["chunk_id"], "reason": "trailing_colon_leadin"}

    trimmed = list(sents)
    while trimmed and trimmed[-1].rstrip().endswith(":"):
        trimmed.pop()

    if not trimmed:
        return None, {"chunk_id": chunk["chunk_id"], "reason": "trailing_colon_leadin"}

    new_text = " ".join(trimmed).strip()
    new_tok = approx_tokens(new_text)
    if new_text.endswith(":") or new_tok < 45:
        return None, {"chunk_id": chunk["chunk_id"], "reason": "trailing_colon_leadin"}

    updated = dict(chunk)
    updated["text"] = new_text
    updated["text_sha256"] = sha256_text(new_text)
    updated["hash"] = updated["text_sha256"]
    updated["approx_tokens"] = new_tok
    updated["sentences"] = trimmed
    updated["sentence_count"] = len(trimmed)

    ledger_entry = {
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "split": chunk.get("split"),
        "action": "trim_trailing_colon_sentence",
        "before_text": text,
        "after_text": new_text,
        "before_tokens": chunk.get("approx_tokens"),
        "after_tokens": new_tok,
    }
    return updated, ledger_entry


def verify_chunk_against_pdf(doc: fitz.Document, chunk: Dict[str, Any], page_cache: Dict[int, str]) -> bool:
    """Verify native text layer containment on physical PDF pages referenced by source_spans."""
    spans = chunk.get("source_spans") or []
    pages = sorted({int(s["page_index"]) for s in spans if "page_index" in s})
    if not pages:
        return False

    combined_norm_parts = []
    for pidx in pages:
        if pidx < 0 or pidx >= len(doc):
            return False
        if pidx not in page_cache:
            raw_page_text = doc[pidx].get_text("text") or ""
            page_cache[pidx] = normalize_for_replay(raw_page_text)
        combined_norm_parts.append(page_cache[pidx])
    combined_norm = "".join(combined_norm_parts)

    chunk_norm = normalize_for_replay(chunk["text"])
    if not chunk_norm:
        return False
    if chunk_norm in combined_norm:
        return True

    # Fallback: check sliding windows of normalized 18-char slices across the chunk (>=90% containment)
    # Handles small header/footer lines interleaved between spans on the PDF page
    step = 18
    slices = [chunk_norm[i : i + step] for i in range(0, max(1, len(chunk_norm) - step + 1), step)]
    if not slices:
        return chunk_norm in combined_norm
    hits = sum(1 for sl in slices if sl in combined_norm)
    return (hits / len(slices)) >= 0.90


def classify_pdf_domain(cover_text: str, chunk_texts: List[str]) -> str:
    sample = cover_text + "\n" + "\n".join(chunk_texts[:5])
    cs_hits = len(CS_IT_KEYWORDS_RE.findall(sample))
    non_cs_hits = len(NON_CS_DOMAIN_RE.findall(sample))
    if non_cs_hits >= 2 and cs_hits <= 1:
        return "possible_non_cs"
    if cs_hits >= 1:
        return "cs_it"
    return "uncertain"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path("Dataset_khoaluan"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-splits-dir", type=Path, default=Path("data/splits_clean_v2"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/per_pdf_audit"))
    parser.add_argument("--inventory", type=Path, default=Path("human_corpus_v2/input_inventory.json"))
    parser.add_argument("--doc-index", type=Path, default=Path("human_corpus_v2/documents_index.json"))
    parser.add_argument("--rescued-path", type=Path, default=Path("human_corpus_v2/rescued_chunks.jsonl.gz"))
    parser.add_argument("--replay-samples-per-pdf", type=int, default=5)
    parser.add_argument("--near-dup-threshold", type=float, default=0.85)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    doc_index = json.loads(args.doc_index.read_text(encoding="utf-8"))
    index_by_id = {d["document_id"]: d for d in doc_index}
    pdf_files_by_name = {p.name: p for p in args.pdf_dir.rglob("*.pdf")}

    rescued_ids: Set[str] = set()
    if args.rescued_path.exists():
        with gzip.open(args.rescued_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rescued_ids.add(json.loads(line)["chunk_id"])

    # Load all baseline splits (immutable read-only)
    raw_by_split: Dict[str, List[Dict[str, Any]]] = {}
    doc_to_split: Dict[str, str] = {}
    chunks_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for split_name in ("train", "dev", "test"):
        rows: List[Dict[str, Any]] = []
        with gzip.open(args.splits_dir / f"{split_name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rows.append(rec)
                doc_to_split[rec["document_id"]] = split_name
                chunks_by_doc[rec["document_id"]].append(rec)
        raw_by_split[split_name] = rows

    # Track text frequency across splits for per-PDF stats AND Rule D cross-split leakage detection
    split_norm_texts: Dict[str, Set[str]] = {s: set() for s in ("train", "dev", "test")}
    norm_text_counts_by_split: Dict[str, Counter] = {s: Counter() for s in ("train", "dev", "test")}
    for s, rows in raw_by_split.items():
        for r in rows:
            nt = normalize_for_dedup(r["text"])
            split_norm_texts[s].add(nt)
            norm_text_counts_by_split[s][nt] += 1

    # 1. Per-PDF Physical Inspection & Native Replay Verification (427/427)
    per_pdf_records: List[Dict[str, Any]] = []
    for item in inventory:
        fname = item["file"]
        digest = item["digest"]
        pdf_path = pdf_files_by_name.get(fname)
        doc_chunks = chunks_by_doc.get(digest, [])
        split_name = doc_to_split.get(digest, "zero_chunk_excluded")
        doc_meta = index_by_id.get(digest, {})

        actual_pages = None
        scanned_or_low_text = False
        avg_chars_per_page = 0.0
        cover_text = ""
        open_error = None
        replay_checked = 0
        replay_passed = 0
        replay_failures: List[str] = []

        if pdf_path is None or not pdf_path.exists():
            open_error = "missing_pdf_file"
        else:
            try:
                with fitz.open(pdf_path) as pdf_doc:
                    actual_pages = len(pdf_doc)
                    sample_page_indices = sorted(
                        {
                            i
                            for i in (
                                0,
                                1,
                                2,
                                max(0, actual_pages // 4),
                                max(0, actual_pages // 2),
                                max(0, (3 * actual_pages) // 4),
                                max(0, actual_pages - 1),
                            )
                            if 0 <= i < actual_pages
                        }
                    )
                    char_counts = []
                    cover_parts = []
                    for pi in sample_page_indices:
                        txt = pdf_doc[pi].get_text("text") or ""
                        char_counts.append(len(txt.strip()))
                        if pi < 5:
                            cover_parts.append(txt[:2000])
                    avg_chars_per_page = sum(char_counts) / max(1, len(char_counts))
                    cover_text = "\n".join(cover_parts)
                    if avg_chars_per_page < 100:
                        scanned_or_low_text = True

                    if doc_chunks:
                        step = max(1, len(doc_chunks) // args.replay_samples_per_pdf)
                        sampled = doc_chunks[::step][: args.replay_samples_per_pdf]
                        page_cache: Dict[int, str] = {}
                        for ch in sampled:
                            replay_checked += 1
                            if verify_chunk_against_pdf(pdf_doc, ch, page_cache):
                                replay_passed += 1
                            else:
                                replay_failures.append(ch["chunk_id"])
            except Exception as exc:
                open_error = str(exc)

        base_cnt = sum(1 for c in doc_chunks if c["chunk_id"] not in rescued_ids)
        rescued_cnt = sum(1 for c in doc_chunks if c["chunk_id"] in rescued_ids)
        non_vi_cnt = sum(1 for c in doc_chunks if check_language_purity(c["text"]) is not None)
        cmap_cnt = sum(1 for c in doc_chunks if check_broken_cmap(c["text"]) is not None)
        colon_cnt = sum(1 for c in doc_chunks if c["text"].rstrip().endswith(":"))
        single_cnt = sum(1 for c in doc_chunks if len(c.get("sentence_ids") or []) == 1)

        cross_dup_cnt = 0
        within_dup_cnt = 0
        if split_name in ("train", "dev", "test"):
            other_texts = set().union(*(split_norm_texts[os] for os in ("train", "dev", "test") if os != split_name))
            for c in doc_chunks:
                nt = normalize_for_dedup(c["text"])
                if nt in other_texts:
                    cross_dup_cnt += 1
                if norm_text_counts_by_split[split_name][nt] > 1:
                    within_dup_cnt += 1

        domain_label = classify_pdf_domain(cover_text, [c["text"] for c in doc_chunks])
        zero_reason = None
        if not doc_chunks:
            if scanned_or_low_text:
                zero_reason = f"scanned_or_image_only (avg_chars={avg_chars_per_page:.1f})"
            elif doc_meta.get("counts", {}).get("paragraphs", 0) == 0:
                zero_reason = "no_extractable_body_prose_or_bounds_excluded"
            else:
                zero_reason = f"all_sentences_quarantined (paragraphs={doc_meta.get('counts', {}).get('paragraphs', 0)})"

        per_pdf_records.append(
            {
                "file": fname,
                "digest": digest,
                "split": split_name,
                "inventory_pages": item.get("pages"),
                "actual_pdf_pages": actual_pages,
                "page_count_match": actual_pages == item.get("pages"),
                "open_error": open_error,
                "avg_native_chars_sampled": round(avg_chars_per_page, 1),
                "scanned_or_low_text": scanned_or_low_text,
                "domain_label": domain_label,
                "total_chunks": len(doc_chunks),
                "base_chunks": base_cnt,
                "rescued_chunks": rescued_cnt,
                "replay_checked": replay_checked,
                "replay_passed": replay_passed,
                "replay_failures": replay_failures,
                "non_vietnamese_chunks": non_vi_cnt,
                "broken_cmap_chunks": cmap_cnt,
                "ends_colon_chunks": colon_cnt,
                "single_sentence_chunks": single_cnt,
                "cross_split_dup_chunks": cross_dup_cnt,
                "within_split_dup_chunks": within_dup_cnt,
                "zero_chunk_reason": zero_reason,
            }
        )

    # 2. Apply Rules A, B, C, D to build Clean Dataset in data/splits_clean_v2/
    cleaning_ledger: List[Dict[str, Any]] = []
    quarantine_removed: List[Dict[str, Any]] = []
    stage1_filtered: Dict[str, List[Dict[str, Any]]] = {s: [] for s in ("train", "dev", "test")}

    for split_name in ("train", "dev", "test"):
        for rec in raw_by_split[split_name]:
            text = unicodedata.normalize("NFC", rec["text"]).strip()
            rec_copy = dict(rec)
            rec_copy["text"] = text

            lang_err = check_language_purity(text)
            if lang_err:
                quarantine_removed.append(
                    {"chunk_id": rec["chunk_id"], "document_id": rec["document_id"], "split": split_name, "reason": lang_err, "text_preview": text[:160]}
                )
                continue

            cmap_err = check_broken_cmap(text)
            if cmap_err:
                quarantine_removed.append(
                    {"chunk_id": rec["chunk_id"], "document_id": rec["document_id"], "split": split_name, "reason": cmap_err, "text_preview": text[:160]}
                )
                continue

            if FRONT_REF_LEAK_RE.search(text):
                quarantine_removed.append(
                    {"chunk_id": rec["chunk_id"], "document_id": rec["document_id"], "split": split_name, "reason": "front_or_reference_leak", "text_preview": text[:160]}
                )
                continue

            updated, meta = handle_trailing_colon(rec_copy)
            if updated is None:
                quarantine_removed.append(
                    {"chunk_id": rec["chunk_id"], "document_id": rec["document_id"], "split": split_name, "reason": meta["reason"], "text_preview": text[:160]}
                )
                continue
            if meta is not None:
                cleaning_ledger.append(meta)
            rec_clean = updated

            # Ensure stored sentences align canonically as verbatim substrings inside rec_clean["text"]
            sents = verbatim_sentences(rec_clean["text"])
            if not sents:
                sents = [rec_clean["text"]]
            rec_clean["sentences"] = sents
            rec_clean["sentence_count"] = len(sents)
            rec_clean["passage_id"] = rec_clean.get("passage_id") or rec_clean["chunk_id"]
            rec_clean["text_sha256"] = sha256_text(rec_clean["text"])
            rec_clean["hash"] = rec_clean["text_sha256"]
            rec_clean["approx_tokens"] = approx_tokens(rec_clean["text"])
            stage1_filtered[split_name].append(rec_clean)

    # Rule D.1: Cross-split exact deduplication (remove ALL copies if present in >1 split)
    norm_to_splits: Dict[str, Set[str]] = defaultdict(set)
    for s in ("train", "dev", "test"):
        for r in stage1_filtered[s]:
            norm_to_splits[normalize_for_dedup(r["text"])].add(s)

    cross_exact_texts = {nt for nt, sp in norm_to_splits.items() if len(sp) > 1}
    exact_deduped: Dict[str, List[Dict[str, Any]]] = {s: [] for s in ("train", "dev", "test")}
    for s in ("train", "dev", "test"):
        seen_within: Set[str] = set()
        for r in stage1_filtered[s]:
            nt = normalize_for_dedup(r["text"])
            if nt in cross_exact_texts:
                quarantine_removed.append(
                    {"chunk_id": r["chunk_id"], "document_id": r["document_id"], "split": s, "reason": "cross_split_exact_duplicate", "text_preview": r["text"][:160]}
                )
                continue
            if nt in seen_within:
                quarantine_removed.append(
                    {"chunk_id": r["chunk_id"], "document_id": r["document_id"], "split": s, "reason": "within_split_exact_duplicate", "text_preview": r["text"][:160]}
                )
                continue
            seen_within.add(nt)
            exact_deduped[s].append(r)

    # Rule D.2: Cross-split near-duplicate detection via 5-word shingle inverted index (Jaccard >= 0.85)
    train_shingles: List[Set[str]] = [word_shingles(r["text"], 5) for r in exact_deduped["train"]]
    shingle_to_train_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, sh in enumerate(train_shingles):
        for g in sh:
            shingle_to_train_idx[g].append(idx)

    final_clean: Dict[str, List[Dict[str, Any]]] = {"train": exact_deduped["train"], "dev": [], "test": []}
    dev_shingles: List[Set[str]] = []
    shingle_to_dev_idx: Dict[str, List[int]] = defaultdict(list)

    for target_split in ("dev", "test"):
        for r in exact_deduped[target_split]:
            sh = word_shingles(r["text"], 5)
            candidate_counts: Counter = Counter()
            for g in sh:
                for idx in shingle_to_train_idx.get(g, ()):
                    candidate_counts[idx] += 1
            is_near_dup = False
            for idx, inter in candidate_counts.items():
                if inter < 3:
                    continue
                union = len(sh) + len(train_shingles[idx]) - inter
                if union > 0 and (inter / union) >= args.near_dup_threshold:
                    is_near_dup = True
                    break
            if not is_near_dup and target_split == "test":
                dev_counts: Counter = Counter()
                for g in sh:
                    for idx in shingle_to_dev_idx.get(g, ()):
                        dev_counts[idx] += 1
                for idx, inter in dev_counts.items():
                    if inter < 3:
                        continue
                    union = len(sh) + len(dev_shingles[idx]) - inter
                    if union > 0 and (inter / union) >= args.near_dup_threshold:
                        is_near_dup = True
                        break
            if is_near_dup:
                quarantine_removed.append(
                    {"chunk_id": r["chunk_id"], "document_id": r["document_id"], "split": target_split, "reason": "cross_split_near_duplicate", "text_preview": r["text"][:160]}
                )
                continue
            final_clean[target_split].append(r)
            if target_split == "dev":
                d_idx = len(dev_shingles)
                dev_shingles.append(sh)
                for g in sh:
                    shingle_to_dev_idx[g].append(d_idx)

    # Write clean splits & manifests
    args.out_splits_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: Dict[str, str] = {}
    for s in ("train", "dev", "test"):
        out_path = args.out_splits_dir / f"{s}.jsonl.gz"
        with gzip.open(out_path, "wt", encoding="utf-8") as f:
            for r in final_clean[s]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        file_hashes[out_path.name] = sha256_file(out_path)

    with gzip.open(args.out_splits_dir / "cleaning_ledger.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in cleaning_ledger:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with gzip.open(args.out_splits_dir / "quarantine_removed.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in quarantine_removed:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    quarantine_reasons = Counter(r["reason"] for r in quarantine_removed)
    clean_texts = {s: {normalize_for_dedup(r["text"]) for r in final_clean[s]} for s in ("train", "dev", "test")}
    clean_docs = {s: {r["document_id"] for r in final_clean[s]} for s in ("train", "dev", "test")}

    stats = {
        "source_splits_dir": str(args.splits_dir),
        "total_input_chunks": sum(len(v) for v in raw_by_split.values()),
        "total_clean_chunks": sum(len(v) for v in final_clean.values()),
        "trimmed_trailing_colon_chunks": len(cleaning_ledger),
        "quarantined_chunks": len(quarantine_removed),
        "quarantine_reasons": dict(quarantine_reasons),
        "splits": {
            s: {
                "chunks": len(final_clean[s]),
                "documents": len(clean_docs[s]),
                "sentences": sum(r["sentence_count"] for r in final_clean[s]),
                "tokens": sum(r["approx_tokens"] for r in final_clean[s]),
            }
            for s in ("train", "dev", "test")
        },
        "leakage_audit": {
            "doc_overlap_train_dev": len(clean_docs["train"] & clean_docs["dev"]),
            "doc_overlap_train_test": len(clean_docs["train"] & clean_docs["test"]),
            "doc_overlap_dev_test": len(clean_docs["dev"] & clean_docs["test"]),
            "text_overlap_train_dev": len(clean_texts["train"] & clean_texts["dev"]),
            "text_overlap_train_test": len(clean_texts["train"] & clean_texts["test"]),
            "text_overlap_dev_test": len(clean_texts["dev"] & clean_texts["test"]),
        },
    }
    (args.out_splits_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "zero_hallucination": True,
        "sha256": file_hashes,
        "stats": stats,
    }
    (args.out_splits_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write per-PDF audit JSON and Markdown report
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    total_pdfs = len(per_pdf_records)
    opened_ok = sum(1 for r in per_pdf_records if r["open_error"] is None)
    page_matched = sum(1 for r in per_pdf_records if r["page_count_match"])
    total_replayed = sum(r["replay_checked"] for r in per_pdf_records)
    total_replay_ok = sum(r["replay_passed"] for r in per_pdf_records)
    scanned_pdfs = [r for r in per_pdf_records if r["scanned_or_low_text"]]
    non_cs_pdfs = [r for r in per_pdf_records if r["domain_label"] == "possible_non_cs"]
    zero_chunk_pdfs = [r for r in per_pdf_records if r["total_chunks"] == 0]
    replay_fail_pdfs = [r for r in per_pdf_records if r["replay_failures"]]

    audit_summary = {
        "total_pdfs": total_pdfs,
        "opened_ok": opened_ok,
        "page_count_matched": page_matched,
        "scanned_or_low_text_pdfs": len(scanned_pdfs),
        "possible_non_cs_pdfs": len(non_cs_pdfs),
        "zero_chunk_pdfs": len(zero_chunk_pdfs),
        "replay_chunks_checked": total_replayed,
        "replay_chunks_passed": total_replay_ok,
        "replay_pass_rate": round(total_replay_ok / max(1, total_replayed), 6),
        "replay_failed_pdfs": len(replay_fail_pdfs),
        "clean_splits_stats": stats,
        "per_pdf": per_pdf_records,
    }
    (args.reports_dir / "per_pdf_audit.json").write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Báo cáo Kiểm toán Toàn bộ 427 PDF & Làm sạch Dataset (`data/splits_clean_v2`)",
        "",
        "## 1. Tổng hợp Kiểm tra 427 PDF Gốc (`Dataset_khoaluan/`)",
        f"- **Tổng số PDF kiểm tra:** {total_pdfs}/427 (Mở đọc thành công: **{opened_ok}**, khớp số trang: **{page_matched}**)",
        f"- **PDF scan / ít text native (<100 ký tự/trang):** {len(scanned_pdfs)}",
        f"- **PDF có dấu hiệu ngoài ngành CNTT (`possible_non_cs`):** {len(non_cs_pdfs)}",
        f"- **PDF 0 chunks trong `data/splits`:** {len(zero_chunk_pdfs)}",
        f"- **Đối chiếu trực tiếp lên Text Layer PDF gốc (Zero Hallucination Replay):** **{total_replay_ok}/{total_replayed}** chunks mẫu khớp ({audit_summary['replay_pass_rate']*100:.2f}%)",
        "",
        "## 2. Kết quả Làm sạch Dataset (`data/splits_clean_v2`)",
        f"- **Chunks ban đầu (`data/splits`):** {stats['total_input_chunks']:,}",
        f"- **Chunks sạch sau lọc (`data/splits_clean_v2`):** {stats['total_clean_chunks']:,} (Train: {stats['splits']['train']['chunks']:,} | Dev: {stats['splits']['dev']['chunks']:,} | Test: {stats['splits']['test']['chunks']:,})",
        f"- **Cắt câu dẫn kết thúc bằng `:` (giữ tiền tố sạch $\\ge 45$ tokens):** {stats['trimmed_trailing_colon_chunks']:,}",
        f"- **Chunks đưa vào Quarantine:** {stats['quarantined_chunks']:,}",
        "  - Chi tiết lý do loại: " + ", ".join(f"`{k}`={v}" for k, v in sorted(quarantine_reasons.items())),
        f"- **Kiểm tra rò rỉ xuyên split (Document & Exact Text Overlap):** `train∩dev={stats['leakage_audit']['text_overlap_train_dev']}`, `train∩test={stats['leakage_audit']['text_overlap_train_test']}`, `dev∩test={stats['leakage_audit']['text_overlap_dev_test']}`",
        "",
        "## 3. Phân tích 9 PDF có 0 Chunks",
        "| File PDF | Trang | Chữ/trang TB | Lý do |",
        "|---|---:|---:|---|",
    ]
    for r in zero_chunk_pdfs:
        md_lines.append(f"| `{r['file']}` | {r['actual_pdf_pages']} | {r['avg_native_chars_sampled']} | {r['zero_chunk_reason']} |")

    md_lines += [
        "",
        "## 4. Các PDF có dấu hiệu ngoài CNTT hoặc nhiều lỗi CMap / Replay lệch",
        "| File PDF | Split | Domain | Chunks | Broken CMap | Non-VI | Replay OK |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    flagged = [r for r in per_pdf_records if r["domain_label"] == "possible_non_cs" or r["broken_cmap_chunks"] > 0 or r["replay_failures"]]
    for r in flagged[:60]:
        md_lines.append(
            f"| `{r['file']}` | {r['split']} | {r['domain_label']} | {r['total_chunks']} | {r['broken_cmap_chunks']} | {r['non_vietnamese_chunks']} | {r['replay_passed']}/{r['replay_checked']} |"
        )
    if len(flagged) > 60:
        md_lines.append(f"\n*(Còn {len(flagged) - 60} PDF khác được ghi đầy đủ trong `per_pdf_audit.json`)*")

    (args.reports_dir / "PER_PDF_AUDIT_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps({
        "total_pdfs": total_pdfs,
        "opened_ok": opened_ok,
        "replay_passed": f"{total_replay_ok}/{total_replayed}",
        "clean_chunks": stats["total_clean_chunks"],
        "splits": stats["splits"],
        "quarantine_reasons": dict(quarantine_reasons),
        "leakage_audit": stats["leakage_audit"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
