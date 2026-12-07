"""Stage 3 Hybrid Sequence Synthesizer for Mixed-Authorship (H / P / G) CRF Training."""

from __future__ import annotations

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .aligner import approx_tokens, segment_sentences
from .text_sanitize import canonical_compare_key, normalize_surface_typography

LABEL_IDS = {"H": 0, "P": 1, "G": 2}
LABEL_NAMES = {0: "H", 1: "P", 2: "G"}
_DANGLING_START_RE = re.compile(
    r"^(và|nhưng|tuy nhiên|do đó|vì vậy|vì thế|bên cạnh đó|ngoài ra|hơn nữa|từ đó|như vậy)\b",
    re.IGNORECASE,
)


def _select_non_dangling_slice(
    pool: Sequence[str],
    length: int,
    *,
    from_tail: bool = True,
    fallback_pool: Sequence[str] = (),
) -> List[str]:
    """Select an ordered slice of sentences while avoiding a dangling conjunction opener."""
    if not pool or length <= 0:
        return []
    n = len(pool)
    k = min(length, n)
    if from_tail:
        candidate = list(pool[-k:])
        if not _DANGLING_START_RE.match(candidate[0].strip()):
            return candidate
        # Try expanding slightly earlier or sliding backwards inside the same pool
        for start in range(n - k - 1, -1, -1):
            if not _DANGLING_START_RE.match(pool[start].strip()):
                return list(pool[start:start + k])
    else:
        candidate = list(pool[:k])
        if not _DANGLING_START_RE.match(candidate[0].strip()):
            return candidate
        for start in range(1, n - k + 1):
            if not _DANGLING_START_RE.match(pool[start].strip()):
                return list(pool[start:start + k])
    if fallback_pool:
        for start in range(len(fallback_pool) - min(k, len(fallback_pool)) + 1):
            if not _DANGLING_START_RE.match(fallback_pool[start].strip()):
                return list(fallback_pool[start:start + min(k, len(fallback_pool))])
    return list(pool[-k:] if from_tail else pool[:k])


def _choose_start_index(sents: Sequence[str], span_len: int, rng: random.Random) -> int:
    """Pick a slice start index avoiding dangling conjunction openers when possible."""
    max_start = max(0, len(sents) - span_len)
    if max_start > 0:
        clean_starts = [i for i in range(max_start + 1) if not _DANGLING_START_RE.match(sents[i].strip())]
        if 0 < len(clean_starts) <= max_start:
            return rng.choice(clean_starts)
    return rng.randint(0, max_start)


def _drop_dangling_lead(items: Sequence[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """Trim leading dangling-conjunction sentences when same-label successor or >=2 classes remain."""
    out = list(items)
    while len(out) > 2 and _DANGLING_START_RE.match(out[0][0].strip()):
        same_opening_segment = out[0][1] == out[1][1]
        if same_opening_segment and len({lbl for _, lbl in out[1:]}) >= 2:
            out.pop(0)
        else:
            break
    return out


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _human_sentences(record: Dict[str, Any]) -> List[str]:
    text = normalize_surface_typography(str(record.get("text", "")))
    raw = record.get("sentences")
    if isinstance(raw, list):
        strs = [normalize_surface_typography(s) for s in raw if isinstance(s, str) and s.strip()]
        strs = [s for s in strs if s]
        if strs:
            pos = 0
            ok = True
            for s in strs:
                idx = text.find(s, pos)
                if idx < 0:
                    ok = False
                    break
                pos = idx + len(s)
            if ok:
                return strs
    return segment_sentences(text) or ([text] if text else [])


def _cf_sentences(record: Dict[str, Any]) -> List[str]:
    text = normalize_surface_typography(str(record.get("text", "")))
    raw = record.get("sentences")
    if isinstance(raw, list):
        strs = []
        for item in raw:
            if isinstance(item, dict):
                v = normalize_surface_typography(str(item.get("text") or item.get("sentence_text") or ""))
            elif isinstance(item, str):
                v = normalize_surface_typography(item)
            else:
                v = ""
            if v:
                strs.append(v)
        if strs:
            pos = 0
            ok = True
            for s in strs:
                idx = text.find(s, pos)
                if idx < 0:
                    ok = False
                    break
                pos = idx + len(s)
            if ok:
                return strs
    return segment_sentences(text) or ([text] if text else [])


def _terminal_punctuation_ok(sentences: Sequence[str]) -> bool:
    for s in sentences:
        t = s.strip()
        if not t or t[-1] not in ".!?…\"'”’)]":
            return False
    return True


def _boundary_indices(labels: Sequence[int]) -> List[int]:
    return [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]


def _chunk_sort_key(rec: Dict[str, Any]) -> Tuple[str, int, int, str]:
    spans = rec.get("source_spans")
    first_page = 0
    if isinstance(spans, list) and spans and isinstance(spans[0], dict):
        first_page = int(spans[0].get("page_index", 0) or 0)
    section_id = str(rec.get("section_id") or "")
    source_start = int(rec.get("source_start", 0) or 0)
    pid = str(rec.get("chunk_id") or rec.get("passage_id") or "")
    return (section_id, first_page, source_start, pid)


def _trim_to_token_budget(
    items: Sequence[Tuple[str, int]],
    *,
    max_tokens: int = 360,
) -> List[Tuple[str, int]]:
    """Trim outer context sentences when needed while preserving at least two label classes."""
    trimmed = list(items)
    if len(trimmed) <= 2:
        return trimmed
    while len(trimmed) > 2 and approx_tokens(" ".join(s for s, _ in trimmed)) > max_tokens:
        # Prefer trimming outer H sentences, alternating right and left ends.
        can_trim_right = len({lbl for _, lbl in trimmed[:-1]}) >= 2 and trimmed[-1][1] == LABEL_IDS["H"]
        can_trim_left = len({lbl for _, lbl in trimmed[1:]}) >= 2 and trimmed[0][1] == LABEL_IDS["H"]
        if can_trim_right:
            trimmed.pop()
        elif can_trim_left:
            trimmed.pop(0)
        elif len({lbl for _, lbl in trimmed[:-1]}) >= 2:
            trimmed.pop()
        elif len({lbl for _, lbl in trimmed[1:]}) >= 2:
            trimmed.pop(0)
        else:
            break
    return trimmed


def _make_hybrid_record(
    *,
    prefix: str,
    split: str,
    source_passage_id: str,
    source_document_id: str,
    model_name: str,
    generator_family: str,
    pattern: str,
    sentences_with_labels: Sequence[Tuple[str, int]],
    aligned_ordinals: bool = True,
    extra_quality: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if len(sentences_with_labels) < 2:
        return None
    sent_texts = [normalize_surface_typography(s) for s, _ in sentences_with_labels if s and s.strip()]
    sent_labels = [int(lbl) for s, lbl in sentences_with_labels if s and s.strip()]
    if len(sent_texts) != len(sentences_with_labels) or len(set(sent_labels)) < 2:
        return None
    # Reject internal duplicate sentences (NFC + typography + casefolded) inside a single Hybrid sequence
    canon_sents = [canonical_compare_key(s) for s in sent_texts]
    if len(set(canon_sents)) < len(canon_sents):
        return None
    if not _terminal_punctuation_ok(sent_texts):
        return None

    boundaries = _boundary_indices(sent_labels)
    actual_pattern = "-".join(LABEL_NAMES[sent_labels[i]] for i in [0, *boundaries])
    full_text = " ".join(sent_texts)
    key = f"{prefix}|{split}|{source_passage_id}|{model_name}|{actual_pattern}|{full_text}"
    seq_id = "hyb_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]

    quality: Dict[str, Any] = {
        "aligned_sentence_ordinals": bool(aligned_ordinals),
        "terminal_punctuation_at_transitions": True,
        "coherence_mode": "same_passage_or_adjacent_section",
    }
    if extra_quality:
        quality.update(extra_quality)

    return {
        "sequence_id": seq_id,
        "split": split,
        "source_passage_id": source_passage_id,
        "source_document_id": source_document_id,
        "model_name": model_name,
        "generator_family": generator_family,
        "pattern": actual_pattern,
        "text": full_text,
        "sentences": [
            {
                "ordinal": idx,
                "text": stext,
                "label_id": slabel,
                "label": LABEL_NAMES[slabel],
                "approx_tokens": approx_tokens(stext),
            }
            for idx, (stext, slabel) in enumerate(zip(sent_texts, sent_labels))
        ],
        "sentence_labels": sent_labels,
        "boundary_indices": boundaries,
        "approx_tokens": approx_tokens(full_text),
        "hybrid_quality": quality,
    }


class HybridSequenceSynthesizer:
    """Builds realistic sentence-level H/P/G mixed sequences for CRF transition training."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def synthesize(
        self,
        *,
        human_splits_dir: Path,
        counterfactual_files: Sequence[Path],
        max_per_split: Optional[int] = None,
        include_multi_boundary: bool = False,
        include_hp_single_boundary: bool = False,
    ) -> List[Dict[str, Any]]:
        human_by_split: Dict[str, Dict[str, Dict[str, Any]]] = {"train": {}, "dev": {}, "test": {}}
        human_by_doc: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

        for split in ("train", "dev", "test"):
            gz = human_splits_dir / f"{split}.jsonl.gz"
            plain = human_splits_dir / f"{split}.jsonl"
            path = gz if gz.exists() else plain
            if not path.exists():
                continue
            for rec in _iter_jsonl(path):
                pid = str(rec.get("chunk_id") or rec.get("passage_id") or "")
                did = str(rec.get("document_id") or rec.get("source_document_id") or rec.get("doc_id") or "")
                if not pid or not did:
                    continue
                human_by_split[split][pid] = rec
                human_by_doc[(split, did)].append(rec)

        cf_by_key: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for cf_path in counterfactual_files:
            if not cf_path.exists():
                continue
            for rec in _iter_jsonl(cf_path):
                if rec.get("completion_status") not in (None, "complete"):
                    continue
                if "mock" in str(rec.get("generator_family", "")).lower():
                    continue
                split = str(rec.get("split", ""))
                source_id = str(rec.get("source_passage_id") or "")
                model = str(rec.get("model_name") or rec.get("generator_model") or "")
                inv = str(rec.get("intervention_type") or "").lower()
                if inv in ("light", "medium", "heavy"):
                    inv = f"p_{inv}"
                elif inv == "g":
                    inv = "g_independent"
                if split in human_by_split and source_id in human_by_split[split] and model and inv:
                    cf_by_key[(split, source_id, model)][inv] = rec

        emitted: List[Dict[str, Any]] = []
        split_counts: Dict[str, int] = defaultdict(int)
        doc_chunk_pos: Dict[Tuple[str, str, str], int] = {}
        for (split, did), doc_chunks in human_by_doc.items():
            doc_chunks.sort(key=_chunk_sort_key)
            for idx, rec in enumerate(doc_chunks):
                pid = str(rec.get("chunk_id") or rec.get("passage_id") or "")
                doc_chunk_pos[(split, did, pid)] = idx

        cf_by_doc_model: Dict[Tuple[str, str, str], List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (split, source_id, model), inv_map in sorted(cf_by_key.items()):
            doc_id = str(
                human_by_split[split][source_id].get("document_id")
                or human_by_split[split][source_id].get("source_document_id")
            )
            cf_by_doc_model[(split, doc_id, model)].append((source_id, inv_map))

        def _neighbor_human_sents(
            split_name: str,
            doc_id_str: str,
            source_id_str: str,
            h_sents_fallback: List[str],
        ) -> Tuple[List[str], List[str]]:
            doc_chunks = human_by_doc.get((split_name, doc_id_str), [])
            pos = doc_chunk_pos.get((split_name, doc_id_str, source_id_str))
            if pos is None or len(doc_chunks) <= 1:
                return list(h_sents_fallback), list(h_sents_fallback)
            cur_sec = str(doc_chunks[pos].get("section_id") or "")
            prev_rec = doc_chunks[pos - 1] if pos > 0 else None
            next_rec = doc_chunks[pos + 1] if pos + 1 < len(doc_chunks) else None

            def _same_sec_dir(cand: Optional[Dict[str, Any]], fallback_slice: List[str]) -> List[str]:
                if cand is not None:
                    cand_sec = str(cand.get("section_id") or "")
                    if not cur_sec or not cand_sec or cand_sec == cur_sec:
                        sents = _human_sentences(cand)
                        if sents:
                            return sents
                return fallback_slice

            mid = max(1, len(h_sents_fallback) // 2) if len(h_sents_fallback) >= 2 else len(h_sents_fallback)
            left_fb = list(h_sents_fallback[:mid])
            right_fb = list(h_sents_fallback[mid:]) if len(h_sents_fallback) >= 2 else list(h_sents_fallback)
            return _same_sec_dir(prev_rec, left_fb), _same_sec_dir(next_rec, right_fb)

        for (split, source_id, model), inv_map in sorted(cf_by_key.items()):
            if max_per_split is not None and split_counts[split] >= max_per_split:
                continue
            h_rec = human_by_split[split][source_id]
            doc_id = str(h_rec.get("document_id") or h_rec.get("source_document_id"))
            h_sents = _human_sentences(h_rec)
            prev_h_sents, next_h_sents = _neighbor_human_sents(split, doc_id, source_id, h_sents)

            # 1. H-P-H splice across ALL paraphrase tiers (p_light, p_medium, p_heavy), up to 2 tiers per source
            present_p_tiers = [t for t in ("p_light", "p_medium", "p_heavy") if t in inv_map]
            selected_p_tiers: List[str] = []
            if "p_light" in present_p_tiers:
                selected_p_tiers.append("p_light")
                heavier = [t for t in ("p_medium", "p_heavy") if t in present_p_tiers]
                if heavier:
                    selected_p_tiers.append(self.rng.choice(heavier))
            else:
                selected_p_tiers = present_p_tiers[:2]

            for tier_name in selected_p_tiers:
                if max_per_split is not None and split_counts[split] >= max_per_split:
                    break
                p_rec = inv_map[tier_name]
                p_sents = _cf_sentences(p_rec)
                if not p_sents:
                    continue
                if len(h_sents) >= 3 and len(p_sents) == len(h_sents):
                    max_span = min(2, len(h_sents) - 2)
                    span_len = self.rng.randint(1, max_span)
                    start_idx = self.rng.randint(1, len(h_sents) - span_len - 1)
                    mixed: List[Tuple[str, int]] = []
                    for i in range(len(h_sents)):
                        if start_idx <= i < start_idx + span_len:
                            mixed.append((p_sents[i], LABEL_IDS["P"]))
                        else:
                            mixed.append((h_sents[i], LABEL_IDS["H"]))
                else:
                    lead_pool = prev_h_sents if prev_h_sents else h_sents
                    tail_pool = next_h_sents if next_h_sents else h_sents
                    lead_len = self.rng.randint(1, min(2, len(lead_pool)))
                    tail_len = self.rng.randint(1, min(2, len(tail_pool)))
                    p_len = self.rng.randint(1, min(3, len(p_sents)))
                    p_start = self.rng.randint(0, len(p_sents) - p_len)
                    lead_slice = _select_non_dangling_slice(
                        lead_pool, lead_len, from_tail=True, fallback_pool=h_sents
                    )
                    mixed = (
                        [(s, LABEL_IDS["H"]) for s in lead_slice]
                        + [(s, LABEL_IDS["P"]) for s in p_sents[p_start:p_start + p_len]]
                        + [(s, LABEL_IDS["H"]) for s in tail_pool[:tail_len]]
                    )
                mixed = _drop_dangling_lead(_trim_to_token_budget(mixed))
                hyb = _make_hybrid_record(
                    prefix=f"hph_{tier_name}",
                    split=split,
                    source_passage_id=source_id,
                    source_document_id=doc_id,
                    model_name=model,
                    generator_family=str(p_rec.get("generator_family", model)),
                    pattern="H-P-H",
                    sentences_with_labels=mixed,
                    aligned_ordinals=True,
                    extra_quality={"p_tier": tier_name},
                )
                if hyb is not None:
                    emitted.append(hyb)
                    split_counts[split] += 1

            # 1b. Symmetric single-boundary H-P / P-H splices using adjacent H context
            if include_hp_single_boundary and present_p_tiers and (max_per_split is None or split_counts[split] < max_per_split):
                tier_sb = self.rng.choice(present_p_tiers)
                p_sents_sb = _cf_sentences(inv_map[tier_sb])
                if p_sents_sb:
                    lead_pool = prev_h_sents if prev_h_sents else h_sents
                    tail_pool = next_h_sents if next_h_sents else h_sents
                    lead_len = self.rng.randint(1, min(2, len(lead_pool)))
                    tail_len = self.rng.randint(1, min(2, len(tail_pool)))
                    p_len_sb = self.rng.randint(1, min(3, len(p_sents_sb)))
                    p_start_sb = _choose_start_index(p_sents_sb, p_len_sb, self.rng)
                    p_block_sb = [(s, LABEL_IDS["P"]) for s in p_sents_sb[p_start_sb:p_start_sb + p_len_sb]]
                    lead_h_sb = [
                        (s, LABEL_IDS["H"])
                        for s in _select_non_dangling_slice(lead_pool, lead_len, from_tail=True, fallback_pool=h_sents)
                    ]
                    tail_h_sb = [(s, LABEL_IDS["H"]) for s in tail_pool[:tail_len]]
                    use_ph = self.rng.random() < 0.5
                    if use_ph and tail_h_sb:
                        sb_p_items = _drop_dangling_lead(_trim_to_token_budget(p_block_sb + tail_h_sb))
                        sb_p_pattern = "P-H"
                        sb_p_prefix = f"ph_{tier_sb}"
                    else:
                        sb_p_items = _drop_dangling_lead(_trim_to_token_budget(lead_h_sb + p_block_sb))
                        sb_p_pattern = "H-P"
                        sb_p_prefix = f"hp_{tier_sb}"
                    sb_p_hyb = _make_hybrid_record(
                        prefix=sb_p_prefix,
                        split=split,
                        source_passage_id=source_id,
                        source_document_id=doc_id,
                        model_name=model,
                        generator_family=str(inv_map[tier_sb].get("generator_family", model)),
                        pattern=sb_p_pattern,
                        sentences_with_labels=sb_p_items,
                        aligned_ordinals=True,
                        extra_quality={"p_tier": tier_sb},
                    )
                    if sb_p_hyb is not None:
                        emitted.append(sb_p_hyb)
                        split_counts[split] += 1

            # 2. H-G-H and symmetric single-boundary (H-G / G-H) using adjacent H context & randomized lengths
            g_rec = inv_map.get("g_independent")
            if g_rec is not None and (max_per_split is None or split_counts[split] < max_per_split):
                g_all = _cf_sentences(g_rec)
                if g_all:
                    g_len = self.rng.randint(1, min(3, len(g_all)))
                    g_start = _choose_start_index(g_all, g_len, self.rng)
                    g_block = [(s, LABEL_IDS["G"]) for s in g_all[g_start:g_start + g_len]]

                    lead_pool = prev_h_sents if prev_h_sents else h_sents
                    tail_pool = next_h_sents if next_h_sents else h_sents
                    lead_len = self.rng.randint(1, min(3, len(lead_pool)))
                    tail_len = self.rng.randint(1, min(3, len(tail_pool)))
                    lead_h = [
                        (s, LABEL_IDS["H"])
                        for s in _select_non_dangling_slice(lead_pool, lead_len, from_tail=True, fallback_pool=h_sents)
                    ]
                    tail_h = [(s, LABEL_IDS["H"]) for s in tail_pool[:tail_len]]

                    seq_items = _drop_dangling_lead(_trim_to_token_budget(lead_h + g_block + tail_h))
                    hgh = _make_hybrid_record(
                        prefix="hgh",
                        split=split,
                        source_passage_id=source_id,
                        source_document_id=doc_id,
                        model_name=model,
                        generator_family=str(g_rec.get("generator_family", model)),
                        pattern="H-G-H",
                        sentences_with_labels=seq_items,
                        aligned_ordinals=True,
                    )
                    if hgh is not None:
                        emitted.append(hgh)
                        split_counts[split] += 1

                    if include_multi_boundary and (max_per_split is None or split_counts[split] < max_per_split):
                        use_gh = self.rng.random() < 0.5
                        if use_gh and tail_h:
                            sb_items = _drop_dangling_lead(_trim_to_token_budget(g_block + tail_h))
                            sb_pattern = "G-H"
                            sb_prefix = "gh"
                        else:
                            sb_items = _drop_dangling_lead(_trim_to_token_budget(lead_h + g_block))
                            sb_pattern = "H-G"
                            sb_prefix = "hg"
                        sb_hyb = _make_hybrid_record(
                            prefix=sb_prefix,
                            split=split,
                            source_passage_id=source_id,
                            source_document_id=doc_id,
                            model_name=model,
                            generator_family=str(g_rec.get("generator_family", model)),
                            pattern=sb_pattern,
                            sentences_with_labels=sb_items,
                            aligned_ordinals=True,
                        )
                        if sb_hyb is not None:
                            emitted.append(sb_hyb)
                            split_counts[split] += 1

            # 3. Multi-boundary H-P-G-H splice with non-overlapping P/G context (prefer adjacent chunk k+1 in same section)
            if include_multi_boundary and g_rec is not None and (max_per_split is None or split_counts[split] < max_per_split):
                if present_p_tiers:
                    p_tier_choice = self.rng.choice(present_p_tiers)
                    p_rec = inv_map[p_tier_choice]
                    p_all = _cf_sentences(p_rec)
                    g_source_rec = g_rec
                    hpgh_source_mode = "non_overlapping_halves"
                    hpgh_tail_pool = next_h_sents if next_h_sents else h_sents

                    doc_chunks = human_by_doc.get((split, doc_id), [])
                    cur_pos = doc_chunk_pos.get((split, doc_id, source_id))
                    if cur_pos is not None and cur_pos + 1 < len(doc_chunks):
                        cur_sec = str(doc_chunks[cur_pos].get("section_id") or "")
                        adj_rec = doc_chunks[cur_pos + 1]
                        adj_sec = str(adj_rec.get("section_id") or "")
                        adj_pid = str(adj_rec.get("chunk_id") or adj_rec.get("passage_id") or "")
                        if not cur_sec or not adj_sec or adj_sec == cur_sec:
                            adj_g = cf_by_key.get((split, adj_pid, model), {}).get("g_independent")
                            if adj_g is not None:
                                g_source_rec = adj_g
                                hpgh_source_mode = "adjacent_chunk"
                                _, adj_next_h = _neighbor_human_sents(split, doc_id, adj_pid, _human_sentences(adj_rec))
                                if adj_next_h:
                                    hpgh_tail_pool = adj_next_h

                    g_all_hpgh = _cf_sentences(g_source_rec)
                    if p_all and g_all_hpgh:
                        if hpgh_source_mode == "adjacent_chunk":
                            p_pool_hpgh = p_all
                            g_pool_hpgh = g_all_hpgh
                        else:
                            p_mid = max(1, len(p_all) // 2) if len(p_all) >= 2 else len(p_all)
                            g_mid = len(g_all_hpgh) // 2 if len(g_all_hpgh) >= 2 else 0
                            p_pool_hpgh = p_all[:p_mid]
                            g_pool_hpgh = g_all_hpgh[g_mid:]

                        lead_pool = prev_h_sents if prev_h_sents else h_sents
                        lead_len = self.rng.randint(1, min(2, len(lead_pool)))
                        tail_len = self.rng.randint(1, min(2, len(hpgh_tail_pool)))
                        p_len = self.rng.randint(1, min(2, len(p_pool_hpgh)))
                        p_start = self.rng.randint(0, len(p_pool_hpgh) - p_len)
                        g_len_m = self.rng.randint(1, min(2, len(g_pool_hpgh)))
                        g_start_m = self.rng.randint(0, len(g_pool_hpgh) - g_len_m)
                        lead_slice_hpgh = _select_non_dangling_slice(
                            lead_pool, lead_len, from_tail=True, fallback_pool=h_sents
                        )

                        hpgh_items = _drop_dangling_lead(_trim_to_token_budget(
                            [(s, LABEL_IDS["H"]) for s in lead_slice_hpgh]
                            + [(s, LABEL_IDS["P"]) for s in p_pool_hpgh[p_start:p_start + p_len]]
                            + [(s, LABEL_IDS["G"]) for s in g_pool_hpgh[g_start_m:g_start_m + g_len_m]]
                            + [(s, LABEL_IDS["H"]) for s in hpgh_tail_pool[:tail_len]]
                        ))
                        hpgh = _make_hybrid_record(
                            prefix="hpgh",
                            split=split,
                            source_passage_id=source_id,
                            source_document_id=doc_id,
                            model_name=model,
                            generator_family=str(g_source_rec.get("generator_family", model)),
                            pattern="H-P-G-H",
                            sentences_with_labels=hpgh_items,
                            aligned_ordinals=True,
                            extra_quality={
                                "p_tier": p_tier_choice,
                                "hpgh_source_mode": hpgh_source_mode,
                            },
                        )
                        if hpgh is not None:
                            emitted.append(hpgh)
                            split_counts[split] += 1

        # Deduplicate sequences with identical (split, text, sentence_labels)
        deduped: List[Dict[str, Any]] = []
        seen_text_labels: set[Tuple[str, str, Tuple[int, ...]]] = set()
        for item in emitted:
            dedup_key = (
                str(item.get("split", "")),
                canonical_compare_key(str(item.get("text", ""))),
                tuple(int(lbl) for lbl in item.get("sentence_labels", ())),
            )
            if dedup_key not in seen_text_labels:
                seen_text_labels.add(dedup_key)
                deduped.append(item)
        return deduped
