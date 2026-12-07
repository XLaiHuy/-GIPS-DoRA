"""Sentence segmentation and alignment for counterfactual generated text."""

import re
from typing import Any, Dict, List, Optional, Tuple

APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Common abbreviations in Vietnamese / CS academic text that should not trigger sentence split
ABBREV_RE = re.compile(
    r"\b(?:"
    r"(?:pgs|gs|ths|ts|ks|cn|bs|cđ)(?:\.(?:\s*(?:tskh|ts|ths|bs)))*|"
    r"tp\.hcm|tp|hcm|đh|cđ|nxb|cntt|p|q|"
    r"v\.v|v\.d|v\.b|vd|e\.g|i\.e|etc|al|et\s+al|vs|dr|prof|th"
    r")\.$",
    re.IGNORECASE,
)

# Numbered labels like "hình 3.", "hình 3.2.", "bảng 4.1.", "mục 2.1.3."
LABEL_DOT_RE = re.compile(
    r"\b(?:hình|bảng|mục|chương|phần|bước|tiểu\s+mục|công\s+thức)\s+\d+(?:\.\d+)*\.$",
    re.IGNORECASE,
)

ENUMERATED_SENTENCE_RE = re.compile(
    r"\[(?:Câu|cau)\s*(\d+)\]\s*(.*?)(?=\[(?:Câu|cau)\s*\d+\]|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def build_enumerated_text(sentences: List[str]) -> str:
    """Formats a list of sentences into enumerated prompt text with [Câu i] tags."""
    valid_sentences = [s.strip() for s in sentences if s and s.strip()]
    return "\n".join(f"[Câu {i+1}] {s}" for i, s in enumerate(valid_sentences))


def parse_enumerated_sentences(
    raw_text: str,
    expected_count: Optional[int] = None,
    strict: bool = False,
) -> Tuple[List[str], bool]:
    """Deterministically parses sentences marked with [Câu i] tags.

    Returns (parsed_sentences, success). If strict=True, raises ValueError on parsing failures.
    """
    cleaned = clean_llm_markdown(raw_text)
    matches = ENUMERATED_SENTENCE_RE.findall(cleaned)
    if not matches:
        if strict:
            raise ValueError(f"Sentence count mismatch: expected {expected_count}, got 0")
        return ([], False)

    parsed: List[str] = []
    expected_ord = 1
    for ord_str, sent in matches:
        ord_num = int(ord_str)
        if ord_num != expected_ord:
            if strict:
                raise ValueError(f"Ordinal sequence violation: expected {expected_ord}, got {ord_num}")
            return (parsed, False)

        clean_s = sent.strip()
        # Strip any code fence markers or trailing commentary
        clean_s = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", clean_s)
        clean_s = re.sub(r"```.*$", "", clean_s, flags=re.DOTALL).strip()
        clean_s = re.sub(
            r"\n+(?:Hy vọng|Chúc bạn|Mong rằng|Rất vui|Trên đây|Đoạn văn).*$",
            "",
            clean_s,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()
        if not clean_s:
            if strict:
                raise ValueError(f"Empty sentence at ordinal {ord_num}")
            return (parsed, False)

        parsed.append(clean_s)
        expected_ord += 1

    if expected_count is not None and expected_count > 0:
        if len(parsed) != expected_count:
            if strict:
                raise ValueError(f"Sentence count mismatch: expected {expected_count}, got {len(parsed)}")
            return (parsed, False)

    return (parsed, True)


def approx_tokens(text: str) -> int:
    return len(APPROX_TOKEN_RE.findall(text))


def clean_llm_markdown(text: str) -> str:
    """Strip markdown code fences, preface chatter, and extraneous quotes often emitted by LLMs."""
    if not text:
        return ""

    cleaned = text.strip()

    preamble_pattern = re.compile(
        r"^(?:(?:Dưới đây|Sau đây)\s+là(?:\s+bản dịch|\s+kết quả|\s+đoạn văn)?"
        r"(?:\s+(?:sau khi\s+|đã\s+)?(?:hiệu đính|chỉnh sửa))?[:\n]\s*|"
        r"Đoạn văn sau khi (?:hiệu đính|chỉnh sửa)[:\n]\s*|"
        r"Đoạn văn đã (?:hiệu đính|chỉnh sửa)[:\n]\s*|"
        r"Đoạn văn học thuật[:\n]\s*|"
        r"(?:Bản dịch|Kết quả)[:\n]\s*|"
        r"Chắc chắn rồi[!,.:]?\s*|"
        r"Tất nhiên[!,.:]?\s*)",
        flags=re.IGNORECASE,
    )

    prev = None
    while prev != cleaned:
        prev = cleaned

        # 1. Strip surrounding quotation marks if wrapped (loop handles triple/nested quotes)
        while len(cleaned) >= 2 and (
            (cleaned.startswith('"') and cleaned.endswith('"'))
            or (cleaned.startswith("'") and cleaned.endswith("'"))
            or (cleaned.startswith("“") and cleaned.endswith("”"))
        ):
            cleaned = cleaned[1:-1].strip()

        # 2. Strip markdown code blocks ```...```
        while cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", cleaned)
            cleaned = re.sub(r"\n?\s*```$", "", cleaned)
            cleaned = cleaned.strip()

        # 3. Strip preface artifacts
        cleaned = preamble_pattern.sub("", cleaned).strip()

    return cleaned.strip()


def segment_sentences(text: str) -> List[str]:
    """Segment Vietnamese academic text into clean, coherent sentences."""
    cleaned = clean_llm_markdown(text)
    if not cleaned:
        return []

    # Normalize spaced dots like '. . .' or '. .' to ellipsis '…'
    cleaned = re.sub(r"\.\s*\.\s*\.", "…", cleaned)
    cleaned = re.sub(r"\.\s*\.", "…", cleaned)

    raw_parts = re.split(r"([.!?…]+(?:\s+|$))", cleaned)
    sentences = []
    current = ""

    i = 0
    while i < len(raw_parts):
        chunk = raw_parts[i]
        if not chunk:
            i += 1
            continue

        current += chunk

        if i + 1 < len(raw_parts) and re.match(r"^[.!?…]+(?:\s+|$)", raw_parts[i + 1]):
            current += raw_parts[i + 1]
            i += 1

        curr_trimmed = current.strip()
        next_part = ""
        j = i + 1
        while j < len(raw_parts):
            if raw_parts[j].strip():
                next_part = raw_parts[j].strip()
                break
            j += 1

        is_single_letter_initial = bool(re.search(r"\b[A-Z]\.$", curr_trimmed))
        is_abbrev = bool(ABBREV_RE.search(curr_trimmed)) or is_single_letter_initial

        is_label_dot = False
        if bool(LABEL_DOT_RE.search(curr_trimmed)):
            # If followed by lowercase or if current segment is only the label itself
            if next_part and next_part[0].islower():
                is_label_dot = True
            elif re.fullmatch(r"^(?:hình|bảng|mục|chương|phần|bước|tiểu\s+mục|công\s+thức)\s+\d+(?:\.\d+)*\.$", curr_trimmed, re.IGNORECASE):
                is_label_dot = True

        is_list_marker = bool(re.match(r"^(?:[A-Za-z]\.|\d{1,3}\.)$", curr_trimmed))

        if not is_abbrev and not is_label_dot and not is_list_marker and re.search(r"[.!?…]$", curr_trimmed):
            if curr_trimmed:
                sentences.append(curr_trimmed)
            current = ""

        i += 1

    if current.strip():
        sentences.append(current.strip())

    merged = []
    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        if merged and (
            s_clean[0].islower()
            or (not merged[-1].endswith((".", "!", "?", "…")) and len(s_clean.split()) < 4)
        ):
            merged[-1] = f"{merged[-1]} {s_clean}"
        else:
            merged.append(s_clean)

    return merged


def align_and_package_sentences(
    raw_text: str,
    record_id: str,
    label_id: int,
) -> Dict[str, Any]:
    """Cleans, heals, segments, and packages sentences for a counterfactual record."""
    raw_text = clean_llm_markdown(raw_text)
    sentences_text = segment_sentences(raw_text)
    full_healed_text = " ".join(sentences_text)

    sentence_records = []
    for idx, s_text in enumerate(sentences_text):
        s_id = f"{record_id}_sent_{idx:03d}"
        sentence_records.append({
            "sentence_id": s_id,
            "ordinal": idx,
            "text": s_text,
            "approx_tokens": approx_tokens(s_text),
            "label_id": label_id,
        })

    return {
        "text": full_healed_text,
        "approx_tokens": approx_tokens(full_healed_text),
        "sentence_count": len(sentence_records),
        "sentences": sentence_records,
    }


class AcademicCleaner:
    """Helper wrapper for cleaning and segmenting LLM outputs."""

    clean_markdown = staticmethod(clean_llm_markdown)
    segment_sentences = staticmethod(segment_sentences)
    package_sentences = staticmethod(align_and_package_sentences)
    parse_enumerated_sentences = staticmethod(parse_enumerated_sentences)
    build_enumerated_text = staticmethod(build_enumerated_text)
