"""Sentence segmentation and alignment component for Stage 3."""

import re
from typing import Any, Dict, List

APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ABBREV_RE = re.compile(
    r"\b(?:v\.v|v\.d|v\.b|vd|e\.g|i\.e|etc|al|th|tp|ts|th\.\s*s|gs|pgs|đh|cntt|vs)\.$",
    re.IGNORECASE,
)
LABEL_DOT_RE = re.compile(r"\b(?:hình|bảng|mục|chương|phần|bước)\s+\d+\.$", re.IGNORECASE)


class SentenceAligner:
    """Academic sentence segmentation and alignment engine."""

    def __init__(self):
        pass

    @staticmethod
    def count_tokens(text: str) -> int:
        return len(APPROX_TOKEN_RE.findall(text))

    def split_sentences(self, text: str) -> List[str]:
        """Splits Vietnamese academic text into clean sentences."""
        cleaned = text.strip()
        if not cleaned:
            return []

        raw_parts = re.split(r"([.!?…]+(?:\s+|$))", cleaned)
        sentences: List[str] = []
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
            is_abbrev = bool(ABBREV_RE.search(curr_trimmed)) or bool(LABEL_DOT_RE.search(curr_trimmed))
            is_decimal = bool(re.search(r"\b\d+\.$", curr_trimmed))

            if not is_abbrev and not is_decimal and re.search(r"[.!?…]$", curr_trimmed):
                if curr_trimmed:
                    sentences.append(curr_trimmed)
                current = ""

            i += 1

        if current.strip():
            sentences.append(current.strip())

        # Merge continuation fragments
        merged: List[str] = []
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

    def align_and_package(
        self,
        raw_text: str,
        record_id: str,
        label_id: int,
    ) -> Dict[str, Any]:
        """Packages segmented sentences with metadata and token counts."""
        sents = self.split_sentences(raw_text)
        packaged = []
        for idx, s in enumerate(sents):
            packaged.append({
                "sentence_id": f"{record_id}_s{idx:03d}",
                "ordinal": idx,
                "text": s,
                "approx_tokens": self.count_tokens(s),
                "label_id": label_id,
            })
        full_text = " ".join(sents)
        return {
            "text": full_text,
            "approx_tokens": self.count_tokens(full_text),
            "sentence_count": len(packaged),
            "sentences": packaged,
        }
