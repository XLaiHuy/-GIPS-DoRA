"""Semantic similarity scorers for quality gates."""

import math
import re
from collections import Counter
from typing import List, Optional, Set
from ..numeric_anchors import strip_citation_brackets
from .protocols import SimilarityScorerProtocol


class CharNGramSimilarityScorer(SimilarityScorerProtocol):
    """Robust, fast character n-gram cosine similarity scorer (token/embedding independent)."""

    def __init__(self, n: int = 3):
        self.n = n

    def _get_ngrams(self, text: str) -> Counter:
        normalized = re.sub(r"\s+", " ", text.lower().strip())
        if len(normalized) < self.n:
            return Counter([normalized])
        return Counter([normalized[i:i + self.n] for i in range(len(normalized) - self.n + 1)])

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """Computes cosine similarity between n-gram vectors of text_a and text_b."""
        vec_a = self._get_ngrams(text_a)
        vec_b = self._get_ngrams(text_b)

        intersection = set(vec_a.keys()).intersection(set(vec_b.keys()))
        dot_product = sum(vec_a[k] * vec_b[k] for k in intersection)

        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))


class EntityPreservationScorer(SimilarityScorerProtocol):
    """Measures preservation ratio of named entities, technical terms, and numeric metrics."""

    ENTITY_RE = re.compile(
        r"\b(?:[A-Z0-9]{2,}(?:[-.][A-Z0-9]+)*|\d+(?:\.\d+)?%?|[A-Z][a-zA-Z0-9_.-]+)\b"
    )
    STOP_TERMS = {
        "NÀY", "TRÊN", "DƯỚI", "CHÚNG", "MỘT", "CÁC", "NHỮNG", "VIỆC", "THEO",
        "TRONG", "CHO", "VỚI", "KHI", "ĐƯỢC", "LÀ", "CỦA", "VÀ", "HOẶC", "HÌNH",
        "BẢNG", "MÔ", "KẾT", "QUẢ", "TÔI",
        "TUY", "SAU", "QUA", "NAY", "NHU", "NGOAI",
        "DO", "TRUNG", "NAM", "CONG", "PHAN", "QUOC", "THONG", "NHUNG", "NHAN",
        "PHAT", "THUC", "KHAI", "CHINH", "CANG", "CUNG", "DUNG", "HANG", "RANG",
        "SANG", "TANG", "TRANG", "VUNG", "NGAY", "NGUOI", "NHIEU", "TREN", "DUOI",
        "TRUOC", "GIUA", "CACH", "LOAI", "NHOM", "MUON", "DUOC", "CHUA", "KHONG",
        "PHAI", "CAN",
    }
    VN_ABBREV_EXPANSIONS = {
        "DN": ("doanh nghiệp",),
        "KH": ("khoa học", "khách hàng", "kế hoạch"),
        "CN": ("công nghệ", "công nghiệp"),
        "CNTT": ("công nghệ thông tin",),
        "CSDL": ("cơ sở dữ liệu",),
        "TT": ("thông tin", "thị trường", "trung tâm"),
        "UBND": ("ủy ban nhân dân", "uỷ ban nhân dân"),
        "HTTT": ("hệ thống thông tin",),
        "KTXH": ("kinh tế xã hội", "kinh tế - xã hội"),
    }

    def extract_entities(self, text: str) -> Set[str]:
        raw = set(self.ENTITY_RE.findall(strip_citation_brackets(text)))
        return {
            m for m in raw
            if m.upper() not in self.STOP_TERMS and len(m) >= 2 and not m.startswith("—")
        }

    def compute_preservation(self, source_text: str, generated_text: str) -> float:
        src_ents = self.extract_entities(source_text)
        if not src_ents:
            return 1.0
        gen_ents = self.extract_entities(generated_text)
        gen_clean = strip_citation_brackets(generated_text)
        gen_lower = gen_clean.casefold()
        gen_compact = re.sub(r"[\s_-]+", "", gen_lower)
        matched = 0
        for ent in src_ents:
            if ent in gen_ents:
                matched += 1
                continue
            if re.search(rf"(?<!\w){re.escape(ent)}(?!\w)", gen_clean, re.IGNORECASE) is not None:
                matched += 1
                continue
            expansions = self.VN_ABBREV_EXPANSIONS.get(ent.upper(), ())
            if any(exp in gen_lower for exp in expansions):
                matched += 1
                continue
            ent_compact = re.sub(r"[\s_-]+", "", ent).casefold()
            if len(ent_compact) >= 4 and any(c.isalpha() for c in ent_compact) and ent_compact in gen_compact:
                matched += 1
        return float(matched / len(src_ents))

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """Alias conforming to SimilarityScorerProtocol."""
        return self.compute_preservation(text_a, text_b)

