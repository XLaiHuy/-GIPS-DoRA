"""Semantic Skeleton Extractor for GIPS-DoRA Counterfactual Generation.

Extracts:
1. Technical entities (acronyms, frameworks, algorithms, technologies).
2. Numeric constraints & metrics (percentages, versions, dimensions).
3. Core assertions & technical functional statements.
4. Target length metrics (token count bucket, sentence count bounds).

Feeds independent AI generators (G) without any verbatim human text,
satisfying the Section 4.3 requirement of the GIPS-DoRA architecture.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


class ZeroSurfaceLeakageError(ValueError):
    """Raised when verbatim surface leakage is detected in generation prompts or skeletons."""
    pass


def extract_word_ngrams(text: str, n: int = 4) -> Set[str]:
    """Extracts lowercase contiguous n-grams of words without punctuation."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


_VN_GLUE_WORDS = frozenset({
    "của", "và", "trong", "là", "để", "với", "có", "thể", "các", "những", "được",
    "một", "nhằm", "về", "cho", "từ", "đến", "khi", "đã", "sẽ", "này", "đó",
    "trên", "dưới", "theo", "như", "hoặc", "hay", "mà", "thì", "nhưng", "bởi",
    "vì", "do", "nên", "rằng", "cũng", "còn", "lại", "ra", "vào", "qua", "hơn",
    "nhất", "rất", "chỉ", "mỗi", "mọi", "nhiều", "sự", "việc", "bằng", "tại",
    "ở", "cùng", "đồng", "thời", "tuy", "nếu", "vẫn", "đang", "bị", "lên", "xuống",
    "tính", "cách", "mặt", "phải", "cần", "nào", "đều", "chưa", "không", "đây",
    "vậy", "thêm", "khác", "nhau", "giữa", "sau", "trước", "ngay",
})


def compute_verbatim_leakage(
    human_text: str,
    assertions: List[str],
    whitelist_entities: Optional[List[str]] = None,
    n: int = 4,
) -> List[str]:
    """Find copied n-grams, exempting only n-grams inside allowed skeleton phrases.

    Entity tokens are deliberately kept as ordered phrases. Flattening all entity
    words into a set incorrectly exempts copied phrases assembled across separate
    entities, such as ``machine learning neural network``. When checking long
    output spans (n >= 8), contiguous multi-phrase skeleton coverage plus common
    Vietnamese glue words is permitted alongside a hard 16-gram copy guard.
    """
    human_ngrams = extract_word_ngrams(human_text, n=n)
    whitelist_phrases = [
        re.sub(r"[^\w\s]", " ", ent.lower()).split()
        for ent in (whitelist_entities or [])
        if ent and ent.strip()
    ]

    def is_inside_allowed_entity(ngram: str) -> bool:
        words = ngram.split()
        for phrase in whitelist_phrases:
            if len(words) <= len(phrase):
                if any(phrase[i:i + len(words)] == words for i in range(len(phrase) - len(words) + 1)):
                    return True
            elif len(phrase) >= 4 and (len(words) - len(phrase)) <= 3:
                phrase_str = " ".join(phrase)
                if f" {phrase_str} " in f" {ngram} ":
                    return True
        return False

    leaks = []
    seen_leaks = set()
    if n < 8:
        for a in assertions:
            a_ngrams = extract_word_ngrams(a, n=n)
            for ng in human_ngrams.intersection(a_ngrams):
                if not is_inside_allowed_entity(ng) and ng not in seen_leaks:
                    leaks.append(ng)
                    seen_leaks.add(ng)
    else:
        for a in assertions:
            a_words = re.sub(r"[^\w\s]", " ", a.lower()).split()
            if len(a_words) < n:
                continue
            masked = [w in _VN_GLUE_WORDS for w in a_words]
            for phrase in whitelist_phrases:
                plen = len(phrase)
                if plen < 1 or (plen == 1 and len(phrase[0]) < 3) or plen > len(a_words):
                    continue
                for start in range(len(a_words) - plen + 1):
                    if a_words[start:start + plen] == phrase:
                        for pos in range(start, start + plen):
                            masked[pos] = True
            for i in range(len(a_words) - n + 1):
                ng = " ".join(a_words[i:i + n])
                if ng not in human_ngrams or ng in seen_leaks:
                    continue
                if is_inside_allowed_entity(ng):
                    continue
                unmasked = sum(1 for pos in range(i, i + n) if not masked[pos])
                if unmasked >= 5:
                    leaks.append(ng)
                    seen_leaks.add(ng)

        hard_human = extract_word_ngrams(human_text, n=16)
        if hard_human:
            for a in assertions:
                a_words = re.sub(r"[^\w\s]", " ", a.lower()).split()
                if len(a_words) < 16:
                    continue
                masked16 = [w in _VN_GLUE_WORDS for w in a_words]
                for phrase in whitelist_phrases:
                    plen = len(phrase)
                    if plen < 1 or (plen == 1 and len(phrase[0]) < 3) or plen > len(a_words):
                        continue
                    for start in range(len(a_words) - plen + 1):
                        if a_words[start:start + plen] == phrase:
                            for pos in range(start, start + plen):
                                masked16[pos] = True
                for i in range(len(a_words) - 16 + 1):
                    hard_ng = " ".join(a_words[i:i + 16])
                    if hard_ng not in hard_human or hard_ng in seen_leaks:
                        continue
                    unmasked_16 = sum(1 for pos in range(i, i + 16) if not masked16[pos])
                    if unmasked_16 >= 6:
                        leaks.append(hard_ng)
                        seen_leaks.add(hard_ng)
    return leaks


APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ACRONYM_RE = re.compile(r"\b[A-Z0-9]{2,}(?:[-.][A-Z0-9]+)*\b")
HYPHEN_TECH_RE = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")
TECH_TERM_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|\.?[A-Z]+[a-z0-9]+\.[A-Za-z0-9]+|[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+)\b"
)
NUMERIC_CONSTRAINT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|ms|s|fps|kb|mb|gb|ghz|mhz|pixels?|điểm|lần|bước|epoch|epochs|batch|k|K|M|B)\b|"
    r"\b[A-Za-z_]+\s*=\s*\d+(?:\.\d+)?|"
    r"\bv\d+(?:\.\d+)*\b|"
    r"\b\d+\.\d+\b)"
)

ASSERTION_CUES = [
    "hợp nhất", "tích hợp", "tối ưu", "cung cấp", "hỗ trợ", "xây dựng", "phát triển",
    "áp dụng", "triển khai", "đánh giá", "phân tích", "nâng cao", "cải tiến", "tự động",
    "xử lý", "kết nối", "huấn luyện", "đạt được", "thực hiện", "thiết kế", "kiểm thử",
]

STOP_TERMS = {
    "NÀY", "TRÊN", "DƯỚI", "CHÚNG", "MỘT", "CÁC", "NHỮNG", "VIỆC", "THEO",
    "TRONG", "CHO", "VỚI", "KHI", "ĐƯỢC", "LÀ", "CỦA", "VÀ", "HOẶC", "HÌNH", "BẢNG",
    "BẠN", "CÁC BẠN", "NẾU", "TUY", "SAU", "ĐÂY", "ĐÓ",
    "V.V", "E.G", "I.E", "ETC", "V.D", "VV", "EG", "IE", "VD",
}

KNOWN_FRAMEWORKS = [
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "HuggingFace", "BERT", "ResNet",
    "Transformer", "LSTM", "CNN", "RNN", "YOLO", "FastAPI", "Django", "Flask",
    "React", "Docker", "Kubernetes", "PostgreSQL", "MongoDB", "MySQL", "Redis",
    "Kafka", "RabbitMQ", "Linux", "Ubuntu", "REST", "GraphQL", "Microservices",
    "OpenCV", "CUDA", "LLaMA", "DeepSeek", "Gemma", "Qwen", "Claude", "OpenAI",
]

DEFAULT_TOPIC_ENTITIES = {
    "software_engineering": ["kiến trúc phần mềm", "hệ thống", "cơ sở dữ liệu", "API"],
    "artificial_intelligence": ["mô hình học máy", "mạng nơ-ron", "tập dữ liệu", "độ chính xác"],
    "cybersecurity": ["bảo mật hệ thống", "mã hóa", "giao thức an toàn", "xác thực"],
    "networking": ["mạng máy tính", "giao thức mạng", "băng thông", "định tuyến"],
    "information_systems": ["hệ thống thông tin", "nghiệp vụ", "quản lý dữ liệu", "tự động hóa"],
}


def approx_tokens(text: str) -> int:
    return len(APPROX_TOKEN_RE.findall(text))


def get_token_bucket(token_count: int) -> str:
    if token_count < 128:
        return "64-127"
    elif token_count < 256:
        return "128-255"
    elif token_count <= 512:
        return "256-512"
    else:
        return ">512"


class SemanticSkeletonExtractor:
    """Extracts high-level academic concepts without transferring verbatim text."""

    def __init__(self, doc_metadata_path: Optional[Path] = None):
        self.doc_titles: Dict[str, str] = {}
        if doc_metadata_path and doc_metadata_path.exists():
            self._load_doc_titles(doc_metadata_path)

    def _load_doc_titles(self, doc_metadata_path: Path):
        with open(doc_metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                    doc_id = doc.get("document_id")
                    if doc_id:
                        self.doc_titles[doc_id] = doc.get("title", "")
                except Exception:
                    continue

    def extract_entities(self, text: str) -> List[str]:
        """Extract technical terms, acronyms, and frameworks."""
        entities = set()
        for m in ACRONYM_RE.findall(text):
            if m.upper() not in STOP_TERMS and len(m) >= 2 and not m.isdigit():
                entities.add(m)

        for m in HYPHEN_TECH_RE.findall(text):
            if any(c.isalpha() for c in m) and len(m) >= 3:
                entities.add(m)

        for m in TECH_TERM_RE.findall(text):
            if len(m) >= 3 and not m.isdigit():
                entities.add(m)

        for m in re.findall(r"[\"']([^\"']{2,40})[\"']", text):
            if m.strip():
                entities.add(m.strip())

        for m in re.findall(r"\(([^)]{2,40})\)", text):
            clean_m = m.strip()
            if any(c.isupper() for c in clean_m) and len(clean_m.split()) <= 4:
                entities.add(clean_m)

        # Check known frameworks and technologies (case-insensitive word boundary match)
        for fw in KNOWN_FRAMEWORKS:
            if re.search(rf"\b{re.escape(fw)}\b", text, re.IGNORECASE):
                entities.add(fw)

        clean_entities = [
            e for e in sorted(entities)
            if not e.isnumeric()
            and len(e) > 1
            and e.upper() not in STOP_TERMS
            and e.strip(".").upper() not in STOP_TERMS
        ]
        return clean_entities[:15]

    def extract_numeric_constraints(self, text: str) -> List[str]:
        """Extract quantitative benchmarks, parameters, and versions."""
        matches = NUMERIC_CONSTRAINT_RE.findall(text)
        seen = set()
        results = []
        for m in matches:
            m_clean = m.strip()
            if m_clean not in seen:
                seen.add(m_clean)
                results.append(m_clean)
        return results

    CUE_ACTION_MAP = {
        "tối ưu": "Tối ưu hóa hiệu năng và thông số vận hành",
        "áp dụng": "Áp dụng phương pháp và mô hình tiên tiến",
        "cung cấp": "Cung cấp giải pháp kỹ thuật và cơ chế thực thi",
        "triển khai": "Triển khai kiến trúc hệ thống và tích hợp thành phần",
        "đánh giá": "Đánh giá định lượng kết quả thực nghiệm và độ chính xác",
        "phân tích": "Phân tích cấu trúc dữ liệu và luồng xử lý thông tin",
        "nâng cao": "Nâng cao năng lực tính toán và độ tin cậy của hệ thống",
        "cải tiến": "Cải tiến thuật toán và quy trình xử lý dữ liệu",
        "huấn luyện": "Huấn luyện mô hình và tinh chỉnh siêu tham số",
        "thiết kế": "Thiết kế kiến trúc giải pháp và mô hình hóa chức năng",
        "xây dựng": "Xây dựng hạ tầng kỹ thuật và module xử lý chuyên dụng",
        "xử lý": "Xử lý dữ liệu quy mô lớn và chuẩn hóa thông tin",
        "kết nối": "Kết nối và đồng bộ hóa các dịch vụ thành phần",
        "kiểm thử": "Kiểm thử kiểm chứng tính đúng đắn và hiệu năng",
        "hợp nhất": "Hợp nhất và tích hợp đa nguồn dữ liệu",
        "hỗ trợ": "Hỗ trợ mở rộng quy mô và tương thích hệ thống",
        "phát triển": "Phát triển công cụ và module chức năng mở rộng",
        "tự động": "Tự động hóa quy trình nghiệp vụ và luồng xử lý",
        "đạt được": "Đạt được các chỉ tiêu kỹ thuật và hiệu quả mong muốn",
        "thực hiện": "Thực hiện kiểm thử và đánh giá toàn diện",
    }

    def extract_assertions(
        self,
        text: str,
        sentences: Optional[List[str]] = None,
        entities: Optional[List[str]] = None,
        topic_cluster: str = "computer_science_and_information_technology",
    ) -> List[str]:
        """Return no claims when no source-grounded extractor is configured.

        Earlier versions guessed claims from generic cue verbs (for example, a
        sentence containing ``đánh giá`` always became an experimental-evaluation
        claim). That silently changed the source meaning. Production G generation
        now supplies structured claims from the configured provider; this local
        extractor intentionally fails closed instead of inventing propositions.
        """
        return []

    def extract_skeleton(self, passage: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts a complete Semantic Skeleton from a human chunk/passage record."""
        if passage is None:
            raise ValueError("Passage record cannot be None.")
        if not isinstance(passage, dict):
            raise ValueError("Passage record must be a dictionary.")

        text = passage.get("text", "")
        if not text or not text.strip():
            raise ValueError("Input passage text cannot be empty or whitespace only.")

        passage_id = passage.get("chunk_id", passage.get("passage_id", ""))
        doc_id = passage.get("document_id", passage.get("source_document_id", ""))
        topic = passage.get(
            "topic_cluster", "computer_science_and_information_technology"
        )

        # Titles and headings are raw source strings. They are not included in
        # the generation skeleton; technical entities and structured claims are
        # the allowed context surface.

        tok_count = max(32, passage.get("approx_tokens") or approx_tokens(text))
        sent_count = passage.get("sentence_count") or max(1, len(re.split(r"(?<=[.!?])\s+", text.strip())))

        entities = self.extract_entities(text)
        constraints = self.extract_numeric_constraints(text)

        bucket = get_token_bucket(tok_count)

        return {
            "source_passage_id": passage_id,
            "source_document_id": doc_id,
            "topic_cluster": topic,
            "token_bucket": bucket,
            "target_length_bucket": bucket,
            "target_tokens": tok_count,
            "target_sentences": sent_count,
            "key_entities": entities[:15],
            "core_assertions": [],
            "core_claims": list(passage.get("core_claims", [])),
            "numeric_constraints": constraints,
            "extractor_version": "v2.0",
            "surface_policy": "body_omitted_exact_entity_phrases_allowed",
        }
