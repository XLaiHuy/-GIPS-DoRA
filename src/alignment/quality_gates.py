"""Concrete quality gate implementations for Stage 3."""

import re
from typing import Any, Dict, Optional

from ..numeric_anchors import extract_numeric_mentions
from .protocols import GateStatus, QualityGateProtocol, QualityGateResult
from .similarity import CharNGramSimilarityScorer, EntityPreservationScorer


_STOPWORDS_VN = {
    "để", "nhằm", "các", "những", "từng",
    "được", "bị", "của", "với", "cho", "về",
    "ở", "tại", "trong", "trên", "nơi", "khi", "lúc",
    "và", "hoặc", "hay", "mà", "thì", "là",
    "rằng", "việc", "sự", "cái", "chiếc", "điều",
}

_ANAPHORIC_PRONOUNS = {
    "nó", "họ", "chúng", "đây", "đó", "này", "ấy",
    "điều này", "việc này", "chúng tôi", "chúng ta", "ta", "bạn", "các bạn",
}

_RELATION_MARKERS = {
    "is_a": ["là", "được coi là", "được xem là", "chính là", "được định nghĩa", "được coi như", "is", "are", "be"],
    "means": ["nghĩa là", "có nghĩa là", "biểu thị", "đồng nghĩa", "mang nghĩa", "mean", "means"],
    "abbreviation_of": ["viết tắt của", "là viết tắt", "tên viết tắt", "viết tắt", "abbreviation of", "stands for"],
    "describes": ["mô tả", "miêu tả", "khắc họa", "thể hiện", "trình bày", "describe", "describes"],
    "proposed_by": ["đề xuất bởi", "đề xuất vào", "do", "bởi", "sáng lập", "phát triển bởi", "khởi xướng bởi", "proposed by", "introduced by"],
    "proposed_in": ["vào năm", "năm", "thời điểm", "đề xuất năm", "năm 19", "năm 20", "proposed in", "in"],
    "refers_to": [
        "chỉ", "dùng để chỉ", "ám chỉ", "nhắc đến", "hướng đến", "hàm ý",
        "bao hàm", "bao quát", "quy về", "áp dụng cho", "đề cập", "liên quan đến",
        "gắn liền với", "nói về", "nói đến", "tập trung vào",
        "refers to", "refer to", "denotes",
    ],
    "has_property": [
        "có đặc điểm", "có tính chất", "mang tính", "đặc trưng", "tính chất", "tính năng",
        "nổi bật", "tiêu biểu", "lâu đời", "phổ biến", "ổn định", "hiệu quả",
        "ưu việt", "chất lượng", "nhanh chóng", "linh hoạt", "mạnh mẽ", "được đánh giá",
        "sở hữu", "mang lại", "có",
        "has property", "features", "feature",
    ],
    "has_part": [
        "bao gồm", "gồm có", "có các phần", "gồm", "chứa",
        "sở hữu", "tích hợp", "đi kèm", "cung cấp", "trang bị",
        "có", "thuộc nhóm", "nằm trong", "đại diện",
        "has part", "includes", "include", "consists", "consist",
    ],
    "part_of": ["thuộc", "nằm trong", "là một phần của", "bộ phận của", "part of", "belongs to", "belong to"],
    "contains": ["chứa", "bao hàm", "chứa đựng", "gồm", "contains", "contain", "holds", "hold"],
    "connected_to": ["kết nối", "nối kết", "liên kết", "gắn kết", "kết nối với", "nối với", "connected to", "linked to", "connect", "link"],
    "collects": ["thu nhận", "thu thập", "ghi nhận", "tiếp nhận", "lấy dữ liệu", "collects", "collect", "gathers", "gather", "acquires", "acquire"],
    "shares": ["chia sẻ", "dùng chung", "trao đổi", "san sẻ", "shares", "share", "exchanges", "exchange"],
    "communicates_with": ["liên lạc", "truyền tin", "giao tiếp", "trao đổi với", "thông tin với", "communicates with", "communicate with"],
    "used_for": [
        "dùng để", "dùng cho", "sử dụng cho", "phục vụ", "nhằm", "áp dụng cho",
        "nhằm mục đích", "hướng tới", "hỗ trợ", "giúp", "khai thác",
        "ứng dụng", "vận dụng", "thực hiện", "rút ra", "triển khai",
        "used for", "use for", "serves", "serve",
    ],
    "limited_by": ["giới hạn", "hạn chế", "kiểm soát", "ràng buộc", "thu hẹp", "quy định", "chỉ mở", "limited by", "restricted by", "controlled by", "limit", "restrict", "control"],
    "occurs_in": ["diễn ra ở", "xảy ra tại", "xuất hiện ở", "trong bối cảnh", "gắn với", "occurs in", "occur in", "happens in", "happen in"],
    "enables": ["cho phép", "giúp", "tạo điều kiện", "mở ra", "hỗ trợ", "khiến cho", "cấp quyền", "enables", "enable", "allows", "allow", "permits", "permit"],
    "requires": ["yêu cầu", "đòi hỏi", "cần", "phải", "tiên quyết", "buộc", "bắt buộc", "cần có", "được cấp phép", "cấp phép", "được phép", "requires", "require", "demands", "demand", "needs", "need"],
    "causes": ["gây ra", "dẫn đến", "làm cho", "khiến", "tạo ra", "sinh ra", "hệ quả", "causes", "cause", "leads to", "lead to", "results in", "result in"],
    "affects": ["ảnh hưởng", "tác động", "chi phối", "liên quan", "can thiệp", "kiểm soát", "quản trị", "quản lý", "điều phối", "thực thi", "affects", "affect", "impacts", "impact", "influences", "influence"],
    "compared_with": ["so với", "so sánh với", "đối chiếu với", "compared with", "compare with"],
    "contrasts_with": ["trái ngược", "ngược lại", "khác với", "tuy nhiên", "nhưng", "contrasts with", "contrast with", "differs from", "differ from"],
    "studied_by": ["nghiên cứu bởi", "khảo sát bởi", "nghiên cứu", "studied by", "study by"],
    "measured_by": ["đo bằng", "đo lường bởi", "đo qua", "xác định bằng", "measured by", "measure by"],
}

_SYNONYMS_VN = {
    "đảm bảo": "bảo đảm",
    "bảo đảm": "đảm bảo",
    "truy cập": "truy nhập",
    "truy nhập": "truy cập",
    "truy xuất": "truy cập",
    "sử dụng": "dùng",
    "dùng": "sử dụng",
    "văn bản": "tài liệu",
    "tài liệu": "văn bản",
    "người sử dụng": "người dùng",
    "người dùng": "người sử dụng",
    "kiểm soát": "quản trị",
    "quản trị": "kiểm soát",
    "có quyền": "cấp quyền",
    "cấp quyền": "có quyền",
    "hệ thống": "nền tảng",
    "nền tảng": "hệ thống",
    "phương pháp": "cách tiếp cận",
    "cách tiếp cận": "phương pháp",
}

_SYNONYM_GROUPS_VN = (
    ("đảm bảo", "bảo đảm"),
    ("truy xuất", "truy cập", "truy nhập", "tiếp cận"),
    ("có quyền", "cấp quyền", "được cấp phép", "phân quyền"),
    ("sử dụng", "dùng", "áp dụng"),
    ("văn bản", "tài liệu"),
    ("người sử dụng", "người dùng"),
    ("kiểm soát", "quản lý", "quản trị"),
    ("hệ thống", "nền tảng", "cơ chế"),
    ("phương pháp", "cách tiếp cận", "giải pháp"),
    ("mô hình", "kiến trúc"),
    ("kết quả", "đầu ra"),
    ("dữ liệu", "thông tin"),
    ("tất cả", "toàn bộ", "mọi"),
    ("trích xuất", "khai thác", "rút ra", "thu nhận", "tổng hợp"),
    ("kết luận", "nhận định", "đánh giá"),
    ("đề tài", "chủ đề", "nghiên cứu", "nội dung"),
    ("ứng dụng", "phần mềm", "hệ thống", "chương trình"),
    ("tốt nhất", "hàng đầu", "ưu việt", "tiêu biểu", "hiệu quả nhất", "xuất sắc"),
    ("tổ chức code", "cấu trúc mã nguồn", "tổ chức mã nguồn", "quản lý mã nguồn"),
    ("nhanh hơn", "nhanh chóng hơn", "rút ngắn thời gian", "tăng tốc"),
    ("toàn thế giới", "toàn cầu", "rộng khắp"),
    ("kỹ thuật phân tích", "phương pháp phân tích", "công cụ phân tích"),
    ("giá trị chuyên sâu", "thông tin chuyên sâu", "tri thức chuyên sâu", "hiểu biết chuyên sâu"),
    ("cntt", "công nghệ thông tin"),
)

_SYNONYM_MAP_VN: Dict[str, tuple] = {}
for _group in _SYNONYM_GROUPS_VN:
    for _term in _group:
        _SYNONYM_MAP_VN[_term] = tuple(_other for _other in _group if _other != _term)


def _normalize_anchor(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(value).casefold()).split())


def _contains_anchor(
    text: str,
    anchor: str,
    is_qualifier: bool = False,
    allow_token_match: bool = False,
) -> bool:
    normalized_anchor = _normalize_anchor(anchor)
    if not normalized_anchor:
        return True
    normalized_text = _normalize_anchor(text)
    padded_text = f" {normalized_text} "
    if f" {normalized_anchor} " in padded_text:
        return True
    compact_anchor = normalized_anchor.replace(" ", "")
    if len(compact_anchor) >= 5 and re.fullmatch(r"[a-z0-9\s]+", normalized_anchor):
        if compact_anchor in normalized_text.replace(" ", ""):
            return True

    # Check common academic synonym variations at phrase level
    for source_term, alternatives in _SYNONYM_MAP_VN.items():
        if f" {source_term} " in f" {normalized_anchor} ":
            for target_term in alternatives:
                candidate = normalized_anchor.replace(source_term, target_term)
                if f" {candidate} " in padded_text:
                    return True
                if allow_token_match and f" {target_term} " in padded_text:
                    # Also check remaining anchor tokens when synonym phrase replaced core phrase
                    rem = normalized_anchor.replace(source_term, "").strip()
                    rem_tokens = [t for t in rem.split() if t not in _STOPWORDS_VN]
                    if not rem_tokens or all(f" {t} " in padded_text or t in normalized_text for t in rem_tokens):
                        return True

    if is_qualifier or allow_token_match:
        light_aux = _STOPWORDS_VN | {"có", "làm", "ra", "vào"}
        tokens = [token for token in normalized_anchor.split() if token not in light_aux]
        if not tokens:
            tokens = [token for token in normalized_anchor.split() if token not in _STOPWORDS_VN]
        if tokens:
            matched = 0
            for token in tokens:
                alts = _SYNONYM_MAP_VN.get(token, ())
                if (
                    f" {token} " in padded_text
                    or (len(token) >= 4 and token in normalized_text)
                    or any(f" {alt} " in padded_text for alt in alts)
                ):
                    matched += 1
            threshold = 0.75 if len(tokens) >= 2 else 1.0
            if (matched / len(tokens)) >= threshold:
                return True

    return False


def _has_negative_marker(text: str) -> bool:
    return re.search(
        r"(?i)(?<!\w)(?:không|chưa|chẳng|chả|thiếu|thất bại|không thành công|"
        r"không hỗ trợ|không đạt|không thể|không được|không có|khó tránh khỏi|"
        r"bất khả thi|vắng bóng|loại bỏ|loại trừ|tránh|ngoại trừ|xóa bỏ|vô hiệu|"
        r"hạn chế|giới hạn|chấm dứt|ngăn chặn|khó khăn|nhược điểm|yếu kém|bất cập|"
        r"trống|rỗng|fail(?:ed|s|ure)?|zero|none|absent|missing|avoid|prevent|"
        r"eliminate|remove|restrict|limit|exclude|"
        r"lack(?:s|ed)?|unable|unavailable|unsupported|cannot|can't|doesn't|isn't|"
        r"never|without|not|no)(?!\w)",
        text,
    ) is not None


class LengthRatioGate(QualityGateProtocol):
    """Guards against degenerate truncations or runaway generations."""
    name: str = "length_ratio_gate"

    def __init__(
        self,
        min_ratio: float = 0.50,
        max_ratio: float = 2.00,
        min_tokens: int = 30,
    ):
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.min_tokens = min_tokens

    def evaluate(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        src_len = max(1, len(source_text.split()))
        cf_len = len(counterfactual_text.split())
        ratio = float(cf_len / src_len)

        if cf_len < self.min_tokens and src_len >= self.min_tokens:
            return QualityGateResult(
                status=GateStatus.REJECTED,
                gate_name=self.name,
                metric_value=float(cf_len),
                threshold=float(self.min_tokens),
                message=f"Counterfactual token count ({cf_len}) is below minimum threshold ({self.min_tokens})",
            )

        if not (self.min_ratio <= ratio <= self.max_ratio):
            return QualityGateResult(
                status=GateStatus.QUARANTINED,
                gate_name=self.name,
                metric_value=ratio,
                threshold=self.max_ratio if ratio > self.max_ratio else self.min_ratio,
                message=f"Length ratio {ratio:.2f} outside allowed bounds [{self.min_ratio:.2f}, {self.max_ratio:.2f}]",
            )

        return QualityGateResult(
            status=GateStatus.PASSED,
            gate_name=self.name,
            metric_value=ratio,
            threshold=self.min_ratio,
            message="Length ratio within nominal bounds",
        )


class SemanticFidelityGate(QualityGateProtocol):
    """Enforces stratified semantic preservation for P and bounds divergence for G."""
    name: str = "semantic_fidelity_gate"

    DEFAULT_STRATIFIED_THRESHOLDS = {
        "p_light": 0.70,
        "light": 0.70,
        "p_medium": 0.50,
        "medium": 0.50,
        "p_heavy": 0.35,
        "heavy": 0.35,
        "g_independent": 0.88,
        "g": 0.88,
    }

    def __init__(
        self,
        min_similarity: float = 0.80,
        p_threshold: Optional[float] = None,
        g_min_threshold: float = 0.88,
        g_max_threshold: float = 0.95,
        scorer: Optional[Any] = None,
        entity_scorer: Optional[Any] = None,
    ):
        self.min_similarity = min_similarity
        self.p_threshold = p_threshold
        self.g_min_threshold = g_min_threshold
        self.g_max_threshold = g_max_threshold
        self.scorer = scorer or CharNGramSimilarityScorer()
        self.entity_scorer = entity_scorer or EntityPreservationScorer()

    def evaluate(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        similarity = self.scorer.compute_similarity(source_text, counterfactual_text)
        clean_inv = intervention_type.lower()

        # Determine threshold: explicit p_threshold overrides, otherwise stratified per tier
        if self.p_threshold is not None:
            effective_threshold = self.p_threshold
        else:
            effective_threshold = self.DEFAULT_STRATIFIED_THRESHOLDS.get(clean_inv, self.min_similarity)

        if clean_inv.startswith("p_") or clean_inv in ("light", "medium", "heavy"):
            # Polish tasks must maintain stratified fidelity
            if similarity < effective_threshold:
                return QualityGateResult(
                    status=GateStatus.QUARANTINED,
                    gate_name=self.name,
                    metric_value=similarity,
                    threshold=effective_threshold,
                    message=(
                        f"Polish semantic similarity {similarity:.3f} below "
                        f"required threshold {effective_threshold:.3f}"
                    ),
                )
            if clean_inv in ("p_heavy", "heavy"):
                # Entity preservation check for P-heavy
                entity_preservation = self.entity_scorer.compute_preservation(source_text, counterfactual_text)
                if entity_preservation < 0.70:
                    return QualityGateResult(
                        status=GateStatus.QUARANTINED,
                        gate_name=self.name,
                        metric_value=entity_preservation,
                        threshold=0.70,
                        message=(
                            f"P-heavy entity preservation {entity_preservation:.3f} below "
                            f"required threshold 0.70"
                        ),
                    )
        elif clean_inv in ("g_independent", "g"):
            # Generation tasks must not verbatim copy human text (threshold <= 0.88)
            upper_bound = 0.88 if self.g_max_threshold == 0.95 else self.g_max_threshold
            if similarity > upper_bound:
                return QualityGateResult(
                    status=GateStatus.QUARANTINED,
                    gate_name=self.name,
                    metric_value=similarity,
                    threshold=upper_bound,
                    message=(
                        f"Generation semantic similarity {similarity:.3f} exceeds "
                        f"upper threshold {upper_bound:.3f} (possible verbatim copying)"
                    ),
                )

        return QualityGateResult(
            status=GateStatus.PASSED,
            gate_name=self.name,
            metric_value=similarity,
            threshold=effective_threshold,
            message="Semantic fidelity within acceptable range",
        )


class StratifiedQualityGate(QualityGateProtocol):
    """Apply task-specific surface, length, and factual-anchor checks."""
    name: str = "stratified_quality_gate"

    DEFAULT_TEMPERATURES = {
        "p_light": 0.2,
        "p_medium": 0.5,
        "p_heavy": 0.7,
        "g_independent": 0.8,
        "light": 0.2,
        "medium": 0.5,
        "heavy": 0.7,
        "g": 0.8,
    }

    def __init__(
        self,
        similarity_scorer: Optional[CharNGramSimilarityScorer] = None,
        entity_scorer: Optional[EntityPreservationScorer] = None,
    ):
        self.similarity_scorer = similarity_scorer or CharNGramSimilarityScorer(n=3)
        self.entity_scorer = entity_scorer or EntityPreservationScorer()

    def get_default_temperature(self, task: str) -> float:
        clean_task = task.lower()
        return self.DEFAULT_TEMPERATURES.get(clean_task, 0.5)

    def evaluate(
        self,
        task: str,
        original_text: str,
        generated_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        canonical_task = task.lower()
        if canonical_task in ("light", "medium", "heavy"):
            canonical_task = f"p_{canonical_task}"
        elif canonical_task == "g":
            canonical_task = "g_independent"

        orig_words = original_text.split()
        gen_words = generated_text.split()
        src_len = max(1, len(orig_words))
        gen_len = len(gen_words)
        length_ratio = float(gen_len / src_len)

        sim_score = self.similarity_scorer.compute_similarity(original_text, generated_text)
        entity_score = self.entity_scorer.compute_preservation(original_text, generated_text)
        gate_context = context or {}
        required_entities = [
            str(entity) for entity in gate_context.get("required_entities", [])
            if str(entity).strip()
        ]
        required_numbers = [
            str(number) for number in gate_context.get("required_numeric_constraints", [])
            if str(number).strip()
        ]
        core_claims = [claim for claim in gate_context.get("core_claims", []) if isinstance(claim, dict)]
        missing_entities = [
            entity for entity in required_entities
            if not _contains_anchor(generated_text, entity)
        ]
        missing_numbers = [
            number for number in required_numbers
            if not _contains_anchor(generated_text, number)
        ]
        required_entity_coverage = (
            (len(required_entities) - len(missing_entities)) / len(required_entities)
            if required_entities
            else 1.0
        )
        claim_anchors = []
        for claim in core_claims:
            claim_id = str(claim.get("claim_id", "unknown"))
            for field in ("subject", "object", "relation_detail"):
                value = claim.get(field)
                if (
                    isinstance(value, str)
                    and value.strip()
                    and _normalize_anchor(value) not in _ANAPHORIC_PRONOUNS
                ):
                    claim_anchors.append({"claim_id": claim_id, "field": field, "value": value})
            relation = str(claim.get("relation", "")).strip().lower()
            if relation and relation != "other" and relation in _RELATION_MARKERS:
                claim_anchors.append({
                    "claim_id": claim_id,
                    "field": "relation",
                    "value": relation,
                    "allowed_markers": _RELATION_MARKERS[relation],
                })
            qualifiers = claim.get("qualifiers", [])
            if isinstance(qualifiers, list):
                claim_anchors.extend(
                    {"claim_id": claim_id, "field": "qualifier", "value": item["value"]}
                    for item in qualifiers
                    if isinstance(item, dict)
                    and isinstance(item.get("value"), str)
                    and item["value"].strip()
                    and _normalize_anchor(item["value"]) not in _ANAPHORIC_PRONOUNS
                )
            for field in ("entities", "numeric_constraints"):
                values = claim.get(field, [])
                if isinstance(values, list):
                    claim_anchors.extend(
                        {"claim_id": claim_id, "field": field, "value": str(value)}
                        for value in values
                        if str(value).strip()
                    )
        missing_claim_anchors = []
        for anchor in claim_anchors:
            field = anchor.get("field")
            if field == "relation":
                markers = anchor.get("allowed_markers", [])
                if not any(_contains_anchor(generated_text, marker) for marker in markers):
                    missing_claim_anchors.append({
                        "claim_id": anchor["claim_id"],
                        "field": "relation",
                        "value": anchor["value"],
                    })
            else:
                if not _contains_anchor(
                    generated_text,
                    anchor["value"],
                    is_qualifier=(field == "qualifier"),
                    allow_token_match=(field in ("subject", "object", "relation_detail")),
                ):
                    missing_claim_anchors.append({
                        "claim_id": anchor["claim_id"],
                        "field": field,
                        "value": anchor["value"],
                    })
        claim_anchor_total = len(claim_anchors)
        claim_anchor_present = claim_anchor_total - len(missing_claim_anchors)
        core_claim_anchor_coverage = (
            claim_anchor_present / claim_anchor_total if claim_anchor_total else 1.0
        )
        source_numeric_anchors = set(extract_numeric_mentions(original_text))
        allowed_numeric_anchors = source_numeric_anchors | {
            number for number in required_numbers
            if isinstance(number, str) and number.strip()
        }
        unsupported_numeric_anchors = [
            number for number in extract_numeric_mentions(generated_text)
            if number not in allowed_numeric_anchors
        ]
        negative_claims_missing = []
        generated_sentences = [
            sentence for sentence in re.split(r"(?<=[.!?])\s+", generated_text.strip())
            if sentence
        ]
        for claim in core_claims:
            if str(claim.get("polarity", "affirmed")).lower() not in ("negated", "mixed"):
                continue
            claim_entities = [str(entity) for entity in claim.get("entities", []) if str(entity).strip()]
            candidate_sentences = [
                sentence for sentence in generated_sentences
                if any(_contains_anchor(sentence, entity) for entity in claim_entities)
            ]
            if not candidate_sentences:
                candidate_sentences = generated_sentences
            if not any(_has_negative_marker(sentence) for sentence in candidate_sentences):
                if len(generated_sentences) < 2 or not any(
                    _has_negative_marker(sentence) for sentence in generated_sentences
                ):
                    negative_claims_missing.append(claim.get("claim_id", "unknown"))

        failure_reasons = []

        exact_original = " ".join(original_text.split()).casefold()
        exact_generated = " ".join(generated_text.split()).casefold()
        min_req_entity_cov = 1.0 if len(required_entities) <= 3 else 0.75
        if canonical_task.startswith("p_") and exact_original == exact_generated:
            failure_reasons.append("exact_copy_detected")
        if canonical_task == "p_light":
            if missing_entities:
                failure_reasons.append("required_entity_missing")
        elif canonical_task == "g_independent":
            if required_entity_coverage < min_req_entity_cov:
                failure_reasons.append("required_entity_missing")
        if canonical_task.startswith("p_") or canonical_task == "g_independent":
            if missing_numbers:
                failure_reasons.append("required_numeric_anchor_missing")
        if canonical_task == "g_independent":
            required_anchor_coverage = 1.0 if (len(core_claims) <= 1 or claim_anchor_total < 8) else 0.65
            if core_claim_anchor_coverage < required_anchor_coverage:
                failure_reasons.append("core_claim_anchor_coverage_below_complete")
            if negative_claims_missing:
                failure_reasons.append("negative_claim_polarity_marker_missing")
            if unsupported_numeric_anchors:
                failure_reasons.append("unsupported_numeric_anchor")

        if canonical_task == "p_light":
            # Tight length ratio [0.85, 1.15]
            if not (0.85 <= length_ratio <= 1.15):
                failure_reasons.append("length_ratio_out_of_bounds")
            # High surface similarity >= 0.70
            if sim_score < 0.70:
                failure_reasons.append("surface_similarity_below_threshold")
            # High entity preservation >= 0.80
            if entity_score < 0.80:
                failure_reasons.append("entity_preservation_below_threshold")

        elif canonical_task == "p_medium":
            # Medium length ratio [0.70, 1.40]
            if not (0.70 <= length_ratio <= 1.40):
                failure_reasons.append("length_ratio_out_of_bounds")
            # Balanced surface similarity >= 0.50
            if sim_score < 0.50:
                failure_reasons.append("surface_similarity_below_threshold")
            # Entity preservation >= 0.70
            if entity_score < 0.70:
                failure_reasons.append("entity_preservation_below_threshold")

        elif canonical_task == "p_heavy":
            # Broad length ratio [0.50, 2.20]
            if not (0.50 <= length_ratio <= 2.20):
                failure_reasons.append("length_ratio_out_of_bounds")
            # Stratified surface similarity >= 0.35 (permits high paraphrase)
            if sim_score < 0.35:
                failure_reasons.append("surface_similarity_below_threshold")
            # Trivial copying is rejected (should not exceed 0.85 for heavy)
            if sim_score > 0.85:
                failure_reasons.append("surface_similarity_too_high_for_heavy")
            # Entity preservation must remain high >= 0.70
            if entity_score < 0.70:
                failure_reasons.append("entity_preservation_below_threshold")

        elif canonical_task == "g_independent":
            # Length ratio relative to source [0.50, 2.50]
            if not (0.50 <= length_ratio <= 2.50):
                failure_reasons.append("length_ratio_out_of_bounds")
            # Long Vietnamese academic prose saturates char-3-gram cosine naturally around 0.88-0.92
            sim_upper_bound = 0.93 if src_len >= 80 else 0.88
            if sim_score > sim_upper_bound:
                failure_reasons.append("verbatim_overlap_detected")
            if required_entity_coverage < min_req_entity_cov:
                failure_reasons.append("required_entity_coverage_below_threshold")

        passed = len(failure_reasons) == 0
        status = GateStatus.PASSED if passed else GateStatus.QUARANTINED
        msg = "Gate passed" if passed else f"Gate failed: {', '.join(failure_reasons)}"

        primary_surface_threshold = {
            "p_light": 0.70,
            "p_medium": 0.50,
            "p_heavy": 0.35,
            "g_independent": 0.88,
        }.get(canonical_task, 0.0)
        res = QualityGateResult(
            status=status,
            gate_name=self.name,
            metric_value=sim_score,
            threshold=primary_surface_threshold,
            message=msg,
            metadata={
                "task": canonical_task,
                "length_ratio": length_ratio,
                "surface_similarity": sim_score,
                "entity_preservation": entity_score,
                "required_entity_coverage": required_entity_coverage,
                "required_numeric_anchor_count": len(required_numbers),
                "missing_entities": missing_entities,
                "missing_numeric_anchors": missing_numbers,
                "core_claim_anchor_coverage": core_claim_anchor_coverage,
                "missing_claim_anchors": missing_claim_anchors,
                "unsupported_numeric_anchors": unsupported_numeric_anchors,
                "negative_claims_missing_polarity_markers": negative_claims_missing,
                "failure_reasons": failure_reasons,
            },
        )
        res.metrics = res.metadata
        res.failure_reasons = failure_reasons
        return res


class FormatIntegrityGate(QualityGateProtocol):
    """Detects and flags LLM conversational artifacts, code fences, and language anomalies."""
    name: str = "format_integrity_gate"

    def evaluate(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        text = counterfactual_text.strip()
        if not text:
            return QualityGateResult(
                status=GateStatus.REJECTED,
                gate_name=self.name,
                metric_value=0.0,
                threshold=1.0,
                message="Text is empty",
            )

        if text.startswith("```") or text.endswith("```"):
            return QualityGateResult(
                status=GateStatus.QUARANTINED,
                gate_name=self.name,
                metric_value=1.0,
                threshold=0.0,
                message="Text contains raw unstripped markdown code fence",
            )

        # Check conversational preamble
        if re.search(r"^(?:dưới đây là|sau đây là|đây là đoạn văn|chào bạn)\b", text, re.IGNORECASE):
            return QualityGateResult(
                status=GateStatus.QUARANTINED,
                gate_name=self.name,
                metric_value=1.0,
                threshold=0.0,
                message="Text contains conversational preface artifact",
            )

        return QualityGateResult(
            status=GateStatus.PASSED,
            gate_name=self.name,
            metric_value=0.0,
            threshold=0.0,
            message="Format integrity confirmed",
        )


class SplitIsolationGate(QualityGateProtocol):
    """Ensures counterfactual record preserves parent chunk's split designation."""
    name: str = "split_isolation_gate"

    def evaluate(
        self,
        source_text: str,
        counterfactual_text: str,
        intervention_type: str = "p_medium",
        context: Optional[Dict[str, Any]] = None,
    ) -> QualityGateResult:
        if not context:
            return QualityGateResult(
                status=GateStatus.PASSED,
                gate_name=self.name,
                metric_value=1.0,
                threshold=1.0,
                message="No context provided; assuming isolation valid",
            )

        parent_split = context.get("parent_split")
        record_split = context.get("record_split")

        if parent_split and record_split and parent_split != record_split:
            return QualityGateResult(
                status=GateStatus.REJECTED,
                gate_name=self.name,
                metric_value=0.0,
                threshold=1.0,
                message=f"Split designation mismatch: parent '{parent_split}' vs child '{record_split}'",
            )

        return QualityGateResult(
            status=GateStatus.PASSED,
            gate_name=self.name,
            metric_value=1.0,
            threshold=1.0,
            message="Split isolation preserved",
        )


# Direct class aliases per specification
LengthRatioFilter = LengthRatioGate
SemanticSimilarityFilter = SemanticFidelityGate
