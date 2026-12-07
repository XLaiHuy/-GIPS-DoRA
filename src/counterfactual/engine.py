"""Counterfactual Generation Engine and Batch Orchestrator."""

from datetime import datetime, timezone
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import gzip
import hashlib
from itertools import islice
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Union

from .aligner import (
    align_and_package_sentences,
    approx_tokens,
    clean_llm_markdown,
    parse_enumerated_sentences,
    segment_sentences,
)
from .claims import (
    CLAIM_EXTRACTOR_VERSION,
    SEMANTIC_REPRESENTATION_VERSION,
    claims_from_mock_skeleton,
    parse_structured_claims,
)
from .prompts import (
    CLAIM_EXTRACTION_RESPONSE_FORMAT,
    CLAIM_EXTRACTION_PROMPT_VERSION,
    GENERATION_PROMPT_VERSION,
    PROMPT_TEMPLATE_VERSION,
    build_claim_extraction_prompt,
    build_generation_prompt,
    build_generation_retry_instruction,
    build_polish_prompt,
    compute_prompt_hash,
)
from .providers.base import AuthenticationError, IncompleteResponseError
from .router import ModelRouter
from .skeleton import SemanticSkeletonExtractor, compute_verbatim_leakage
from .skeleton_cache import ClaimSkeletonCache
from ..alignment.quality_gates import StratifiedQualityGate
from ..numeric_anchors import extract_numeric_mentions

logger = logging.getLogger("counterfactual_pipeline")
_COUNTERFACTUAL_VALIDATOR = None

TIERED_TEMPERATURES = {
    "p_light": 0.2,
    "light": 0.2,
    "p_medium": 0.5,
    "medium": 0.5,
    "p_heavy": 0.7,
    "heavy": 0.7,
    "g_independent": 0.8,
    "g": 0.8,
}


def make_counterfactual_record_id(
    source_passage_id: str,
    intervention_type: str,
    generator_family: str,
    model_name: str,
) -> str:
    """Build a stable record ID that remains unique across generators and models."""
    def slug(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-") or "unknown"

    model_key = hashlib.sha256(f"{generator_family}\0{model_name}".encode("utf-8")).hexdigest()[:10]
    return (
        f"{slug(source_passage_id)}_{slug(intervention_type)}_"
        f"{slug(generator_family)}_{slug(model_name)[:48]}_{model_key}"
    )


_NON_ENTITY_TERMS = frozenset({
    "BẠN", "CÁC BẠN", "NÓ", "HỌ", "CHÚNG", "CHÚNG TÔI", "CHÚNG TA", "ĐÂY", "ĐÓ",
    "KHI", "NẾU", "TUY", "SAU", "TRƯỚC", "TRONG", "NGOÀI", "THEO", "VÌ", "DO",
    "NHƯ", "VÍ DỤ", "NHƯ VẬY", "DO ĐÓ", "TUY NHIÊN", "BÊN CẠNH ĐÓ", "HÌNH",
    "BẢNG", "CHƯƠNG", "MỤC", "PHẦN",
})


def _is_technical_entity(value: str) -> bool:
    """Return True for compact proper nouns, acronyms, or technical identifiers."""
    compact = " ".join(str(value).split())
    tokens = compact.split()
    if not tokens or len(tokens) > 4:
        return False
    if compact.upper() in _NON_ENTITY_TERMS:
        return False
    if len(tokens) == 1:
        has_digit_or_sym = any(ch.isdigit() or ch in "-_./" for ch in compact)
        if not has_digit_or_sym and not compact.isupper() and not compact.isascii():
            return False
        return (
            any(ch.isupper() or ch.isdigit() for ch in compact)
            or any(sym in compact for sym in ("-", "_", ".", "/"))
        )
    special_tokens = sum(
        1 for t in tokens
        if t[0].isupper() or any(ch.isdigit() or ch in "-_./" for ch in t)
    )
    has_lower_vn = any(t[0].islower() and not t.isascii() for t in tokens)
    if has_lower_vn or special_tokens < 2:
        return False
    return (
        any(ch.isupper() or ch.isdigit() for ch in compact)
        or any(sym in compact for sym in ("-", "_", ".", "/"))
    )


def _claim_retry_instruction(validation_error: str) -> str:
    """Give claim extraction a correction that matches the failed validator."""
    if "copied source n-grams" in validation_error:
        return (
            "Lần trước fact tuple bị loại vì lặp nguyên văn cụm từ nguồn. Hãy giữ mỗi trường subject/object/qualifier "
            "ngắn và không để các trường ghép thành chuỗi trùng 12 tiếng liên tiếp với câu nguồn. "
            "Chỉ evidence_span được phép chép nguyên văn. Giữ nguyên quan hệ, phủ định và số liệu; trả JSON đúng schema."
        )
    if "must be compact" in validation_error:
        return (
            f"Lần trước {validation_error}. Sửa đúng trường bị nêu: mỗi subject, object, relation_detail và qualifier.value "
            "không quá 7 từ cách nhau bằng khoảng trắng, trừ entity kỹ thuật dài đã khai báo. "
            "Nếu điều kiện dài, tách thành nhiều qualifier cùng kind; không bỏ điều kiện làm đổi nghĩa. "
            "Chỉ evidence_span được chép nguyên văn. Trả JSON đúng schema."
        )
    if "is absent from its source sentence" in validation_error:
        return (
            f"Lần trước {validation_error}. Sửa đúng trường bị nêu: subject, object, qualifier.value và relation_detail "
            "phải là cụm ngắn xuất hiện nguyên dạng trong câu nguồn có cùng source_sentence_index. "
            "Không dịch, đổi cách gọi hoặc lấy bằng chứng từ câu khác. Relation vẫn chọn từ tập đóng. "
            "Chỉ evidence_span được chép nguyên văn; trả JSON đúng schema."
        )
    if "numeric" in validation_error.casefold():
        return (
            "Lần trước fact tuple sai kiểm tra số liệu. Chỉ dùng số và đơn vị xuất hiện nguyên dạng trong đúng câu nguồn; "
            "không tự thêm, đổi định dạng hoặc đổi đơn vị. Mọi số liệu câu nguồn phải được giữ trong numeric_constraints "
            "hoặc một trường fact. Trả JSON đúng schema."
        )
    return (
        "Lần trước fact tuple sai kiểm tra cấu trúc hoặc evidence. Mỗi câu nguồn cần ít nhất một fact; "
        "subject, object và qualifier phải ngắn, có trong đúng câu nguồn; relation phải thuộc tập cho phép. "
        "source_sentence_index phải đúng và evidence_span phải là đoạn chép chính xác từ câu đó. "
        "Trả JSON đúng schema, không giải thích."
    )


_DOC_SENTENCE_CACHE: Dict[str, Dict[str, str]] = {}


def _load_document_sentence_ledger(doc_id: str) -> Dict[str, str]:
    """Loads sentence texts indexed by sentence_id from the document sentence ledger."""
    if not doc_id:
        return {}
    if doc_id in _DOC_SENTENCE_CACHE:
        return _DOC_SENTENCE_CACHE[doc_id]
    cache: Dict[str, str] = {}
    ledger_path = Path(f"human_corpus_v2/documents/{doc_id}/sentences.jsonl.gz")
    if ledger_path.exists():
        try:
            with gzip.open(ledger_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sid = obj.get("sentence_id")
                    stext = obj.get("text")
                    if sid and stext:
                        cache[sid] = stext
        except Exception:
            pass
    _DOC_SENTENCE_CACHE[doc_id] = cache
    return cache


def _source_sentence_texts(chunk: Dict[str, Any]) -> List[str]:
    """Use stored sentence text only when it is actually contained in the passage.

    Some split exports store sentence IDs in ``sentences`` and repeat those IDs
    in ``sentence_ids``. Treating those IDs as text corrupts P-light and claim
    extraction, so such rows fall back to ledger lookup or segmentation of the passage text.
    """
    passage_text = str(chunk.get("text", ""))
    stored_sentences = chunk.get("sentences")
    if isinstance(stored_sentences, list):
        texts = []
        for sentence in stored_sentences:
            if isinstance(sentence, str):
                text = sentence
            elif isinstance(sentence, dict):
                text = sentence.get("text") or sentence.get("sentence_text") or ""
            else:
                continue
            if isinstance(text, str) and text.strip():
                clean_t = text.strip()
                if clean_t in (chunk.get("sentence_ids") or []) or re.match(r"^sent_[0-9a-f]+$", clean_t):
                    continue
                texts.append(clean_t)
        if texts:
            return texts

    doc_id = chunk.get("document_id")
    sids = [
        s for s in (chunk.get("sentence_ids") or chunk.get("sentences") or [])
        if isinstance(s, str) and re.match(r"^sent_[0-9a-f]+$", s.strip())
    ]
    if doc_id and sids:
        ledger = _load_document_sentence_ledger(doc_id)
        if ledger and all(sid in ledger for sid in sids):
            return [ledger[sid] for sid in sids]

    return segment_sentences(passage_text)


def _resolve_split(chunk: Dict[str, Any], split_name: Optional[str]) -> str:
    source_split = chunk.get("split")
    if split_name and source_split and str(source_split) != split_name:
        raise ValueError(
            f"Chunk split {source_split!r} does not match requested split {split_name!r}"
        )
    resolved = split_name or source_split or "train"
    if resolved not in ("train", "dev", "test"):
        raise ValueError(f"Unsupported data split: {resolved!r}")
    return str(resolved)


def _is_mock_provider(provider: Any) -> bool:
    return (
        "mock" in str(getattr(provider, "family", "")).lower()
        or "MockLLMProvider" in type(provider).__name__
        or hasattr(provider, "_mock_return_value")
        or hasattr(provider, "_mock_side_effect")
    )


def _incomplete_response_marker(exc: IncompleteResponseError) -> str:
    """Persist completion status and token counts without partial response text."""
    return f"[INCOMPLETE_RESPONSE] {exc}"


def make_checkpoint_key(
    source_passage_id: str,
    intervention_type: str,
    generator_family: str,
    model_name: str,
) -> str:
    """Creates a canonical checkpoint lookup key."""
    return f"{source_passage_id}_{intervention_type}_{generator_family}_{model_name}"


def validate_counterfactual_record(record: Dict[str, Any]) -> bool:
    """Validates that a counterfactual record conforms to schema requirements."""
    required_fields = [
        "record_id",
        "source_passage_id",
        "source_document_id",
        "split",
        "label_type",
        "label_id",
        "intervention_type",
        "generator_family",
        "model_name",
        "approx_tokens",
        "sentence_count",
        "text",
        "sentences",
    ]
    for field in required_fields:
        if field not in record:
            raise ValueError(f"Record missing required field: '{field}'")

    if record["label_type"] not in ("H", "P", "G"):
        raise ValueError(f"Invalid label_type: {record['label_type']}")

    if record["label_id"] not in (0, 1, 2):
        raise ValueError(f"Invalid label_id: {record['label_id']}")

    if record["split"] not in ("train", "dev", "test"):
        raise ValueError(f"Invalid split: {record['split']}")

    if not isinstance(record["sentences"], list):
        raise ValueError("Record 'sentences' must be a list.")

    for s in record["sentences"]:
        for sf in ("sentence_id", "ordinal", "text", "approx_tokens", "label_id"):
            if sf not in s:
                raise ValueError(f"Sentence missing required field: '{sf}'")

    schema_file = Path(__file__).parent / "schemas" / "counterfactual_record.schema.json"
    if schema_file.exists():
        global _COUNTERFACTUAL_VALIDATOR
        if _COUNTERFACTUAL_VALIDATOR is None:
            from jsonschema.validators import validator_for

            with schema_file.open("r", encoding="utf-8") as stream:
                schema = json.load(stream)
            validator_class = validator_for(schema)
            _COUNTERFACTUAL_VALIDATOR = validator_class(schema)
        _COUNTERFACTUAL_VALIDATOR.validate(record)

    return True


class CounterfactualEngine:
    """Batch orchestrator for generating Polish (P) and Generation (G) datasets with checkpointing."""

    def __init__(
        self,
        router: Optional[ModelRouter] = None,
        skeleton_extractor: Optional[SemanticSkeletonExtractor] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        quarantine_path: Optional[Union[str, Path]] = None,
        quality_gate: Optional[Any] = None,
        skeleton_cache: Optional[ClaimSkeletonCache] = None,
        reuse_any_cached_skeleton: bool = False,
    ):
        self.router = router or ModelRouter()
        self.skeleton_extractor = skeleton_extractor or SemanticSkeletonExtractor()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("data/counterfactual/checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_path = Path(quarantine_path) if quarantine_path else None
        self.quality_gate = quality_gate or StratifiedQualityGate()
        self.skeleton_cache = skeleton_cache
        self.reuse_any_cached_skeleton = bool(reuse_any_cached_skeleton)
        self._quarantine_lock = threading.Lock()
        self._commit_lock = threading.Lock()

    def _extract_single_window_claims(
        self,
        *,
        window_sentences: List[str],
        window_text: str,
        window_entities: List[str],
        window_numbers: List[str],
        extractor_model_name: str,
        extractor_provider: Any,
        max_retries: int,
        max_tokens: int,
        raw_outputs: List[str],
        failure_reasons: List[str],
    ) -> tuple[List[Dict[str, Any]], str, int]:
        """Extract and validate structured claims for one contiguous sentence window."""
        claim_sys_prompt, base_claim_user_prompt, prompt_hash = build_claim_extraction_prompt(
            source_sentences=window_sentences,
            key_entities=window_entities,
            numeric_constraints=window_numbers,
        )
        validation_error = ""
        for claim_attempt in range(max_retries + 1):
            claim_user_prompt = base_claim_user_prompt
            if claim_attempt:
                claim_user_prompt += "\n\n" + _claim_retry_instruction(validation_error)
                prompt_hash = compute_prompt_hash(claim_sys_prompt, claim_user_prompt)
            claim_request = {
                "system_prompt": claim_sys_prompt,
                "user_prompt": claim_user_prompt,
                "temperature": 0.0,
                "max_tokens": min(max(1024, max_tokens * 2), 4096),
            }
            if extractor_provider.family in ("openai", "gemini"):
                claim_request["response_format"] = CLAIM_EXTRACTION_RESPONSE_FORMAT
            try:
                claim_output = extractor_provider.generate(**claim_request)
            except IncompleteResponseError as exc:
                raw_outputs.append(_incomplete_response_marker(exc))
                validation_error = str(exc)
                failure_reasons.append(f"claim_extraction_incomplete_response: {exc}")
                if claim_attempt >= max_retries:
                    raise
                continue
            raw_outputs.append(claim_output)
            try:
                claims = parse_structured_claims(
                    raw_text=claim_output,
                    source_sentences=window_sentences,
                    source_text=window_text,
                    key_entities=window_entities,
                    numeric_constraints=window_numbers,
                )
                return claims, prompt_hash, claim_attempt
            except ValueError as exc:
                validation_error = str(exc)
                failure_reasons.append(f"structured_claim_extraction_failed: {exc}")
                logger.warning(
                    "Claim parse failed for %s on attempt %d: %s",
                    extractor_model_name,
                    claim_attempt + 1,
                    exc,
                )
                if claim_attempt >= max_retries:
                    raise
        raise ValueError("Claim extraction exhausted without a validated result")

    def _extract_validated_claim_skeleton(
        self,
        chunk: Dict[str, Any],
        skeleton: Dict[str, Any],
        extractor_model_name: str,
        extractor_provider: Any,
        max_retries: int,
        max_tokens: int,
        raw_outputs: List[str],
        failure_reasons: List[str],
    ) -> Dict[str, Any]:
        """Return a source-validated skeleton and retain extraction provenance."""
        text = chunk.get("text", "")
        source_sentences = _source_sentence_texts(chunk)
        prompt_hash: Optional[str] = skeleton.get("claim_extraction_prompt_hash")
        retry_count = int(skeleton.get("claim_extraction_retry_attempts", 0))

        if skeleton.get("core_claims"):
            claims = skeleton["core_claims"]
            recorded_extractor = skeleton.get("claim_extractor_model_name")
        elif _is_mock_provider(extractor_provider):
            claims = claims_from_mock_skeleton(skeleton)
            recorded_extractor = None
        elif len(source_sentences) < 5:
            claims, prompt_hash, attempts_used = self._extract_single_window_claims(
                window_sentences=source_sentences,
                window_text=text,
                window_entities=list(skeleton.get("key_entities", [])),
                window_numbers=list(skeleton.get("numeric_constraints", [])),
                extractor_model_name=extractor_model_name,
                extractor_provider=extractor_provider,
                max_retries=max_retries,
                max_tokens=max_tokens,
                raw_outputs=raw_outputs,
                failure_reasons=failure_reasons,
            )
            retry_count += attempts_used
            skeleton["claim_extraction_prompt_hash"] = prompt_hash
            recorded_extractor = extractor_model_name
        else:
            window_size = 3
            merged_claims: List[Dict[str, Any]] = []
            window_hashes: List[str] = []
            all_entities = list(skeleton.get("key_entities", []))
            for start_idx in range(0, len(source_sentences), window_size):
                win_sents = source_sentences[start_idx : start_idx + window_size]
                win_text = " ".join(win_sents)
                win_text_cf = win_text.casefold()
                win_entities = list(dict.fromkeys([
                    *[e for e in all_entities if e.casefold() in win_text_cf],
                    *self.skeleton_extractor.extract_entities(win_text),
                ]))
                win_numbers = extract_numeric_mentions(win_text)
                win_claims, win_hash, win_retries = self._extract_single_window_claims(
                    window_sentences=win_sents,
                    window_text=win_text,
                    window_entities=win_entities,
                    window_numbers=win_numbers,
                    extractor_model_name=extractor_model_name,
                    extractor_provider=extractor_provider,
                    max_retries=max_retries,
                    max_tokens=max_tokens,
                    raw_outputs=raw_outputs,
                    failure_reasons=failure_reasons,
                )
                retry_count += win_retries
                window_hashes.append(win_hash)
                for fact in win_claims:
                    shifted = dict(fact)
                    shifted["source_sentence_index"] = int(fact["source_sentence_index"]) + start_idx
                    merged_claims.append(shifted)

            for idx, fact in enumerate(merged_claims, start=1):
                fact["claim_id"] = f"fact_{idx:03d}"

            covered = {int(fact["source_sentence_index"]) for fact in merged_claims}
            missing_sentences = sorted(set(range(len(source_sentences))) - covered)
            if missing_sentences:
                raise ValueError(
                    f"Windowed claim extractor omitted source sentences {[i + 1 for i in missing_sentences]}"
                )
            leaks = compute_verbatim_leakage(
                human_text=text,
                assertions=[
                    atom
                    for fact in merged_claims
                    for atom in [
                        fact.get("subject", ""),
                        fact.get("relation_detail", ""),
                        fact.get("object", ""),
                        *(q["value"] for q in fact.get("qualifiers", []) if isinstance(q, dict) and q.get("value")),
                    ]
                    if atom
                ],
                whitelist_entities=[
                    *all_entities,
                    *(entity for fact in merged_claims for entity in fact.get("entities", [])),
                ],
                n=13,
            )
            if leaks:
                raise ValueError(f"Claim extractor copied source n-grams: {', '.join(sorted(set(leaks))[:3])}")

            claims = merged_claims
            prompt_hash = hashlib.sha256("|".join(window_hashes).encode("utf-8")).hexdigest()[:16]
            skeleton["claim_extraction_prompt_hash"] = prompt_hash
            recorded_extractor = extractor_model_name

        skeleton = dict(skeleton)
        skeleton["core_claims"] = claims
        skeleton["core_assertions"] = []
        skeleton["claim_extractor_version"] = CLAIM_EXTRACTOR_VERSION
        skeleton["semantic_representation_version"] = SEMANTIC_REPRESENTATION_VERSION
        skeleton["generation_prompt_version"] = GENERATION_PROMPT_VERSION
        skeleton["claim_extraction_prompt_hash"] = prompt_hash
        skeleton["claim_extraction_retry_attempts"] = retry_count
        skeleton["claim_extractor_model_name"] = recorded_extractor
        return skeleton

    def _get_claim_skeleton(
        self,
        chunk: Dict[str, Any],
        skeleton: Dict[str, Any],
        extractor_model_name: str,
        extractor_provider: Any,
        max_retries: int,
        max_tokens: int,
        raw_outputs: List[str],
        failure_reasons: List[str],
    ) -> Dict[str, Any]:
        def extract() -> Dict[str, Any]:
            return self._extract_validated_claim_skeleton(
                chunk=chunk,
                skeleton=skeleton,
                extractor_model_name=extractor_model_name,
                extractor_provider=extractor_provider,
                max_retries=max_retries,
                max_tokens=max_tokens,
                raw_outputs=raw_outputs,
                failure_reasons=failure_reasons,
            )

        if self.skeleton_cache is None or _is_mock_provider(extractor_provider):
            return extract()
        source_sha256 = hashlib.sha256(chunk.get("text", "").encode("utf-8")).hexdigest()
        chunk_id = (
            chunk.get("chunk_id")
            or chunk.get("passage_id")
            or chunk.get("source_passage_id", "")
        )
        if self.reuse_any_cached_skeleton:
            reused = self.skeleton_cache.get_any_extractor(
                chunk_id=chunk_id,
                source_sha256=source_sha256,
                semantic_version=SEMANTIC_REPRESENTATION_VERSION,
                prompt_version=CLAIM_EXTRACTION_PROMPT_VERSION,
            )
            if reused is not None:
                return reused
        return self.skeleton_cache.get_or_create(
            chunk_id=chunk_id,
            source_sha256=source_sha256,
            extractor_model=extractor_model_name,
            semantic_version=SEMANTIC_REPRESENTATION_VERSION,
            prompt_version=CLAIM_EXTRACTION_PROMPT_VERSION,
            factory=extract,
        )

    def _append_quarantine_record(self, path: Path, record: Dict[str, Any]) -> None:
        """Serialize append writes when multiple chunk workers fail together."""
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._quarantine_lock:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()

    def _get_checkpoint_path(self, split: str, task: str, model_name: str) -> Path:
        safe_model = model_name.replace("/", "_").replace(":", "_")
        task_name = task.lower()
        task_namespace = "g_independent" if task_name == "g" else task_name
        if task_namespace == "g_independent":
            task_namespace = (
                f"{task_namespace}_{SEMANTIC_REPRESENTATION_VERSION}_{GENERATION_PROMPT_VERSION}"
            )
        return self.checkpoint_dir / f"{split}_{task_namespace}_{safe_model}.jsonl"

    def _load_completed_keys(self, file_path: Path, reject_legacy_g: bool = False) -> Set[str]:
        completed = set()
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if not isinstance(rec, dict):
                        continue
                    p_id = (
                        rec.get("source_passage_id")
                        or rec.get("source_chunk_id")
                        or rec.get("chunk_id")
                    )
                    inv = rec.get("intervention_type")
                    mod = str(rec.get("model_name") or rec.get("generator_model") or "")
                    if reject_legacy_g and inv == "g_independent":
                        versions_match = (
                            rec.get("claim_extractor_version") == CLAIM_EXTRACTOR_VERSION
                            and rec.get("semantic_representation_version") == SEMANTIC_REPRESENTATION_VERSION
                            and rec.get("generation_prompt_version") == GENERATION_PROMPT_VERSION
                        )
                        if not versions_match:
                            raise ValueError(
                                f"{file_path} contains a stale G completion; start with a new output directory "
                                "so the fact-tuple representation is generated instead of being silently skipped."
                            )
                    family_keys = {
                        str(value)
                        for value in (rec.get("provider_family"), rec.get("generator_family"))
                        if value
                    }
                    if p_id and inv and mod:
                        for family_key in family_keys:
                            completed.add(f"{p_id}_{inv}_{family_key}_{mod}")
                            completed.add(f"{p_id}_{inv}_{family_key}_{mod.replace('/', '_')}")
        return completed

    def generate_polish_record(
        self,
        chunk: Dict[str, Any],
        model_name: str,
        level: str = "medium",
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        provider: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Generate one polished record through the same checked path used by batches."""
        record = self.generate_polish_record_with_retry(
            chunk,
            model_name=model_name,
            level=level,
            max_retries=0,
            temperature=temperature,
            max_tokens=max_tokens,
            provider=provider,
        )
        if record is None:
            raise RuntimeError(f"Polish generation failed quality checks for {chunk.get('chunk_id', '<unknown>')}")
        return record

    def generate_generation_record(
        self,
        chunk: Dict[str, Any],
        model_name: str,
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        provider: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Generate one independent record through the same checked path used by batches."""
        record = self.generate_generation_record_with_retry(
            chunk,
            model_name=model_name,
            max_retries=0,
            temperature=temperature,
            max_tokens=max_tokens,
            provider=provider,
        )
        if record is None:
            raise RuntimeError(f"Generation failed quality checks for {chunk.get('chunk_id', '<unknown>')}")
        return record

    def generate_polish_record_with_retry(
        self,
        chunk: Dict[str, Any],
        model_name: str,
        level: str = "light",
        max_retries: int = 1,
        quarantine_path: Optional[Union[str, Path]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        provider: Optional[Any] = None,
        split_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Generates a Polish record with in-flight retry bounded to at most 1 retry before quarantine."""
        clean_level = level.replace("p_", "")
        if clean_level not in ("light", "medium", "heavy"):
            raise ValueError(f"Unsupported polish level: {level!r}")
        provider = provider if provider is not None else self.router.get_provider(model_name)
        max_retries = max(0, min(1, int(max_retries)))
        text = chunk.get("text", "")
        doc_id = chunk.get("document_id") or chunk.get("source_document_id", "")
        chunk_id = chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id", "")
        split = _resolve_split(chunk, split_name)
        topic_cluster = chunk.get(
            "topic_cluster", "computer_science_and_information_technology"
        )
        thesis_title = chunk.get("thesis_title", "")
        effective_temp = temperature if temperature is not None else TIERED_TEMPERATURES.get(clean_level, 0.5)

        human_sentences = _source_sentence_texts(chunk)
        if not human_sentences:
            raise ValueError(f"Source passage {chunk_id!r} has no sentence units.")

        # Fail-closed check: if chunk has sentence_ids and clean_level is light, ensure 1:1 count match
        # Skip when chunk already provides explicit non-ID sentence strings aligned with text.
        raw_sentences = chunk.get("sentences")
        has_explicit_sentences = (
            isinstance(raw_sentences, list)
            and bool(raw_sentences)
            and any(
                isinstance(s, str) and s.strip() and not re.match(r"^sent_[0-9a-f]+$", s.strip())
                for s in raw_sentences
            )
        )
        known_sids = [
            s for s in (chunk.get("sentence_ids") or chunk.get("sentences") or [])
            if isinstance(s, str) and re.match(r"^sent_[0-9a-f]+$", s.strip())
        ]
        if clean_level == "light" and known_sids and not has_explicit_sentences and len(human_sentences) != len(known_sids):
            q_file = quarantine_path or getattr(self, "quarantine_path", None)
            if q_file:
                q_path = Path(q_file)
                q_path.parent.mkdir(parents=True, exist_ok=True)
                quarantine_record = {
                    "source_passage_id": chunk_id,
                    "source_chunk_id": chunk_id,
                    "source_document_id": doc_id,
                    "split": split,
                    "intervention_type": f"p_{clean_level}",
                    "generator_family": model_name,
                    "provider_family": provider.family,
                    "model_name": model_name,
                    "prompt_strategy": f"p_{clean_level}",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "retry_attempts": 0,
                    "quarantine_reason": [
                        f"sentence_id_count_mismatch: expected {len(known_sids)}, got {len(human_sentences)}"
                    ],
                    "error_code": "ERR_SENTENCE_ALIGNMENT_MISMATCH",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._append_quarantine_record(q_path, quarantine_record)
            return None

        expected_sents = len(human_sentences)
        required_entities = self.skeleton_extractor.extract_entities(text)
        required_numbers = self.skeleton_extractor.extract_numeric_constraints(text)

        sys_prompt, base_user_prompt, prompt_hash = build_polish_prompt(
            text=text,
            level=clean_level,
            topic_cluster=topic_cluster,
            thesis_title=thesis_title,
            sentences=human_sentences if clean_level == "light" else None,
        )

        attempts = 0
        raw_outputs: List[str] = []
        failure_reasons: List[str] = []

        is_mock = _is_mock_provider(provider)
        incomplete_response = False
        quality_gate_failed = False
        gate_res: Optional[Any] = None

        while attempts <= max_retries:
            current_user_prompt = base_user_prompt
            if attempts > 0:
                if clean_level == "light":
                    corrective_msg = (
                        f"\n\n[LƯU Ý HIỆU ĐÍNH LẦN {attempts}]: Kết quả trước vi phạm yêu cầu ({failure_reasons[-1]}). "
                        f"Bắt buộc chia đúng {expected_sents} câu có đánh số [Câu 1] đến [Câu {expected_sents}]."
                    )
                else:
                    corrective_msg = (
                        f"\n\n[LƯU Ý HIỆU ĐÍNH LẦN {attempts}]: Kết quả trước vi phạm yêu cầu ({failure_reasons[-1]}). "
                        "Hãy viết lại thành đoạn văn học thuật liền mạch (KHÔNG đánh số [Câu 1], [1]...), "
                        "bảo toàn đầy đủ thuật ngữ kỹ thuật, tên công nghệ và số liệu gốc."
                    )
                current_user_prompt = base_user_prompt + corrective_msg

            try:
                raw_out = provider.generate(
                    system_prompt=sys_prompt,
                    user_prompt=current_user_prompt,
                    temperature=effective_temp,
                    max_tokens=max_tokens,
                )
            except IncompleteResponseError as exc:
                attempts += 1
                raw_outputs.append(_incomplete_response_marker(exc))
                failure_reasons.append(str(exc))
                incomplete_response = True
                if attempts <= max_retries:
                    max_tokens = min(max_tokens * 2, 4096)
                continue
            raw_outputs.append(raw_out)
            attempts += 1

            # Validate output structure
            if clean_level == "light":
                parsed_sents, is_valid = parse_enumerated_sentences(raw_out, expected_count=expected_sents)
                if not is_valid:
                    failure_reasons.append(
                        f"sentence_count_mismatch: expected {expected_sents}, got {len(parsed_sents)}"
                    )
                    continue
                sentences_to_package = parsed_sents
            else:
                parsed_sents, is_valid = parse_enumerated_sentences(raw_out)
                if is_valid and parsed_sents:
                    sentences_to_package = parsed_sents
                else:
                    sentences_to_package = None

            # Validate against quality gates for real providers (mock providers with canned text skip semantic gate)
            if self.quality_gate is not None and not is_mock:
                eval_text = " ".join(sentences_to_package) if sentences_to_package else clean_llm_markdown(raw_out)
                gate_res = self.quality_gate.evaluate(
                    task=f"p_{clean_level}",
                    original_text=text,
                    generated_text=eval_text,
                    context={
                        "required_entities": required_entities,
                        "required_numeric_constraints": required_numbers,
                    },
                )
                if not gate_res.passed:
                    reason = ", ".join(getattr(gate_res, "failure_reasons", [])) or gate_res.message
                    failure_reasons.append(reason)
                    quality_gate_failed = True
                    continue

            # Output passed validation! Package and return record
            record_id = make_counterfactual_record_id(
                chunk_id, f"p_{clean_level}", provider.family, model_name
            )
            if sentences_to_package is not None:
                sentence_records = []
                for idx, s_text in enumerate(sentences_to_package):
                    s_id = f"{record_id}_sent_{idx:03d}"
                    sentence_records.append({
                        "sentence_id": s_id,
                        "ordinal": idx,
                        "text": s_text,
                        "approx_tokens": approx_tokens(s_text),
                        "label_id": 1,
                    })
                healed_text = " ".join(sentences_to_package)
                packaged = {
                    "text": healed_text,
                    "approx_tokens": approx_tokens(healed_text),
                    "sentence_count": len(sentence_records),
                    "sentences": sentence_records,
                }
            else:
                packaged = align_and_package_sentences(raw_out, record_id=record_id, label_id=1)

            rec = {
                "record_id": record_id,
                "source_passage_id": chunk_id,
                "source_chunk_id": chunk_id,
                "source_document_id": doc_id,
                "document_id": doc_id,
                "split": split,
                "topic_cluster": topic_cluster,
                "label_type": "P",
                "label": "ai_polished",
                "label_id": 1,
                "intervention_type": f"p_{clean_level}",
                "generator_family": "mock" if is_mock else model_name,
                "provider_family": provider.family,
                "model_name": model_name,
                "generator_model": model_name,
                "completion_status": "complete",
                "generation_parameters": {
                    "temperature": effective_temp,
                    "max_tokens": max_tokens,
                },
                "quality_metrics": getattr(gate_res, "metadata", None),
                "prompt_hash": prompt_hash,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "prompt_strategy": f"p_{clean_level}",
                "retry_attempts": attempts - 1,
                "approx_tokens": packaged["approx_tokens"],
                "sentence_count": packaged["sentence_count"],
                "text": packaged["text"],
                "sentences": packaged["sentences"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            return rec

        # All attempts failed -> route to quarantine ledger
        q_file = quarantine_path or getattr(self, "quarantine_path", None)
        if q_file:
            q_path = Path(q_file)
            q_path.parent.mkdir(parents=True, exist_ok=True)
            quarantine_record = {
                "source_passage_id": chunk_id,
                "chunk_id": chunk_id,
                "source_document_id": doc_id,
                "split": split,
                "intervention_type": f"p_{clean_level}",
                "generator_model": model_name,
                "provider_family": provider.family,
                "model_name": model_name,
                "prompt_hash": prompt_hash,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "prompt_strategy": f"p_{clean_level}",
                "retry_attempts": attempts - 1,
                "quarantine_reason": failure_reasons,
                "quality_metrics": getattr(gate_res, "metadata", None),
                "error_code": (
                    "ERR_GENERATION_INCOMPLETE_RESPONSE"
                    if incomplete_response
                    else (
                        "ERR_GENERATION_QUALITY_GATE_FAILURE"
                        if quality_gate_failed
                        else "ERR_SENTENCE_ALIGNMENT_MISMATCH"
                    )
                ),
                "completion_status": "incomplete" if incomplete_response else "rejected",
                "raw_outputs": raw_outputs,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_quarantine_record(q_path, quarantine_record)

        return None

    def generate_generation_record_with_retry(
        self,
        chunk: Dict[str, Any],
        model_name: str,
        max_retries: int = 1,
        quarantine_path: Optional[Union[str, Path]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        provider: Optional[Any] = None,
        split_name: Optional[str] = None,
        claim_extractor_model_name: Optional[str] = None,
        claim_extractor_provider: Optional[Any] = None,
        fallback_model_name: Optional[str] = None,
        fallback_provider: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Generates an Independent Generation (G) record with in-flight retry before quarantine."""
        provider = provider if provider is not None else self.router.get_provider(model_name)
        max_retries = max(0, min(1, int(max_retries)))
        text = chunk.get("text", "")
        doc_id = chunk.get("document_id") or chunk.get("source_document_id", "")
        chunk_id = chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id", "")
        split = _resolve_split(chunk, split_name)
        topic_cluster = chunk.get(
            "topic_cluster", "computer_science_and_information_technology"
        )
        effective_temp = temperature if temperature is not None else TIERED_TEMPERATURES.get("g_independent", 0.8)

        skeleton = self.skeleton_extractor.extract_skeleton(chunk)
        attempts = 0
        raw_outputs: List[str] = []
        failure_reasons: List[str] = []
        is_mock = _is_mock_provider(provider)
        incomplete_response = False

        claim_raw_outputs: List[str] = []
        claim_failure_reasons: List[str] = []
        primary_extractor_model = claim_extractor_model_name or model_name
        primary_extractor_provider = claim_extractor_provider or (
            provider
            if primary_extractor_model == model_name
            else self.router.get_provider(primary_extractor_model)
        )
        actual_extractor_provider = primary_extractor_provider
        actual_extractor_model: Optional[str] = primary_extractor_model
        fallback_from_model: Optional[str] = None
        fallback_reason: Optional[str] = None
        claim_extraction_prompt_hash: Optional[str] = None
        claim_attempt = 0
        try:
            try:
                skeleton = self._get_claim_skeleton(
                    chunk=chunk,
                    skeleton=skeleton,
                    extractor_model_name=primary_extractor_model,
                    extractor_provider=primary_extractor_provider,
                    max_retries=max_retries,
                    max_tokens=max_tokens,
                    raw_outputs=claim_raw_outputs,
                    failure_reasons=claim_failure_reasons,
                )
            except (ValueError, IncompleteResponseError, RuntimeError) as primary_exc:
                if isinstance(primary_exc, AuthenticationError):
                    raise
                if (
                    fallback_provider is None
                    or not fallback_model_name
                    or fallback_model_name == primary_extractor_model
                ):
                    raise
                fallback_from_model = primary_extractor_model
                fallback_reason = str(primary_exc)
                skeleton = self.skeleton_extractor.extract_skeleton(chunk)
                actual_extractor_model = fallback_model_name
                actual_extractor_provider = fallback_provider
                try:
                    skeleton = self._get_claim_skeleton(
                        chunk=chunk,
                        skeleton=skeleton,
                        extractor_model_name=fallback_model_name,
                        extractor_provider=fallback_provider,
                        max_retries=max_retries,
                        max_tokens=max_tokens,
                        raw_outputs=claim_raw_outputs,
                        failure_reasons=claim_failure_reasons,
                    )
                except (ValueError, IncompleteResponseError) as fallback_exc:
                    fb_label = (
                        f"GPT fallback ({fallback_model_name})"
                        if "gpt" in str(fallback_model_name).lower()
                        else f"Fallback ({fallback_model_name})"
                    )
                    claim_failure_reasons.append(
                        f"{fb_label} after {primary_extractor_model} also failed: {fallback_exc}"
                    )
                    raise
                skeleton["claim_extraction_fallback_from_model"] = fallback_from_model
                skeleton["claim_extraction_fallback_reason"] = fallback_reason

            raw_outputs.extend(claim_raw_outputs)
            claim_extraction_prompt_hash = skeleton.get("claim_extraction_prompt_hash")
            claim_attempt = max(0, len(claim_raw_outputs) - 1)
            actual_extractor_model = skeleton.get(
                "claim_extractor_model_name", actual_extractor_model
            )
            sys_prompt, base_user_prompt, prompt_hash = build_generation_prompt(skeleton)
        except (ValueError, IncompleteResponseError) as exc:
            if isinstance(exc, IncompleteResponseError):
                incomplete_response = True
            raw_outputs.extend(claim_raw_outputs)
            claim_attempt = max(0, len(claim_raw_outputs) - 1)
            claim_extraction_prompt_hash = (
                skeleton.get("claim_extraction_prompt_hash") or claim_extraction_prompt_hash
            )
            failure_reasons.extend(claim_failure_reasons)
            if not failure_reasons:
                failure_reasons.append(f"structured_claim_extraction_failed: {exc}")
            q_file = quarantine_path or getattr(self, "quarantine_path", None)
            if q_file:
                q_path = Path(q_file)
                q_path.parent.mkdir(parents=True, exist_ok=True)
                quarantine_record = {
                    "source_passage_id": chunk_id,
                    "chunk_id": chunk_id,
                    "source_document_id": doc_id,
                    "split": split,
                    "intervention_type": "g_independent",
                    "model_name": model_name,
                    "generator_model": model_name,
                    "provider_family": provider.family,
                    "claim_extractor_provider_family": getattr(
                        actual_extractor_provider,
                        "family",
                        None,
                    ),
                    "claim_extractor_model_name": actual_extractor_model,
                    "claim_extraction_fallback_from_model": fallback_from_model,
                    "claim_extraction_fallback_reason": fallback_reason,
                    "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "claim_extraction_prompt_version": CLAIM_EXTRACTION_PROMPT_VERSION,
                    "claim_extraction_prompt_hash": claim_extraction_prompt_hash,
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "prompt_strategy": "g_independent",
                    "retry_attempts": claim_attempt,
                    "quarantine_reason": failure_reasons,
                    "error_code": (
                        "ERR_GENERATION_INCOMPLETE_RESPONSE"
                        if isinstance(exc, IncompleteResponseError)
                        else "ERR_STRUCTURED_CLAIM_EXTRACTION_FAILURE"
                    ),
                    "completion_status": (
                        "incomplete" if isinstance(exc, IncompleteResponseError) else "rejected"
                    ),
                    "raw_outputs": raw_outputs,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._append_quarantine_record(q_path, quarantine_record)
            return None

        last_leaks: List[str] = []
        last_missing_claim_anchors: List[Dict[str, str]] = []
        last_unsupported_numeric_anchors: List[str] = []
        gate_res: Optional[Any] = None
        while attempts <= max_retries:
            current_user_prompt = base_user_prompt
            if attempts > 0:
                retry_instruction = build_generation_retry_instruction(
                    failure_reasons,
                    leaks=last_leaks,
                    missing_claim_anchors=last_missing_claim_anchors,
                    unsupported_numeric_anchors=last_unsupported_numeric_anchors,
                )
                corrective_msg = (
                    f"\n\n[LƯU Ý SINH ĐỘC LẬP LẦN {attempts}]: "
                    f"{retry_instruction}"
                )
                current_user_prompt = base_user_prompt + corrective_msg

            try:
                raw_out = provider.generate(
                    system_prompt=sys_prompt,
                    user_prompt=current_user_prompt,
                    temperature=effective_temp,
                    max_tokens=max_tokens,
                )
            except IncompleteResponseError as exc:
                attempts += 1
                incomplete_response = True
                raw_outputs.append(_incomplete_response_marker(exc))
                failure_reasons.append(str(exc))
                if attempts <= max_retries:
                    max_tokens = min(max_tokens * 2, 4096)
                continue
            raw_outputs.append(raw_out)
            attempts += 1

            record_id = make_counterfactual_record_id(
                chunk_id, "g_independent", provider.family, model_name
            )
            packaged = align_and_package_sentences(
                raw_out, record_id=record_id, label_id=2
            )
            canonical_text = packaged["text"]

            required_entities = list(dict.fromkeys([
                *(
                    entity for entity in skeleton.get("key_entities", [])
                    if isinstance(entity, str) and _is_technical_entity(entity)
                ),
                *(
                    entity
                    for claim in skeleton.get("core_claims", [])
                    if isinstance(claim, dict)
                    for entity in claim.get("entities", [])
                    if isinstance(entity, str) and _is_technical_entity(entity)
                ),
            ]))
            whitelist_entities = list(dict.fromkeys([
                *skeleton.get("key_entities", []),
                *required_entities,
                *(
                    entity
                    for claim in skeleton.get("core_claims", [])
                    if isinstance(claim, dict)
                    for entity in claim.get("entities", [])
                    if isinstance(entity, str) and entity.strip()
                ),
                *(
                    atom
                    for claim in skeleton.get("core_claims", [])
                    if isinstance(claim, dict)
                    for atom in [
                        claim.get("subject"),
                        claim.get("relation_detail"),
                        claim.get("object"),
                        *(
                            q.get("value")
                            for q in claim.get("qualifiers", [])
                            if isinstance(q, dict)
                        ),
                    ]
                    if isinstance(atom, str) and atom.strip()
                ),
            ]))
            required_numbers = list(dict.fromkeys([
                *skeleton.get("numeric_constraints", []),
                *(
                    number
                    for claim in skeleton.get("core_claims", [])
                    for number in claim.get("numeric_constraints", [])
                ),
            ]))

            leaks = compute_verbatim_leakage(
                human_text=text,
                assertions=[canonical_text],
                whitelist_entities=whitelist_entities,
                # Keep the approved 8-token copy-detection threshold unchanged.
                n=8,
            )
            last_leaks = leaks
            attempt_failed = bool(leaks)

            # Validate against quality gates for real providers
            if self.quality_gate is not None and not is_mock:
                gate_res = self.quality_gate.evaluate(
                    task="g_independent",
                    original_text=text,
                    generated_text=canonical_text,
                    context={
                        "required_entities": required_entities,
                        "required_numeric_constraints": required_numbers,
                        "core_claims": skeleton.get("core_claims", []),
                    },
                )
                if not gate_res.passed:
                    reason = ", ".join(getattr(gate_res, "failure_reasons", [])) or gate_res.message
                    failure_reasons.append(reason)
                    metadata = getattr(gate_res, "metadata", {}) or {}
                    last_missing_claim_anchors = metadata.get("missing_claim_anchors", [])
                    last_unsupported_numeric_anchors = metadata.get(
                        "unsupported_numeric_anchors", []
                    )
                    attempt_failed = True
            if leaks:
                failure_reasons.append("verbatim_ngram_leakage")
            if attempt_failed:
                continue

            rec = {
                "record_id": record_id,
                "source_passage_id": chunk_id,
                "source_chunk_id": chunk_id,
                "source_document_id": doc_id,
                "document_id": doc_id,
                "split": split,
                "topic_cluster": topic_cluster,
                "label_type": "G",
                "label": "ai_generated",
                "label_id": 2,
                "intervention_type": "g_independent",
                "generator_family": "mock" if is_mock else model_name,
                "provider_family": provider.family,
                "model_name": model_name,
                "generator_model": model_name,
                "completion_status": "complete",
                "generation_parameters": {
                    "temperature": effective_temp,
                    "max_tokens": max_tokens,
                },
                "quality_metrics": getattr(gate_res, "metadata", None),
                "prompt_hash": prompt_hash,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                "generation_prompt_version": GENERATION_PROMPT_VERSION,
                "claim_extraction_prompt_version": CLAIM_EXTRACTION_PROMPT_VERSION,
                "claim_extraction_prompt_hash": claim_extraction_prompt_hash,
                "claim_extractor_model_name": (
                    None if _is_mock_provider(actual_extractor_provider) else actual_extractor_model
                ),
                "claim_extractor_provider_family": getattr(
                    actual_extractor_provider,
                    "family",
                    None,
                ),
                "claim_extraction_retry_attempts": claim_attempt,
                "claim_extraction_fallback_from_model": skeleton.get(
                    "claim_extraction_fallback_from_model"
                ),
                "claim_extraction_fallback_reason": skeleton.get(
                    "claim_extraction_fallback_reason"
                ),
                "prompt_strategy": "g_independent",
                "retry_attempts": attempts - 1,
                "semantic_skeleton": skeleton,
                "approx_tokens": packaged["approx_tokens"],
                "sentence_count": packaged["sentence_count"],
                "text": packaged["text"],
                "sentences": packaged["sentences"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            return rec

        # Quarantined
        q_file = quarantine_path or getattr(self, "quarantine_path", None)
        if q_file:
            q_path = Path(q_file)
            q_path.parent.mkdir(parents=True, exist_ok=True)
            quarantine_record = {
                "source_passage_id": chunk_id,
                "chunk_id": chunk_id,
                "source_document_id": doc_id,
                "split": split,
                "intervention_type": "g_independent",
                "model_name": model_name,
                "generator_model": model_name,
                "provider_family": provider.family,
                "retry_attempts": attempts - 1,
                "quarantine_reason": failure_reasons,
                "error_code": (
                    "ERR_GENERATION_INCOMPLETE_RESPONSE"
                    if incomplete_response
                    else "ERR_GENERATION_QUALITY_GATE_FAILURE"
                ),
                "completion_status": "incomplete" if incomplete_response else "rejected",
                "quality_metrics": getattr(gate_res, "metadata", None),
                "prompt_hash": prompt_hash,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                "generation_prompt_version": GENERATION_PROMPT_VERSION,
                "claim_extraction_prompt_version": CLAIM_EXTRACTION_PROMPT_VERSION,
                "claim_extraction_prompt_hash": claim_extraction_prompt_hash,
                "claim_extractor_model_name": (
                    None if _is_mock_provider(actual_extractor_provider) else actual_extractor_model
                ),
                "claim_extractor_provider_family": getattr(
                    actual_extractor_provider,
                    "family",
                    None,
                ),
                "claim_extraction_fallback_from_model": skeleton.get(
                    "claim_extraction_fallback_from_model"
                ),
                "claim_extraction_fallback_reason": skeleton.get(
                    "claim_extraction_fallback_reason"
                ),
                "raw_outputs": raw_outputs,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_quarantine_record(q_path, quarantine_record)

        return None

    def generate_counterfactual(
        self,
        chunk: Dict[str, Any],
        intervention_type: str,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
        temperature: Optional[float] = None,
        max_retries: int = 1,
        quarantine_path: Optional[Union[str, Path]] = None,
        split_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Unified dispatch for counterfactual generation with in-flight retry."""
        target_model = model_name or provider or "meta-llama/Llama-3.3-70B-Instruct"
        clean_inv = intervention_type.lower()
        if clean_inv.startswith("p_") or clean_inv in ("light", "medium", "heavy"):
            return self.generate_polish_record_with_retry(
                chunk=chunk,
                model_name=target_model,
                level=clean_inv,
                max_retries=max_retries,
                quarantine_path=quarantine_path,
                temperature=temperature,
                split_name=split_name,
            )
        elif clean_inv in ("g_independent", "g"):
            return self.generate_generation_record_with_retry(
                chunk=chunk,
                model_name=target_model,
                max_retries=max_retries,
                quarantine_path=quarantine_path,
                temperature=temperature,
                split_name=split_name,
            )
        else:
            raise ValueError(f"Unknown intervention type: {intervention_type}")

    def run_batch_generation(
        self,
        chunks: Union[List[Dict[str, Any]], Callable[[], Iterable[Dict[str, Any]]]],
        model_name: str,
        tasks: Optional[List[str]] = None,
        split_name: str = "train",
        output_path: Optional[Union[str, Path]] = None,
        max_samples: Optional[int] = None,
        temperature: Optional[float] = None,
        quarantine_path: Optional[Union[str, Path]] = None,
        rpm_limit: Optional[int] = None,
        provider: Optional[Any] = None,
        retain_results: bool = True,
        max_workers: int = 1,
        claim_extractor_model_by_chunk: Optional[Dict[tuple[str, str], str]] = None,
        claim_extractor_providers: Optional[Dict[str, Any]] = None,
        fallback_model_name: Optional[str] = None,
        fallback_provider: Optional[Any] = None,
        fallback_claim_extractor_by_chunk: Optional[Dict[tuple[str, str], str]] = None,
    ) -> Union[List[Dict[str, Any]], int]:
        """Generate assigned tasks with bounded I/O concurrency and resumable commits."""
        if tasks is None:
            tasks = ["p_light", "p_medium", "p_heavy", "g_independent"]
        if max_samples is not None and max_samples < 0:
            raise ValueError("max_samples must be non-negative")
        if max_workers < 1 or max_workers > 32:
            raise ValueError("max_workers must be between 1 and 32")
        if not tasks:
            return [] if retain_results else 0
        if callable(chunks):
            chunk_factory = chunks
        else:
            if len(tasks) > 1 and iter(chunks) is chunks:
                raise ValueError("Multiple tasks require a re-iterable chunk collection or a chunk factory")
            chunk_factory = lambda: iter(chunks)

        results: List[Dict[str, Any]] = []
        generated_count = 0
        out_f = Path(output_path) if output_path else None
        if out_f:
            out_f.parent.mkdir(parents=True, exist_ok=True)

        q_path = Path(quarantine_path) if quarantine_path else self.quarantine_path

        provider = (
            provider
            if provider is not None
            else self.router.get_provider(model_name, rpm_limit=rpm_limit)
        )
        provider_family = provider.family

        requested_g = any(task.lower() in ("g", "g_independent") for task in tasks)
        global_completed = (
            self._load_completed_keys(out_f, reject_legacy_g=requested_g)
            if out_f
            else set()
        )
        canonical_file = open(out_f, "a", encoding="utf-8") if out_f else None

        try:
            for task in tasks:
                clean_task = task.lower()
                canonical_inv = clean_task
                if clean_task in ("light", "medium", "heavy"):
                    canonical_inv = f"p_{clean_task}"
                elif clean_task == "g":
                    canonical_inv = "g_independent"
                if canonical_inv not in ("p_light", "p_medium", "p_heavy", "g_independent"):
                    raise ValueError(f"Unknown counterfactual task: {task}")

                ckpt_path = self._get_checkpoint_path(split_name, clean_task, model_name)
                task_completed = self._load_completed_keys(
                    ckpt_path,
                    reject_legacy_g=canonical_inv == "g_independent",
                )
                all_completed = global_completed | task_completed

                def generate_one(chunk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                    if clean_task.startswith("p_") or clean_task in ("light", "medium", "heavy"):
                        level = clean_task.replace("p_", "")
                        return self.generate_polish_record_with_retry(
                            chunk,
                            model_name=model_name,
                            level=level,
                            temperature=temperature,
                            quarantine_path=q_path,
                            provider=provider,
                            split_name=split_name,
                        )
                    chunk_id = str(
                        chunk.get("chunk_id")
                        or chunk.get("passage_id")
                        or chunk.get("source_passage_id", "")
                    )
                    extractor_model = (claim_extractor_model_by_chunk or {}).get(
                        (split_name, chunk_id), model_name
                    )
                    chunk_fallback_model = (fallback_claim_extractor_by_chunk or {}).get(
                        (split_name, chunk_id), fallback_model_name
                    )
                    chunk_fallback_provider = (
                        (claim_extractor_providers or {}).get(chunk_fallback_model)
                        if chunk_fallback_model and chunk_fallback_model != extractor_model
                        else fallback_provider
                    )
                    if chunk_fallback_provider is None and chunk_fallback_model == model_name:
                        chunk_fallback_provider = provider
                    return self.generate_generation_record_with_retry(
                        chunk,
                        model_name=model_name,
                        temperature=temperature,
                        quarantine_path=q_path,
                        provider=provider,
                        split_name=split_name,
                        claim_extractor_model_name=extractor_model,
                        claim_extractor_provider=(claim_extractor_providers or {}).get(
                            extractor_model if extractor_model != model_name else ""
                        ),
                        fallback_model_name=chunk_fallback_model,
                        fallback_provider=chunk_fallback_provider,
                    )

                with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
                    chunk_iter = chunk_factory()
                    if max_samples is not None:
                        chunk_iter = islice(chunk_iter, max_samples)
                    iterator = iter(chunk_iter)
                    pending = {}
                    exhausted = False
                    worker_error = None
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        while pending or (not exhausted and worker_error is None):
                            while (
                                not exhausted
                                and worker_error is None
                                and len(pending) < max_workers
                            ):
                                try:
                                    chunk = next(iterator)
                                except StopIteration:
                                    exhausted = True
                                    break
                                chunk_id = (
                                    chunk.get("chunk_id")
                                    or chunk.get("passage_id")
                                    or chunk.get("source_passage_id", "")
                                )
                                canonical_key = make_checkpoint_key(
                                    chunk_id, canonical_inv, provider_family, model_name
                                )
                                canonical_key_alt = make_checkpoint_key(
                                    chunk_id,
                                    canonical_inv,
                                    provider_family,
                                    model_name.replace("/", "_"),
                                )
                                if canonical_key in all_completed or canonical_key_alt in all_completed:
                                    logger.debug(
                                        "Skipping completed chunk %s for %s on %s",
                                        chunk_id,
                                        canonical_inv,
                                        model_name,
                                    )
                                    continue
                                future = executor.submit(generate_one, chunk)
                                pending[future] = (chunk_id, canonical_key, canonical_key_alt)

                            if not pending:
                                continue
                            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                            for future in completed:
                                chunk_id, canonical_key, canonical_key_alt = pending.pop(future)
                                try:
                                    rec = future.result()
                                    if rec is None:
                                        logger.warning(
                                            "Chunk %s quarantined during %s generation on %s",
                                            chunk_id,
                                            canonical_inv,
                                            model_name,
                                        )
                                        continue

                                    validate_counterfactual_record(rec)
                                    line_str = json.dumps(rec, ensure_ascii=False) + "\n"
                                    with self._commit_lock:
                                        if canonical_file is not None:
                                            canonical_file.write(line_str)
                                            canonical_file.flush()
                                        ckpt_file.write(line_str)
                                        ckpt_file.flush()
                                    all_completed.add(canonical_key)
                                    all_completed.add(canonical_key_alt)
                                    global_completed.add(canonical_key)
                                    global_completed.add(canonical_key_alt)
                                    generated_count += 1
                                    if retain_results:
                                        results.append(rec)
                                except Exception as exc:
                                    worker_error = worker_error or exc
                                    exhausted = True
                    if worker_error is not None:
                        raise worker_error
        finally:
            if canonical_file is not None:
                canonical_file.close()
        return results if retain_results else generated_count


class BatchOrchestrator(CounterfactualEngine):
    """Subclass alias for batch orchestration of counterfactual transformations."""
    pass
