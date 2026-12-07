"""Structured proposition extraction for independent G generation."""

from __future__ import annotations

import difflib
import json
import re
from typing import Any

from .aligner import clean_llm_markdown
from .skeleton import compute_verbatim_leakage
from ..numeric_anchors import _NUMERIC_MENTION_RE, extract_numeric_mentions

CLAIM_EXTRACTOR_VERSION = "structured-claims-v7"
SEMANTIC_REPRESENTATION_VERSION = "fact-tuples-v1"
FACT_RELATIONS = frozenset({
    "is_a", "means", "abbreviation_of", "describes", "proposed_by", "proposed_in",
    "refers_to", "has_property", "has_part", "part_of", "contains", "connected_to",
    "collects", "shares", "communicates_with", "used_for", "limited_by", "occurs_in",
    "enables", "requires", "causes", "affects", "compared_with", "contrasts_with",
    "studied_by", "measured_by", "other",
})
_RELATION_ALIASES = {
    "uses": "used_for",
    "use": "used_for",
    "utilizes": "used_for",
    "applies": "used_for",
    "includes": "has_part",
    "include": "has_part",
    "consists_of": "has_part",
    "comprises": "has_part",
    "belongs_to": "part_of",
    "provides": "enables",
    "supports": "enables",
    "allows": "enables",
    "improves": "affects",
    "influences": "affects",
    "impacts": "affects",
    "leads_to": "causes",
    "results_in": "causes",
    "depends_on": "requires",
    "needs": "requires",
    "defined_as": "is_a",
    "relates_to": "refers_to",
    "mentions": "refers_to",
    "collected_from": "collects",
    "obtained_from": "collects",
    "derived_from": "part_of",
    "based_on": "requires",
    "built_on": "requires",
    "runs_on": "occurs_in",
    "implemented_in": "occurs_in",
    "stored_in": "contains",
    "transmitted_via": "communicates_with",
    "sends": "communicates_with",
    "receives": "collects",
    "performs": "used_for",
    "executes": "used_for",
    "generates": "causes",
    "produces": "causes",
    "creates": "causes",
    "reduces": "affects",
    "increases": "affects",
    "enhances": "affects",
    "manages": "affects",
    "controls": "limited_by",
    "protects": "enables",
    "prevents": "limited_by",
    "evaluates": "measured_by",
    "analyzes": "studied_by",
    "compares": "compared_with",
}
QUALIFIER_KINDS = frozenset({
    "time", "place", "condition", "manner", "purpose", "scope", "degree", "cause", "result", "other",
})
_MAX_COMPACT_FIELD_TOKENS = 12
_MAX_QUALIFIER_SPLIT_TOKENS = 7
def _parse_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = clean_llm_markdown(raw_text).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Claim extractor returned no JSON object")
        try:
            payload = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Claim extractor returned invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Claim extractor JSON root must be an object")
    return payload


def _normalized_surface(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())


def _contains_surface(container: str, value: str) -> bool:
    normalized_container = _normalized_surface(container)
    normalized_value = _normalized_surface(value)
    if not normalized_value:
        return False
    if f" {normalized_value} " in f" {normalized_container} ":
        return True
    compact_value = normalized_value.replace(" ", "")
    if len(compact_value) >= 5 and re.fullmatch(r"[a-z0-9\s]+", normalized_value):
        return compact_value in normalized_container.replace(" ", "")
    return False


def _contains_numeric_surface(container: str, value: str) -> bool:
    """Match a numeric surface in source while preserving its value and unit."""
    normalized_container = " ".join(container.casefold().split())
    normalized_value = " ".join(value.casefold().split())
    if not normalized_value:
        return False
    parts = [re.sub(r"(?<=\d)(?:\\\.|,)(?=\d)", r"[.,]", re.escape(part)) for part in normalized_value.split()]
    pattern = r"\s+".join(parts)
    return re.search(rf"(?<!\w){pattern}(?!\w)", normalized_container) is not None


def _has_explicit_negation(text: str) -> bool:
    return re.search(
        r"(?i)(?<!\w)(?:không|chưa|chẳng|chả|thiếu|thất bại|không thành công|"
        r"không hỗ trợ|không đạt|không thể|không được|không có|fail(?:ed|s|ure)?|"
        r"lack(?:s|ed)?|unable|unavailable|unsupported|cannot|can't|doesn't|isn't|"
        r"never|without|not|no)(?!\w)",
        text,
    ) is not None


def parse_structured_claims(
    raw_text: str,
    source_sentences: list[str],
    source_text: str,
    key_entities: list[str],
    numeric_constraints: list[str],
) -> list[dict[str, Any]]:
    """Parse source-grounded fact tuples for the independent G writer.

    The exact evidence span is used only for validation and is deliberately
    omitted from the returned tuple. Facts use short source-grounded atoms,
    typed qualifiers, a closed relation vocabulary, and exact numeric anchors.
    """
    payload = _parse_json_object(raw_text)
    raw_claims = payload.get("claims")
    if not source_sentences or any(not sentence.strip() for sentence in source_sentences):
        raise ValueError("Structured claim validation needs non-empty source sentences")
    if not isinstance(raw_claims, list) or not raw_claims:
        raise ValueError("Claim extractor must return a non-empty claims array")
    if len(raw_claims) > 48:
        raise ValueError("Claim extractor returned too many claims")

    allowed_entities = {
        _normalized_surface(entity): " ".join(entity.split())
        for entity in key_entities
        if isinstance(entity, str) and entity.strip()
    }
    seen_facts: set[str] = set()
    seen_ids: set[str] = set()
    covered_sentences: set[int] = set()
    covered_numbers: dict[int, set[str]] = {i: set() for i in range(len(source_sentences))}
    facts: list[dict[str, Any]] = []

    allowed_input_keys = {
        "claim_id", "source_sentence_index", "subject", "relation", "relation_detail",
        "object", "polarity", "qualifiers", "entities", "numeric_constraints", "evidence_span",
    }

    def source_field(
        value: Any,
        name: str,
        source_sentence: str,
        entity_surfaces: set[str],
        allow_long: bool = False,
    ) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Fact {name} must be a non-empty string")
        compact = " ".join(value.split())
        token_count = len(compact.split())
        if (
            token_count > _MAX_COMPACT_FIELD_TOKENS
            and _normalized_surface(compact) not in entity_surfaces
            and not allow_long
        ):
            raise ValueError(
                f"Fact {name} must be compact (found {token_count} tokens; "
                f"at most {_MAX_COMPACT_FIELD_TOKENS} tokens)"
            )
        for match in _NUMERIC_MENTION_RE.finditer(compact):
            number_text = " ".join(match.group(0).split())
            if not _contains_numeric_surface(source_sentence, number_text) and not _contains_numeric_surface(source_text, number_text):
                raise ValueError(
                    f"Fact {name} introduces numeric value {number_text!r} absent from its source sentence"
                )
        if not _contains_surface(source_sentence, compact) and not _contains_surface(source_text, compact) and _normalized_surface(compact) not in entity_surfaces:
            raise ValueError(f"Fact {name} is absent from its source sentence")
        return compact

    for index, item in enumerate(raw_claims):
        if not isinstance(item, dict):
            raise ValueError(f"Fact {index + 1} must be an object")
        unknown = set(item) - allowed_input_keys
        if unknown:
            raise ValueError(f"Fact {index + 1} contains unsupported fields: {', '.join(sorted(unknown))}")
        sentence_index = item.get("source_sentence_index")
        if isinstance(sentence_index, bool) or not isinstance(sentence_index, int):
            raise ValueError(f"Fact {index + 1} needs an integer source_sentence_index")
        if sentence_index < 0 or sentence_index >= len(source_sentences):
            raise ValueError(f"Fact {index + 1} references an unknown source sentence")
        source_sentence = source_sentences[sentence_index]

        claim_id = item.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ValueError(f"Fact {index + 1} needs a non-empty claim_id")
        claim_id = claim_id.strip()
        if claim_id in seen_ids:
            raise ValueError(f"Fact {index + 1} duplicates claim_id {claim_id!r}")
        seen_ids.add(claim_id)

        evidence_span = item.get("evidence_span")
        minimum_evidence_length = min(2, len(source_sentences[sentence_index].strip()))
        if not isinstance(evidence_span, str) or len(evidence_span.strip()) < minimum_evidence_length:
            raise ValueError(f"Fact {index + 1} needs an exact source evidence_span")
        evidence_span = " ".join(evidence_span.split())
        if not _contains_surface(source_sentence, evidence_span):
            if _contains_surface(source_text, evidence_span):
                for idx, sent in enumerate(source_sentences):
                    if _contains_surface(sent, evidence_span):
                        sentence_index = idx
                        source_sentence = sent
                        break

        relation = item.get("relation")
        if isinstance(relation, str):
            relation = _RELATION_ALIASES.get(relation.strip().lower(), relation.strip())
        if not isinstance(relation, str) or relation not in FACT_RELATIONS:
            raise ValueError(f"Fact {index + 1} has unsupported relation {relation!r}")
        relation_detail = item.get("relation_detail")
        if relation == "other":
            relation_detail = source_field(
                relation_detail, "relation_detail", source_sentence, set(allowed_entities)
            )
        elif relation_detail is not None:
            raise ValueError(f"Fact {index + 1} may include relation_detail only when relation is 'other'")

        polarity = str(item.get("polarity", "affirmed")).strip().lower()
        if polarity not in {"affirmed", "negated", "mixed"}:
            raise ValueError(f"Fact {index + 1} has unsupported polarity {polarity!r}")
        if polarity in {"negated", "mixed"} and not _has_explicit_negation(evidence_span):
            raise ValueError(f"Fact {index + 1} marks negation without an explicit source cue")

        raw_entities = item.get("entities")
        raw_numbers = item.get("numeric_constraints")
        raw_qualifiers = item.get("qualifiers")
        if not isinstance(raw_entities, list) or not isinstance(raw_numbers, list):
            raise ValueError(f"Fact {index + 1} entities and numeric_constraints must be arrays")
        if not isinstance(raw_qualifiers, list):
            raise ValueError(f"Fact {index + 1} qualifiers must be an array")

        entities = item.get("entities", [])
        canonical_entities: list[str] = []
        for entity in entities:
            if not isinstance(entity, str) or not entity.strip():
                raise ValueError(f"Fact {index + 1} contains an invalid entity")
            normalized = _normalized_surface(entity)
            canonical = allowed_entities.get(normalized)
            if not _contains_surface(source_sentence, entity) and not _contains_surface(source_text, entity):
                raise ValueError(f"Fact {index + 1} contains an entity absent from its source sentence")
            if canonical is None:
                canonical = " ".join(entity.split())
            if canonical not in canonical_entities:
                canonical_entities.append(canonical)

        entity_surfaces = set(allowed_entities) | {_normalized_surface(value) for value in canonical_entities}
        subject = source_field(item.get("subject"), "subject", source_sentence, entity_surfaces)
        object_value = source_field(item.get("object"), "object", source_sentence, entity_surfaces)

        qualifiers: list[dict[str, str]] = []
        for qualifier_index, qualifier in enumerate(raw_qualifiers):
            if not isinstance(qualifier, dict) or set(qualifier) != {"kind", "value"}:
                raise ValueError(f"Fact {index + 1} qualifier {qualifier_index + 1} must have kind and value")
            kind = qualifier.get("kind")
            if not isinstance(kind, str) or kind not in QUALIFIER_KINDS:
                raise ValueError(f"Fact {index + 1} has unsupported qualifier kind {kind!r}")
            value = source_field(
                qualifier.get("value"), f"qualifier {qualifier_index + 1} value", source_sentence,
                entity_surfaces, allow_long=True,
            )
            if (
                len(value.split()) > _MAX_QUALIFIER_SPLIT_TOKENS
                and _normalized_surface(value) not in entity_surfaces
            ):
                value_tokens = value.split()
                value_parts = [
                    " ".join(value_tokens[start:start + _MAX_QUALIFIER_SPLIT_TOKENS])
                    for start in range(0, len(value_tokens), _MAX_QUALIFIER_SPLIT_TOKENS)
                ]
            else:
                value_parts = [value]
            qualifiers.extend({"kind": kind, "value": part} for part in value_parts)

        canonical_numbers: list[str] = []
        numeric_texts = [subject, object_value, relation_detail or "", *(q["value"] for q in qualifiers)]
        for text in numeric_texts:
            for match in _NUMERIC_MENTION_RE.finditer(text):
                number_text = " ".join(match.group(0).split())
                if number_text not in canonical_numbers:
                    canonical_numbers.append(number_text)

        numbers = item.get("numeric_constraints", [])
        for number in numbers:
            if not isinstance(number, str):
                raise ValueError(f"Fact {index + 1} contains an invalid numeric constraint")
            number_text = " ".join(number.split())
            if not number_text or not any(ch.isdigit() for ch in number_text):
                continue
            if not _contains_numeric_surface(source_sentence, number_text) and not _contains_numeric_surface(source_text, number_text):
                raise ValueError(f"Fact {index + 1} contains a numeric constraint absent from its source sentence")
            if number_text not in canonical_numbers:
                canonical_numbers.append(number_text)

        covered_numbers[sentence_index].update(canonical_numbers)

        normalized_fact = {
            "source_sentence_index": sentence_index,
            "subject": subject,
            "relation": relation,
            "relation_detail": relation_detail,
            "object": object_value,
            "polarity": polarity,
            "qualifiers": qualifiers,
            "entities": canonical_entities,
            "numeric_constraints": canonical_numbers,
        }
        duplicate_key = json.dumps(normalized_fact, ensure_ascii=False, sort_keys=True)
        if duplicate_key in seen_facts:
            continue
        seen_facts.add(duplicate_key)
        covered_sentences.add(sentence_index)

        fact = {
            "claim_id": claim_id,
            "source_sentence_index": sentence_index,
            "subject": subject,
            "relation": relation,
            "object": object_value,
            "polarity": polarity,
            "qualifiers": qualifiers,
            "entities": canonical_entities,
            "numeric_constraints": canonical_numbers,
        }
        if relation_detail is not None:
            fact["relation_detail"] = relation_detail
        facts.append(fact)

    missing_sentences = sorted(set(range(len(source_sentences))) - covered_sentences)
    if missing_sentences:
        human_ordinals = [index + 1 for index in missing_sentences]
        raise ValueError(f"Claim extractor omitted source sentences {human_ordinals}")
    for sentence_index, source_sentence in enumerate(source_sentences):
        cleaned_for_req = re.sub(r"\(\s*\d{1,2}\s*\)", " ", source_sentence)
        cleaned_for_req = re.sub(r"\b\d+\s*,\s*\d+(?:\s*,\s*\d+)*(?:\s*[,….]+\s*[A-Za-z])?", " ", cleaned_for_req)
        source_numbers = set(extract_numeric_mentions(cleaned_for_req))
        missing_numbers = source_numbers - covered_numbers[sentence_index]
        if missing_numbers:
            raise ValueError(
                f"Claim extractor omitted source numeric constraints from sentence {sentence_index + 1}: "
                f"{', '.join(sorted(missing_numbers))}"
            )

    leaks = compute_verbatim_leakage(
        source_text,
        [
            atom
            for fact in facts
            for atom in [
                fact["subject"],
                fact.get("relation_detail", ""),
                fact["object"],
                *(qualifier["value"] for qualifier in fact["qualifiers"]),
            ]
            if atom
        ],
        whitelist_entities=[*key_entities, *[entity for fact in facts for entity in fact["entities"]]],
        # Check each compact atom separately (strictly > _MAX_COMPACT_FIELD_TOKENS=12).
        n=13,
    )
    if leaks:
        raise ValueError(f"Claim extractor copied source n-grams: {', '.join(sorted(set(leaks))[:3])}")

    return facts


def claims_from_mock_skeleton(skeleton: dict[str, Any]) -> list[dict[str, Any]]:
    """Create explicitly non-training placeholders for offline mock runs."""
    entities = list(skeleton.get("key_entities", []))[:3]
    numbers = list(skeleton.get("numeric_constraints", []))
    return [{
        "claim_id": "mock_claim_001",
        "source_sentence_index": 0,
        "subject": "mock placeholder",
        "relation": "other",
        "relation_detail": "mock placeholder",
        "object": "mô phỏng không huấn luyện",
        "polarity": "affirmed",
        "qualifiers": [],
        "entities": entities,
        "numeric_constraints": numbers,
        "mock_placeholder": True,
    }]
