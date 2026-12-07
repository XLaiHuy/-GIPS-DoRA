import json

import pytest

from src.counterfactual.claims import parse_structured_claims
from src.counterfactual.engine import _claim_retry_instruction


SOURCE = "IoT do Kevin Ashton giới thiệu năm 1999."


def _payload(numeric_constraints: list[str], qualifier: str = "1999") -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": "fact_001",
                    "source_sentence_index": 0,
                    "subject": "IoT",
                    "relation": "proposed_by",
                    "object": "Kevin Ashton",
                    "evidence_span": SOURCE,
                    "polarity": "affirmed",
                    "qualifiers": [{"kind": "time", "value": qualifier}],
                    "entities": [],
                    "numeric_constraints": numeric_constraints,
                }
            ]
        },
        ensure_ascii=False,
    )


def test_accepts_source_year_even_when_skeleton_regex_did_not_extract_it():
    claims = parse_structured_claims(
        raw_text=_payload(["1999"]),
        source_sentences=[SOURCE],
        source_text=SOURCE,
        key_entities=[],
        numeric_constraints=[],
    )

    assert claims[0]["numeric_constraints"] == ["1999"]


def test_rejects_number_added_to_claim_even_if_numeric_list_omits_it():
    with pytest.raises(ValueError, match="introduces numeric value"):
        parse_structured_claims(
            raw_text=_payload([], qualifier="1988"),
            source_sentences=[SOURCE],
            source_text=SOURCE,
            key_entities=[],
            numeric_constraints=[],
        )


def test_rejects_numeric_constraint_not_present_in_source_sentence():
    with pytest.raises(ValueError, match="absent from its source sentence"):
        parse_structured_claims(
            raw_text=_payload(["1988"]),
            source_sentences=[SOURCE],
            source_text=SOURCE,
            key_entities=[],
            numeric_constraints=[],
        )


def test_claim_retry_instruction_targets_copying_failure():
    instruction = _claim_retry_instruction("Claim extractor copied source n-grams")

    assert "12 tiếng liên tiếp" in instruction
    assert "evidence_span" in instruction
    assert "số liệu" in instruction


def test_claim_retry_instruction_targets_overlong_tuple_field():
    instruction = _claim_retry_instruction("Fact qualifier 1 value must be compact (found 9 tokens)")

    assert "qualifier.value" in instruction
    assert "không quá 7 từ" in instruction
    assert "không bỏ điều kiện" in instruction


def test_claim_retry_instruction_targets_source_ungrounded_field():
    instruction = _claim_retry_instruction("Fact subject is absent from its source sentence")

    assert "subject, object, qualifier.value" in instruction
    assert "xuất hiện nguyên dạng" in instruction
    assert "Không dịch" in instruction


def test_allows_common_eight_syllable_technical_phrase_in_intermediate_claim():
    source = "Hiện nay thế giới đang chuyển đổi, bước vào cuộc cách mạng công nghiệp lần thứ 4."
    claims = parse_structured_claims(
        raw_text=json.dumps(
            {
                "claims": [
                    {
                        "claim_id": "fact_001",
                        "source_sentence_index": 0,
                        "subject": "thế giới",
                        "relation": "occurs_in",
                        "object": "cuộc cách mạng công nghiệp lần thứ 4",
                        "evidence_span": source,
                        "polarity": "affirmed",
                        "qualifiers": [{"kind": "time", "value": "Hiện nay"}],
                        "entities": ["cuộc cách mạng công nghiệp lần thứ 4"],
                        "numeric_constraints": ["4"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        source_sentences=[source],
        source_text=source,
        key_entities=[],
        numeric_constraints=[],
    )

    assert claims[0]["numeric_constraints"] == ["4"]
