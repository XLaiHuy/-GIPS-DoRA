import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest

import src.counterfactual.prompts as prompts_module
import src.counterfactual.engine as engine_module
from scripts.run_counterfactual_gen import validate_existing_output
from src.counterfactual.claims import (
    CLAIM_EXTRACTOR_VERSION,
    SEMANTIC_REPRESENTATION_VERSION,
    claims_from_mock_skeleton,
    parse_structured_claims,
)
from src.counterfactual.engine import CounterfactualEngine
from src.counterfactual.providers.base import IncompleteResponseError
from src.counterfactual.router import ModelRouter
from src.counterfactual.prompts import (
    build_claim_extraction_prompt,
    build_generation_retry_instruction,
    GENERATION_PROMPT_VERSION,
    PROMPT_TEMPLATE_VERSION,
    build_generation_prompt,
)


SENTENCES = [
    "Mạng cảm biến không dây (WSN) thu thập dữ liệu trong môi trường khó tiếp cận.",
    "Hệ thống không hỗ trợ truyền dữ liệu thời gian thực trong điều kiện băng thông thấp.",
]


def _tuple(
    sentence_index=0,
    *,
    subject="WSN",
    relation="collects",
    obj="dữ liệu",
    polarity="affirmed",
    qualifiers=None,
    evidence=None,
    entities=None,
    numbers=None,
    **extra,
):
    return {
        "claim_id": f"fact_{sentence_index + 1}",
        "source_sentence_index": sentence_index,
        "subject": subject,
        "relation": relation,
        "relation_detail": None,
        "object": obj,
        "polarity": polarity,
        "qualifiers": qualifiers or [],
        "entities": entities or [],
        "numeric_constraints": numbers or [],
        "evidence_span": evidence or SENTENCES[sentence_index],
        **extra,
    }


def _payload(*facts):
    return json.dumps({"claims": list(facts)}, ensure_ascii=False)


def _parse(*facts, source_sentences=None, source_text=None, key_entities=None):
    source_sentences = source_sentences or SENTENCES[:len(facts)]
    return parse_structured_claims(
        raw_text=_payload(*facts),
        source_sentences=source_sentences,
        source_text=source_text or " ".join(source_sentences),
        key_entities=key_entities or ["WSN"],
        numeric_constraints=[],
    )


def test_parser_accepts_compact_source_grounded_fact_tuples_and_preserves_polarity():
    facts = _parse(
        _tuple(0, qualifiers=[{"kind": "place", "value": "môi trường khó tiếp cận"}]),
        _tuple(
            1,
            subject="Hệ thống",
            relation="other",
            obj="truyền dữ liệu thời gian thực",
            polarity="negated",
            qualifiers=[{"kind": "condition", "value": "băng thông thấp"}],
            relation_detail="hỗ trợ",
        ),
    )

    assert [(fact["subject"], fact["relation"], fact["object"]) for fact in facts] == [
        ("WSN", "collects", "dữ liệu"),
        ("Hệ thống", "other", "truyền dữ liệu thời gian thực"),
    ]
    assert facts[1]["polarity"] == "negated"
    assert facts[1]["qualifiers"] == [{"kind": "condition", "value": "băng thông thấp"}]
    assert all("evidence_span" not in fact and "claim" not in fact for fact in facts)


def test_parser_accepts_source_year_even_when_skeleton_regex_missed_it():
    source = "IoT do Kevin Ashton giới thiệu năm 1999."
    fact = _tuple(
        subject="IoT",
        relation="proposed_by",
        obj="Kevin Ashton",
        qualifiers=[{"kind": "time", "value": "1999"}],
        evidence=source,
        entities=["IoT", "Kevin Ashton"],
        numbers=["1999"],
    )
    parsed = _parse(fact, source_sentences=[source], source_text=source, key_entities=[])

    assert parsed[0]["numeric_constraints"] == ["1999"]


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"relation": "invented_relation"}, "relation"),
        ({"qualifiers": [{"kind": "invented_kind", "value": "môi trường khó tiếp cận"}]}, "qualifier"),
        ({"qualifiers": [{"kind": "place", "value": "môi trường bí mật"}]}, "absent from its source"),
        ({"numeric_constraints": ["1988"]}, "numeric constraint"),
        ({"object": "dữ liệu 1988"}, "numeric value"),
        ({"object": "các nội dung kỹ thuật được truyền tải qua hệ thống liên kết"}, "compact"),
    ],
)
def test_parser_rejects_unsupported_or_ungrounded_tuple_fields(updates, message):
    fact = _tuple()
    fact.update(updates)

    with pytest.raises(ValueError, match=message):
        _parse(fact)


def test_parser_rejects_legacy_prose_claims_and_requires_other_relation_detail():
    old_prose = {"source_sentence_index": 0, "claim": "WSN collects data", "evidence_span": SENTENCES[0]}
    with pytest.raises(ValueError, match="subject|claim"):
        _parse(old_prose)

    with pytest.raises(ValueError, match="relation_detail"):
        _parse(_tuple(relation="other"))


def test_parser_requires_each_source_sentence_to_have_a_fact():
    with pytest.raises(ValueError, match="omitted source sentences"):
        _parse(_tuple(0), source_sentences=SENTENCES, source_text=" ".join(SENTENCES))


def test_parser_splits_long_qualifiers_without_dropping_source_words():
    source = (
        "Trong môi trường có độ ẩm cao và nhiệt độ thay đổi liên tục, "
        "mạng cảm biến không dây (WSN) thu thập dữ liệu."
    )
    qualifier = "Trong môi trường có độ ẩm cao và nhiệt độ thay đổi liên tục"
    fact = _tuple(
        subject="WSN",
        obj="dữ liệu",
        qualifiers=[{"kind": "condition", "value": qualifier}],
        evidence=source,
    )

    parsed = _parse(fact, source_sentences=[source], source_text=source)

    values = [item["value"] for item in parsed[0]["qualifiers"]]
    assert " ".join(values) == qualifier
    assert all(len(value.split()) <= 7 for value in values)


def test_generation_prompt_serializes_only_fact_atoms_not_evidence_or_legacy_prose():
    skeleton = {
        "topic_cluster": "software_engineering",
        "key_entities": ["WSN"],
        "numeric_constraints": ["1999"],
        "target_tokens": 80,
        "target_sentences": 3,
        "core_claims": [
            {
                **_tuple(
                    subject="WSN",
                    relation="collects",
                    obj="dữ liệu",
                    qualifiers=[{"kind": "place", "value": "môi trường khó tiếp cận"}],
                    evidence="EVIDENCE_SENTINEL_MUST_NOT_REACH_G",
                ),
                "claim": "LEGACY_PROSE_SENTINEL_MUST_NOT_REACH_G",
            }
        ],
    }

    _, prompt, _ = build_generation_prompt(skeleton)

    assert '"subject": "WSN"' in prompt
    assert '"relation": "collects"' in prompt
    assert '"object": "dữ liệu"' in prompt
    assert '"kind": "place"' in prompt
    assert "EVIDENCE_SENTINEL_MUST_NOT_REACH_G" not in prompt
    assert "LEGACY_PROSE_SENTINEL_MUST_NOT_REACH_G" not in prompt
    assert "Mỗi fact là nội dung, không phải câu mẫu" in prompt
    assert "đổi cấu trúc câu" in prompt
    assert "không giữ nguyên cụm từ dài" in prompt


def test_generation_retry_instruction_targets_copy_and_similarity_failures():
    instruction = build_generation_retry_instruction(
        ["verbatim_overlap_detected, required_entity_missing"]
    )

    assert "đổi cấu trúc câu và cách nối ý" in instruction
    assert "tên riêng, thuật ngữ kỹ thuật, số liệu và đơn vị" in instruction
    assert "giữ đủ mọi fact, phủ định và điều kiện" in instruction.casefold()


def test_claim_extraction_prompt_requests_typed_fact_tuple_json():
    _, prompt, _ = build_claim_extraction_prompt(SENTENCES[:1], ["WSN"], [])

    assert '"subject"' in prompt
    assert '"relation"' in prompt
    assert '"qualifiers"' in prompt
    assert '"evidence_span"' in prompt
    assert '"claim":"mệnh đề diễn đạt lại"' not in prompt
    assert "relation_detail phải là null với mọi relation khác other" in prompt
    example = prompt.split("Trả về JSON đúng schema:\n", 1)[1].split(
        "\nsource_sentence_index", 1
    )[0]
    parsed_example = json.loads(example)["claims"][0]
    assert parsed_example["relation"] == "collects"
    assert parsed_example["relation_detail"] is None


def test_claim_extraction_uses_strict_schema_with_compact_fact_fields():
    response_format = getattr(prompts_module, "CLAIM_EXTRACTION_RESPONSE_FORMAT", None)

    assert response_format["type"] == "json_schema"
    definition = response_format["json_schema"]
    assert definition["strict"] is True
    item_schema = definition["schema"]["properties"]["claims"]["items"]
    for field in ("subject", "object"):
        assert "pattern" in item_schema["properties"][field]
    assert "pattern" in item_schema["properties"]["qualifiers"]["items"]["properties"]["value"]

    valid_payload = {
        "claims": [
            {
                "claim_id": "fact_001",
                "source_sentence_index": 0,
                "subject": "WSN",
                "relation": "collects",
                "relation_detail": None,
                "object": "dữ liệu",
                "polarity": "affirmed",
                "qualifiers": [],
                "entities": ["WSN"],
                "numeric_constraints": [],
                "evidence_span": SENTENCES[0],
            }
        ]
    }
    jsonschema.validate(valid_payload, definition["schema"])


def test_mock_path_emits_explicit_placeholder_fact_tuple():
    facts = claims_from_mock_skeleton({"key_entities": ["WSN"], "numeric_constraints": ["7"]})

    assert facts[0]["mock_placeholder"] is True
    assert {"subject", "relation", "object", "polarity", "qualifiers"} <= facts[0].keys()
    assert "claim" not in facts[0]


def test_mock_g_record_has_versioned_tuple_skeleton_without_evidence(tmp_path: Path, monkeypatch):
    leakage_arguments = {}
    monkeypatch.setattr(
        engine_module,
        "compute_verbatim_leakage",
        lambda **kwargs: leakage_arguments.update(kwargs) or [],
    )
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
    )
    record = engine.generate_generation_record(
        {
            "chunk_id": "mock-fact-1",
            "document_id": "mock-doc-1",
            "text": "Mô phỏng một đoạn kỹ thuật để kiểm tra định dạng.",
            "split": "dev",
            "topic_cluster": "software_engineering",
        },
        model_name="mock-test-model",
    )
    skeleton = record["semantic_skeleton"]
    schema = json.loads(
        Path("src/counterfactual/schemas/semantic_skeleton.schema.json").read_text(encoding="utf-8")
    )

    assert record["semantic_representation_version"] == "fact-tuples-v1"
    assert record["claim_extractor_version"] == CLAIM_EXTRACTOR_VERSION
    assert record["generation_prompt_version"] == GENERATION_PROMPT_VERSION
    assert skeleton["claim_extractor_version"] == CLAIM_EXTRACTOR_VERSION
    assert all("evidence_span" not in fact for fact in skeleton["core_claims"])
    assert leakage_arguments["n"] == 8
    jsonschema.validate(skeleton, schema)


def test_g_checkpoint_path_uses_semantic_and_generation_prompt_versions(tmp_path: Path):
    engine = CounterfactualEngine(checkpoint_dir=tmp_path)

    path = engine._get_checkpoint_path("dev", "g_independent", "openai/gpt-6-luna")

    assert "fact-tuples-v1" in path.name
    assert GENERATION_PROMPT_VERSION in path.name


def _write_output_record(output_dir: Path, record: dict):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "counterfactual_records.jsonl").write_text(
        json.dumps(record) + "\n", encoding="utf-8"
    )


def _base_g_record():
    return {
        "record_id": "record-1",
        "generator_family": "openai",
        "provider_family": "openai",
        "model_name": "gpt-6-luna",
        "source_passage_id": "passage-1",
        "intervention_type": "g_independent",
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
    }


def test_cli_preflight_rejects_old_or_mixed_g_semantic_versions(tmp_path: Path):
    record = _base_g_record()
    _write_output_record(tmp_path, record)

    with pytest.raises(ValueError, match="semantic representation"):
        validate_existing_output(tmp_path, expect_mock=False, requested_tasks=["g_independent"])


def test_cli_preflight_accepts_current_g_semantic_versions(tmp_path: Path):
    record = _base_g_record()
    record["semantic_representation_version"] = SEMANTIC_REPRESENTATION_VERSION
    record["generation_prompt_version"] = GENERATION_PROMPT_VERSION
    _write_output_record(tmp_path, record)

    validate_existing_output(tmp_path, expect_mock=False, requested_tasks=["g_independent"])


def test_cli_preflight_allows_p_only_resume_with_legacy_g_record(tmp_path: Path):
    _write_output_record(tmp_path, _base_g_record())

    validate_existing_output(tmp_path, expect_mock=False, requested_tasks=["p_light"])


def test_engine_direct_resume_refuses_stale_g_completion(tmp_path: Path):
    output_path = tmp_path / "counterfactual_records.jsonl"
    stale = {
        "source_passage_id": "passage-old",
        "intervention_type": "g_independent",
        "provider_family": "mock",
        "generator_family": "mock-model",
        "model_name": "mock-model",
        "claim_extractor_version": "structured-claims-v6",
    }
    output_path.write_text(json.dumps(stale) + "\n", encoding="utf-8")
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
    )

    with pytest.raises(ValueError, match="stale G completion"):
        engine.run_batch_generation(
            chunks=[],
            model_name="mock-model",
            tasks=["g_independent"],
            split_name="dev",
            output_path=output_path,
        )


def test_g_quality_gate_rejects_output_after_packaging(monkeypatch, tmp_path: Path):
    source = SENTENCES[0]
    raw_output = (
        "Các thiết bị không dây ghi nhận dữ liệu tại những vị trí xa trung tâm "
        "để quan sát điều kiện môi trường khó tiếp cận."
    )
    packaged_output = source

    class Provider:
        family = "openai"

        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return "{}" if self.calls == 1 else raw_output

    class Gate:
        def __init__(self):
            self.generated_texts = []

        def evaluate(self, *, generated_text, **kwargs):
            self.generated_texts.append(generated_text)
            passed = generated_text != packaged_output
            return SimpleNamespace(
                passed=passed,
                failure_reasons=[] if passed else ["packaged_output_rejected"],
                message="Gate passed" if passed else "Gate failed",
            )

    provider = Provider()
    gate = Gate()
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=tmp_path / "quarantine.jsonl",
        quality_gate=gate,
    )
    fact = _tuple(0, evidence=source, entities=["WSN"])
    monkeypatch.setattr(
        engine_module,
        "build_claim_extraction_prompt",
        lambda **kwargs: ("claim system", "claim user", "claim-hash"),
    )
    monkeypatch.setattr(engine_module, "parse_structured_claims", lambda **kwargs: [fact])
    monkeypatch.setattr(
        engine_module,
        "align_and_package_sentences",
        lambda *args, **kwargs: {
            "text": packaged_output,
            "approx_tokens": len(packaged_output.split()),
            "sentence_count": 1,
            "sentences": [],
        },
    )
    monkeypatch.setattr(
        engine_module,
        "compute_verbatim_leakage",
        lambda *, assertions, **kwargs: ["packaged_output_leak"]
        if assertions == [packaged_output]
        else [],
    )

    record = engine.generate_generation_record_with_retry(
        {"chunk_id": "packaging-gate", "text": source, "split": "dev"},
        model_name="gpt-6-luna",
        max_retries=0,
        provider=provider,
        quarantine_path=tmp_path / "quarantine.jsonl",
    )

    assert record is None
    assert provider.calls == 2
    assert packaged_output in gate.generated_texts


def test_segment_sentences_label_dot_and_spaced_dots():
    from src.counterfactual.aligner import segment_sentences

    # 1. Label dot followed by capitalized word should split
    t1 = "Trong nghiên cứu [1], Home Gateway được thiết kế như Hình 1.4. Trong hình trên, luồng chính sẽ xử lý."
    s1 = segment_sentences(t1)
    assert len(s1) == 2
    assert s1[0] == "Trong nghiên cứu [1], Home Gateway được thiết kế như Hình 1.4."
    assert s1[1] == "Trong hình trên, luồng chính sẽ xử lý."

    # 2. Label dot followed by lowercase word should NOT split
    t2 = "Sơ đồ khối được thể hiện tại Hình 3.2. và Bảng 4.1. của tài liệu tham khảo."
    s2 = segment_sentences(t2)
    assert len(s2) == 1

    # 3. Spaced dots should not produce single-character dot sentences
    t3 = "Dữ liệu truy cập thông qua bên thứ ba như Facebook, Google,. . . Thông tin cá nhân của người dùng phong phú."
    s3 = segment_sentences(t3)
    assert len(s3) == 2
    assert not any(s.strip() in (".", "..", "...") for s in s3)


def test_record_persists_quality_metrics(tmp_path, monkeypatch):
    source = "Mạng cảm biến WSN bao gồm các nút cảm biến tiêu thụ năng lượng thấp."
    raw_output = "WSN là mạng gồm các nút cảm biến tiết kiệm năng lượng."

    class Provider:
        family = "openai"
        def __init__(self):
            self.calls = 0
        def generate(self, **kwargs):
            self.calls += 1
            return "{}" if self.calls == 1 else raw_output

    class Gate:
        def evaluate(self, **kwargs):
            return SimpleNamespace(
                passed=True,
                failure_reasons=[],
                message="Gate passed",
                metadata={
                    "surface_similarity": 0.82,
                    "length_ratio": 0.95,
                    "entity_preservation": 1.0,
                    "required_entity_coverage": 1.0,
                },
            )

    provider = Provider()
    gate = Gate()
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=tmp_path / "quarantine.jsonl",
        quality_gate=gate,
    )
    fact = _tuple(0, evidence=source, entities=["WSN"])
    monkeypatch.setattr(
        engine_module,
        "build_claim_extraction_prompt",
        lambda **kwargs: ("claim system", "claim user", "claim-hash"),
    )
    monkeypatch.setattr(engine_module, "parse_structured_claims", lambda **kwargs: [fact])
    monkeypatch.setattr(engine_module, "compute_verbatim_leakage", lambda **kwargs: [])

    record = engine.generate_generation_record_with_retry(
        {"chunk_id": "test-metric-chunk", "text": source, "split": "dev"},
        model_name="gpt-6-luna",
        max_retries=0,
        provider=provider,
        quarantine_path=tmp_path / "quarantine.jsonl",
    )

    assert record is not None
    assert "quality_metrics" in record
    assert record["quality_metrics"]["surface_similarity"] == 0.82
    assert record["quality_metrics"]["length_ratio"] == 0.95


def test_incomplete_provider_response_is_quarantined_for_generation(tmp_path, monkeypatch):
    source = "WSN thu thập dữ liệu."
    chunk = {"chunk_id": "qwen-truncated-g", "text": source, "split": "dev"}
    quarantine_file = tmp_path / "quarantine.jsonl"
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=quarantine_file,
    )
    skeleton = engine.skeleton_extractor.extract_skeleton(chunk)
    skeleton["core_claims"] = [
        _tuple(0, subject="WSN", relation="collects", obj="dữ liệu", evidence=source, entities=["WSN"])
    ]
    monkeypatch.setattr(engine.skeleton_extractor, "extract_skeleton", lambda _chunk: skeleton)
    monkeypatch.setattr(
        engine_module,
        "build_generation_prompt",
        lambda _skeleton: ("system", "user", "prompt-hash"),
    )
    monkeypatch.setattr(engine_module, "compute_verbatim_leakage", lambda **_kwargs: [])

    class IncompleteProvider:
        family = "wandb_qwen"

        def generate(self, **_kwargs):
            raise IncompleteResponseError(
                "Qwen/Qwen3.8-27B",
                "length",
                usage={"prompt_tokens": 120, "completion_tokens": 32},
            )

    record = engine.generate_generation_record_with_retry(
        chunk,
        model_name="Qwen/Qwen3.8-27B",
        max_retries=0,
        provider=IncompleteProvider(),
        quarantine_path=quarantine_file,
    )

    assert record is None
    quarantine = json.loads(quarantine_file.read_text(encoding="utf-8").splitlines()[0])
    assert quarantine["error_code"] == "ERR_GENERATION_INCOMPLETE_RESPONSE"
    assert "finish_reason=length" in str(quarantine["quarantine_reason"])
    assert "partial answer" not in json.dumps(quarantine)


def test_incomplete_claim_extraction_is_bounded_and_quarantined(tmp_path):
    source = "WSN thu thập dữ liệu."
    chunk = {"chunk_id": "qwen-truncated-claims", "text": source, "split": "dev"}
    quarantine_file = tmp_path / "quarantine.jsonl"
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=quarantine_file,
    )

    class IncompleteClaimProvider:
        family = "wandb_qwen"

        def __init__(self):
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            raise IncompleteResponseError(
                "Qwen/Qwen3.8-27B",
                "length",
                usage={"prompt_tokens": 120, "completion_tokens": 32},
            )

    provider = IncompleteClaimProvider()
    record = engine.generate_generation_record_with_retry(
        chunk,
        model_name="Qwen/Qwen3.8-27B",
        max_retries=1,
        provider=provider,
        quarantine_path=quarantine_file,
    )

    assert record is None
    assert provider.calls == 2
    quarantine = json.loads(quarantine_file.read_text(encoding="utf-8").splitlines()[0])
    assert quarantine["error_code"] == "ERR_GENERATION_INCOMPLETE_RESPONSE"
    assert "finish_reason=length" in str(quarantine["quarantine_reason"])
    assert "partial claims" not in json.dumps(quarantine)


def test_shared_g_chunks_reuse_cached_extractor_skeleton(tmp_path, monkeypatch):
    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    source = "WSN collects sensor readings."
    chunk = {"chunk_id": "shared-g-cache", "text": source, "split": "dev"}
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quality_gate=None,
        skeleton_cache=ClaimSkeletonCache(tmp_path / "claims.sqlite3"),
    )
    engine.quality_gate = None

    valid_claim = {
        "claim_id": "fact_1",
        "source_sentence_index": 0,
        "subject": "WSN",
        "relation": "collects",
        "object": "sensor readings",
        "polarity": "affirmed",
        "qualifiers": [],
        "entities": ["WSN"],
        "numeric_constraints": [],
    }
    monkeypatch.setattr(engine_module, "build_claim_extraction_prompt", lambda **_kwargs: ("claim-system", "claim-user", "claim-hash"))
    monkeypatch.setattr(engine_module, "parse_structured_claims", lambda **_kwargs: [valid_claim])
    monkeypatch.setattr(engine_module, "build_generation_prompt", lambda _skeleton: ("writer-system", "writer-user", "writer-hash"))
    monkeypatch.setattr(engine_module, "compute_verbatim_leakage", lambda **_kwargs: [])

    class ExtractorProvider:
        family = "openai"

        def __init__(self):
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            return "valid-claims"

    class WriterProvider:
        family = "wandb_inference"

        def generate(self, **_kwargs):
            return "Wireless sensors gather readings through the network."

    extractor = ExtractorProvider()
    records = []
    for writer_model in ("model-a", "model-b"):
        records.append(
            engine.generate_generation_record_with_retry(
                chunk,
                model_name=writer_model,
                provider=WriterProvider(),
                claim_extractor_model_name="gpt-6-luna",
                claim_extractor_provider=extractor,
            )
        )

    assert extractor.calls == 1
    assert [record["model_name"] for record in records] == ["model-a", "model-b"]
    assert [record["claim_extractor_model_name"] for record in records] == ["gpt-6-luna"] * 2


def test_g_claim_extraction_falls_back_once_with_provenance(tmp_path, monkeypatch):
    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    source = "WSN collects sensor readings."
    chunk = {"chunk_id": "fallback-g", "text": source, "split": "dev"}
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quality_gate=None,
        skeleton_cache=ClaimSkeletonCache(tmp_path / "claims.sqlite3"),
    )
    engine.quality_gate = None
    valid_claim = {
        "claim_id": "fact_1",
        "source_sentence_index": 0,
        "subject": "WSN",
        "relation": "collects",
        "object": "sensor readings",
        "polarity": "affirmed",
        "qualifiers": [],
        "entities": ["WSN"],
        "numeric_constraints": [],
    }
    monkeypatch.setattr(engine_module, "build_claim_extraction_prompt", lambda **_kwargs: ("claim-system", "claim-user", "claim-hash"))
    monkeypatch.setattr(
        engine_module,
        "parse_structured_claims",
        lambda raw_text, **_kwargs: (_ for _ in ()).throw(ValueError("invalid source tuple"))
        if raw_text == "invalid-claims"
        else [valid_claim],
    )
    monkeypatch.setattr(engine_module, "build_generation_prompt", lambda _skeleton: ("writer-system", "writer-user", "writer-hash"))
    monkeypatch.setattr(engine_module, "compute_verbatim_leakage", lambda **_kwargs: [])

    class ClaimProvider:
        family = "openai"

        def __init__(self, response):
            self.response = response
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            return self.response

    class WriterProvider:
        family = "wandb_inference"

        def generate(self, **_kwargs):
            return "Wireless sensors gather readings through the network."

    assigned_extractor = ClaimProvider("invalid-claims")
    fallback_extractor = ClaimProvider("valid-claims")
    record = engine.generate_generation_record_with_retry(
        chunk,
        model_name="llama-writer",
        provider=WriterProvider(),
        claim_extractor_model_name="llama-writer",
        claim_extractor_provider=assigned_extractor,
        fallback_model_name="gpt-6-luna",
        fallback_provider=fallback_extractor,
    )

    assert record["model_name"] == "llama-writer"
    assert record["claim_extractor_model_name"] == "gpt-6-luna"
    assert record["claim_extraction_fallback_from_model"] == "llama-writer"
    assert assigned_extractor.calls == 2
    assert fallback_extractor.calls == 1


def test_batch_generation_passes_shared_extractor_for_matched_models(tmp_path, monkeypatch):
    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    chunk = {
        "chunk_id": "batch-shared-g",
        "text": "WSN collects sensor readings.",
        "split": "dev",
    }
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=tmp_path / "quarantine.jsonl",
        skeleton_cache=ClaimSkeletonCache(tmp_path / "claims.sqlite3"),
    )
    engine.quality_gate = None
    valid_claim = {
        "claim_id": "fact_1",
        "source_sentence_index": 0,
        "subject": "WSN",
        "relation": "collects",
        "object": "sensor readings",
        "polarity": "affirmed",
        "qualifiers": [],
        "entities": ["WSN"],
        "numeric_constraints": [],
    }
    monkeypatch.setattr(engine_module, "build_claim_extraction_prompt", lambda **_kwargs: ("claim-system", "claim-user", "claim-hash"))
    monkeypatch.setattr(engine_module, "parse_structured_claims", lambda **_kwargs: [valid_claim])
    monkeypatch.setattr(engine_module, "build_generation_prompt", lambda _skeleton: ("writer-system", "writer-user", "writer-hash"))
    monkeypatch.setattr(engine_module, "compute_verbatim_leakage", lambda **_kwargs: [])

    class ExtractorProvider:
        family = "openai"

        def __init__(self):
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            return "valid-claims"

    class WriterProvider:
        family = "wandb_inference"

        def generate(self, **_kwargs):
            return "Wireless sensors gather readings through the network."

    extractor = ExtractorProvider()
    output_path = tmp_path / "records.jsonl"
    extractor_models = {("dev", "batch-shared-g"): "gpt-6-luna"}
    extractor_providers = {"gpt-6-luna": extractor}
    results = []
    for writer_model in ("writer-a", "writer-b"):
        results.extend(
            engine.run_batch_generation(
                chunks=[chunk],
                model_name=writer_model,
                tasks=["g_independent"],
                split_name="dev",
                output_path=output_path,
                provider=WriterProvider(),
                claim_extractor_model_by_chunk=extractor_models,
                claim_extractor_providers=extractor_providers,
                max_workers=1,
            )
        )

    assert extractor.calls == 1
    assert {record["model_name"] for record in results} == {"writer-a", "writer-b"}
    assert {record["claim_extractor_model_name"] for record in results} == {"gpt-6-luna"}


def test_g_claim_extraction_quarantines_when_primary_and_fallback_fail(tmp_path, monkeypatch):
    from src.counterfactual.skeleton_cache import ClaimSkeletonCache

    source = "WSN collects sensor readings."
    chunk = {"chunk_id": "fallback-g-fails", "text": source, "split": "dev"}
    quarantine_file = tmp_path / "quarantine.jsonl"
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        checkpoint_dir=tmp_path / "checkpoints",
        quarantine_path=quarantine_file,
        skeleton_cache=ClaimSkeletonCache(tmp_path / "claims.sqlite3"),
    )
    monkeypatch.setattr(engine_module, "build_claim_extraction_prompt", lambda **_kwargs: ("claim-system", "claim-user", "claim-hash"))
    monkeypatch.setattr(
        engine_module,
        "parse_structured_claims",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("source grounding failed")),
    )

    class ClaimProvider:
        family = "openai"

        def __init__(self):
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            return "invalid-claims"

    class WriterProvider:
        family = "wandb_inference"

        def __init__(self):
            self.calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            return "Wireless sensors gather readings through the network."

    primary = ClaimProvider()
    fallback = ClaimProvider()
    writer = WriterProvider()
    record = engine.generate_generation_record_with_retry(
        chunk,
        model_name="assigned-model",
        max_retries=0,
        provider=writer,
        claim_extractor_model_name="assigned-model",
        claim_extractor_provider=primary,
        fallback_model_name="gpt-6-luna",
        fallback_provider=fallback,
        quarantine_path=quarantine_file,
    )

    assert record is None
    assert primary.calls == 1
    assert fallback.calls == 1
    assert writer.calls == 0
    quarantine = json.loads(quarantine_file.read_text(encoding="utf-8").splitlines()[0])
    assert quarantine["error_code"] == "ERR_STRUCTURED_CLAIM_EXTRACTION_FAILURE"
    assert quarantine["claim_extractor_model_name"] == "gpt-6-luna"
    assert "GPT fallback" in str(quarantine["quarantine_reason"])


def test_p_light_quarantines_on_sentence_id_count_mismatch(tmp_path):
    # Chunk has 3 sentence IDs but text only has 1 sentence
    chunk = {
        "chunk_id": "chunk_mismatch_test",
        "text": "Chỉ có một câu duy nhất ở đây.",
        "sentence_ids": ["sent_001", "sent_002", "sent_003"],
        "sentences": ["sent_001", "sent_002", "sent_003"],
        "split": "dev",
    }
    q_file = tmp_path / "quarantine.jsonl"
    engine = CounterfactualEngine(
        router=ModelRouter(force_mock=True),
        quarantine_path=q_file,
    )
    res = engine.generate_polish_record_with_retry(
        chunk,
        model_name="mock-model",
        level="light",
        quarantine_path=q_file,
    )
    assert res is None
    assert q_file.exists()
    with open(q_file) as f:
        q_record = json.loads(f.readline())
        assert q_record["error_code"] == "ERR_SENTENCE_ALIGNMENT_MISMATCH"
        assert "sentence_id_count_mismatch" in q_record["quarantine_reason"][0]


