"""Adversarial stress-test suite for Stage 2 counterfactual generation modules.

Conducted by Challenger 1 (Role: Stage 2 Engine Stress Tester).
Covers:
1. Enumerated sentence parsing & Vietnamese abbreviation boundary splitting.
2. Stratified Quality Gates, EntityPreservationScorer, and P-heavy relaxation vs trivial copy rejection.
3. Bounded retry (attempts <= 2) and structured quarantine sink ledger routing.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock
import pytest

from src.alignment.protocols import GateStatus, QualityGateResult
from src.alignment.quality_gates import StratifiedQualityGate
from src.alignment.similarity import CharNGramSimilarityScorer, EntityPreservationScorer
from src.counterfactual.aligner import (
    clean_llm_markdown,
    parse_enumerated_sentences,
    segment_sentences,
)
from src.counterfactual.engine import CounterfactualEngine
from src.counterfactual.router import ModelRouter


class TestEnumeratedSentenceParsingAdversarial:
    """Stress tests parse_enumerated_sentences against adversarial corrupted tags."""

    @pytest.mark.tier1
    @pytest.mark.parametrize("valid_tag_chunk,expected_count", [
        ("[Câu 1] Câu một.\n[Câu 2] Câu hai.", 2),
        ("[câu 1] Câu một viết thường.\n[câu 2] Câu hai viết thường.", 2),
        ("[CÂU 1] Câu một viết hoa.\n[CÂU 2] Câu hai viết hoa.", 2),
        ("[Câu 01] Câu một số 01.\n[Câu 02] Câu hai số 02.", 2),
        ("[Câu1] Câu dính liền số.\n[Câu2] Câu hai dính liền.", 2),
        ("[Câu 1] Câu một. [Câu 2] Câu hai trên cùng một dòng.", 2),
    ])
    def test_parse_valid_tag_variants(self, valid_tag_chunk, expected_count):
        parsed, is_valid = parse_enumerated_sentences(valid_tag_chunk, expected_count=expected_count)
        assert is_valid is True
        assert len(parsed) == expected_count

    @pytest.mark.tier2
    @pytest.mark.parametrize("corrupted_chunk,expected_count,expected_error_substr", [
        # Missing closing bracket
        ("[Câu 1 Câu một thiếu ngoặc đóng.\n[Câu 2 Câu hai.", 2, "mismatch"),
        # Missing opening bracket
        ("Câu 1] Câu một thiếu ngoặc mở.\nCâu 2] Câu hai.", 2, "mismatch"),
        # Round parentheses instead of brackets
        ("(Câu 1) Câu dùng ngoặc tròn.\n(Câu 2) Câu hai.", 2, "mismatch"),
        # Colon style without brackets
        ("Câu 1: Câu mở đầu.\nCâu 2: Câu tiếp theo.", 2, "mismatch"),
        # Colon inside bracket
        ("[Câu 1:] Câu có hai chấm.\n[Câu 2:] Câu hai.", 2, "mismatch"),
        # Out-of-order ordinals: [Câu 2] before [Câu 1]
        ("[Câu 2] Câu hai đảo lên trước.\n[Câu 1] Câu một tụt lại sau.", 2, "Ordinal sequence violation"),
        # Skipped ordinal: [Câu 1] then [Câu 3]
        ("[Câu 1] Câu một.\n[Câu 3] Câu ba bỏ qua câu hai.", 2, "Ordinal sequence violation"),
        # Zero-based indexing
        ("[Câu 0] Bắt đầu từ 0.\n[Câu 1] Câu một.", 2, "Ordinal sequence violation"),
        # Duplicate ordinal
        ("[Câu 1] Câu một.\n[Câu 1] Câu một lặp lại.\n[Câu 2] Câu hai.", 2, "Ordinal sequence violation"),
        # Non-integer ordinal
        ("[Câu A] Ký tự chữ cái.\n[Câu B] Ký tự B.", 2, "mismatch"),
        # Empty sentence body
        ("[Câu 1] Câu một chuẩn.\n[Câu 2]    \n[Câu 3] Câu ba chuẩn.", 3, "Empty sentence"),
        # Fewer sentences than expected
        ("[Câu 1] Câu một và hai bị gộp lại.", 2, "mismatch"),
        # Extra sentences than expected
        ("[Câu 1] Câu một.\n[Câu 2] Câu hai.\n[Câu 3] Câu ba ngoài ý muốn.", 2, "mismatch"),
    ])
    def test_corrupted_tag_attacks_rejected(self, corrupted_chunk, expected_count, expected_error_substr):
        # In non-strict mode, function returns (parsed, False)
        parsed, is_valid = parse_enumerated_sentences(corrupted_chunk, expected_count=expected_count, strict=False)
        assert is_valid is False

        # In strict mode, function must raise ValueError with diagnostic message
        with pytest.raises(ValueError) as excinfo:
            parse_enumerated_sentences(corrupted_chunk, expected_count=expected_count, strict=True)
        assert expected_error_substr.lower() in str(excinfo.value).lower()

    @pytest.mark.tier2
    def test_tag_embedded_inside_prose_detected(self):
        # LLM mentions [Câu 2] inside the text of sentence 1
        raw_text = (
            "[Câu 1] Theo lý thuyết nêu tại [Câu 2] thì mạng nơ-ron hoạt động ổn định.\n"
            "[Câu 2] Đây là câu thứ hai thực sự của văn bản."
        )
        parsed, is_valid = parse_enumerated_sentences(raw_text, expected_count=2, strict=False)
        # Because [Câu 2] appears prematurely, regex splits into 3 tokens and trips sequence check
        assert is_valid is False

    @pytest.mark.tier2
    def test_markdown_code_fences_and_preamble_chatter_stripped(self):
        raw_text = (
            "Dưới đây là kết quả hiệu đính câu theo định dạng yêu cầu:\n\n"
            "```markdown\n"
            "[Câu 1] Kiến trúc phần mềm phân tán cải thiện tính sẵn sàng của hệ thống.\n"
            "[Câu 2] Cơ sở dữ liệu phân tán sử dụng thuật toán Paxos để đồng thuận.\n"
            "```\n\n"
            "Hy vọng đoạn văn trên đáp ứng yêu cầu của bạn!"
        )
        parsed, is_valid = parse_enumerated_sentences(raw_text, expected_count=2, strict=True)
        assert is_valid is True
        assert len(parsed) == 2
        assert parsed[0] == "Kiến trúc phần mềm phân tán cải thiện tính sẵn sàng của hệ thống."
        assert parsed[1] == "Cơ sở dữ liệu phân tán sử dụng thuật toán Paxos để đồng thuận."


class TestVietnameseSentenceSplittingAbbreviationRobustness:
    """Stress tests segment_sentences against tricky Vietnamese academic abbreviations."""

    @pytest.mark.tier1
    @pytest.mark.parametrize("abbrev_label,sample_text", [
        ("PGS.TS.", "Theo nhận định của PGS.TS. Nguyễn Văn A thì mô hình hội tụ tốt. Thử nghiệm diễn ra thành công."),
        ("GS.TSKH.", "Báo cáo của GS.TSKH. Trần Văn B đã chỉ rõ các điểm nghẽn. Giải pháp đã được đề xuất."),
        ("ThS.BS.", "Chẩn đoán từ ThS.BS. Lê Hoàng C giúp định hướng can thiệp. Bệnh nhân hồi phục tốt."),
        ("CN.", "Kỹ sư CN. Đặng Văn D chịu trách nhiệm triển khai hệ thống. Tiến độ đạt 100%."),
        ("KS.", "Được thiết kế bởi KS. Phạm Văn E cùng các cộng sự. Bản vẽ đã được phê duyệt."),
        ("Hình 3.2.", "Kiến trúc tổng thể được biểu diễn tại Hình 3.2. của tài liệu thiết kế. Mời xem thêm phần phụ lục."),
        ("Bảng 4.1.", "Các tham số chi tiết được tổng kết tại Bảng 4.1. với đầy đủ thống kê. Phân tích hồi quy đạt R2 cao."),
        ("Ellipsis standard (...)", "Vấn đề vẫn còn tồn tại nhiều tranh cãi... Chúng tôi sẽ tiếp tục làm rõ trong công trình kế tiếp."),
        ("Ellipsis unicode (…)", "Vấn đề vẫn còn tồn tại nhiều tranh cãi… Chúng tôi sẽ tiếp tục làm rõ trong công trình kế tiếp."),
        ("TP.HCM.", "Hội nghị khoa học tổ chức tại TP.HCM. vào tháng 12 năm 2026. Nhiều học giả tham dự."),
        ("et al.", "Nghiên cứu của Wang et al. đã chỉ ra nhiều hạn chế thú vị. Nhóm tác giả đề xuất giải pháp mới."),
    ])
    def test_academic_abbreviations_do_not_cause_false_splits(self, abbrev_label, sample_text):
        sents = segment_sentences(sample_text)
        assert len(sents) == 2, f"Failed on abbreviation {abbrev_label}: got {len(sents)} sentences: {sents}"


class TestStratifiedQualityGatesAndEntityPreservation:
    """Stress tests StratifiedQualityGate, EntityPreservationScorer, and P-heavy relaxation."""

    @pytest.mark.tier1
    def test_entity_preservation_scorer_extraction(self):
        scorer = EntityPreservationScorer()
        text = (
            "Kiến trúc Transformer với ResNet-50 và cơ chế DoRA "
            "đạt độ chính xác 98.5% trên ImageNet-1K với learning rate 0.001 và batch size 1024."
        )
        entities = scorer.extract_entities(text)
        # Verify key technical terms and numeric constraints are extracted
        assert "Transformer" in entities
        assert "ResNet-50" in entities
        assert "DoRA" in entities
        assert "ImageNet-1K" in entities
        assert "0.001" in entities
        assert "1024" in entities

    @pytest.mark.tier2
    def test_valid_p_heavy_rewrite_passes_relaxed_threshold(self):
        gate = StratifiedQualityGate()
        source = (
            "Trong nghiên cứu này, chúng tôi triển khai kiến trúc DoRA kết hợp FlashAttention-2 trên Llama-3-8B. "
            "Hệ thống đạt tốc độ xử lý nhanh hơn 3.2 lần với độ chính xác Top-1 đạt 88.6% trên tập đánh giá VN-Academic. "
            "Mô hình hội tụ sau 15000 bước tối ưu với learning rate 0.0002 sử dụng thuật toán AdamW trên cụm 4 GPU A100-80GB. "
            "Hàm mất mát L_CE giảm từ 4.8 xuống 1.25 sau quá trình tinh chỉnh tham số."
        )
        # Deep syntactic rewrite that retains key technical terms and quantities
        valid_heavy = (
            "Nhóm tác giả đã tích hợp thành công kỹ thuật DoRA cùng module tăng tốc FlashAttention-2 vào nền tảng Llama-3-8B. "
            "Khi thực nghiệm trên tập chuẩn VN-Academic, độ chính xác Top-1 ghi nhận mức 88.6%, đồng thời cải thiện đáng kể "
            "hiệu năng xử lý lên gấp 3.2 lần. Quá trình huấn luyện trên hạ tầng 4 GPU A100-80GB thông qua giải thuật AdamW "
            "(learning rate 0.0002) giúp giá trị hàm mục tiêu L_CE giảm mạnh từ 4.8 về ngưỡng 1.25 sau 15000 bước lặp."
        )

        res = gate.evaluate("p_heavy", source, valid_heavy)
        assert res.passed is True
        assert res.status == GateStatus.PASSED
        # Verify similarity is within relaxed bounds [0.35, 0.85]
        assert 0.35 <= res.metadata["surface_similarity"] <= 0.85
        # Verify entity preservation is >= 0.70
        assert res.metadata["entity_preservation"] >= 0.70

    @pytest.mark.tier2
    def test_trivial_copy_rejected_for_p_heavy(self):
        gate = StratifiedQualityGate()
        source = (
            "Trong nghiên cứu này, chúng tôi triển khai kiến trúc DoRA kết hợp FlashAttention-2 trên Llama-3-8B. "
            "Hệ thống đạt tốc độ xử lý nhanh hơn 3.2 lần với độ chính xác Top-1 đạt 88.6% trên tập đánh giá VN-Academic. "
            "Mô hình hội tụ sau 15000 bước tối ưu với learning rate 0.0002 sử dụng thuật toán AdamW trên cụm 4 GPU A100-80GB."
        )
        # Trivial copy (only 1 word changed)
        trivial_copy = (
            "Trong nghiên cứu này, nhóm chúng tôi triển khai kiến trúc DoRA kết hợp FlashAttention-2 trên Llama-3-8B. "
            "Hệ thống đạt tốc độ xử lý nhanh hơn 3.2 lần với độ chính xác Top-1 đạt 88.6% trên tập đánh giá VN-Academic. "
            "Mô hình hội tụ sau 15000 bước tối ưu với learning rate 0.0002 sử dụng thuật toán AdamW trên cụm 4 GPU A100-80GB."
        )

        res = gate.evaluate("p_heavy", source, trivial_copy)
        assert res.passed is False
        assert res.status == GateStatus.QUARANTINED
        assert "surface_similarity_too_high_for_heavy" in res.metadata["failure_reasons"]
        assert res.metadata["surface_similarity"] > 0.85

    @pytest.mark.tier2
    def test_dropped_entities_rejected_for_p_heavy(self):
        gate = StratifiedQualityGate()
        source = (
            "Hệ thống sử dụng Transformer, ResNet-50 và DoRA với tốc độ 120ms trên A100-80GB và độ chính xác 98.5%."
        )
        # Rewritten without keeping technical entities
        dropped_entities = (
            "Hệ thống sử dụng các mô hình học sâu hiện đại giúp xử lý dữ liệu nhanh chóng và đạt hiệu quả tối ưu."
        )
        res = gate.evaluate("p_heavy", source, dropped_entities)
        assert res.passed is False
        assert "entity_preservation_below_threshold" in res.metadata["failure_reasons"]

    @pytest.mark.tier2
    def test_g_independent_rejects_verbatim_copy(self):
        gate = StratifiedQualityGate()
        source = "Kiến trúc phần mềm phân tán đóng vai trò quan trọng trong việc xây dựng hệ thống vi dịch vụ chịu lỗi cao."
        # Verbatim copy for independent generation must be quarantined
        res = gate.evaluate("g_independent", source, source)
        assert res.passed is False
        assert "verbatim_overlap_detected" in res.metadata["failure_reasons"]


class TestBoundedRetryAndQuarantineLedger:
    """Stress tests bounded retry (attempts <= 2) and structured quarantine records."""

    @pytest.mark.tier1
    def test_retry_strictly_bounded_to_max_1_before_quarantine(self, tmp_path):
        quarantine_file = tmp_path / "quarantine.jsonl"
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path, quarantine_path=quarantine_file)

        mock_provider = MagicMock()
        mock_provider.family = "mock"
        # Always return mismatched count (1 sentence instead of 2)
        mock_provider.generate.return_value = "[Câu 1] Chỉ có một câu duy nhất được sinh ra."
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_quarantine_001",
            "document_id": "doc_001",
            "text": "Câu một ban đầu. Câu hai ban đầu.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }

        rec = engine.generate_polish_record_with_retry(
            chunk,
            model_name="meta-llama/Llama-3.3-70B-Instruct",
            level="light",
            max_retries=1,
            quarantine_path=quarantine_file,
        )

        assert rec is None
        # Must have attempted exactly 1 initial + 1 retry = 2 attempts total
        assert mock_provider.generate.call_count == 2

        # Check quarantine ledger file
        assert quarantine_file.exists()
        lines = [json.loads(line) for line in quarantine_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        q_rec = lines[0]

        # Verify all 10 required schema fields
        required_fields = [
            "source_passage_id",
            "chunk_id",
            "source_document_id",
            "intervention_type",
            "model_name",
            "retry_attempts",
            "quarantine_reason",
            "error_code",
            "raw_outputs",
            "created_at",
        ]
        for field in required_fields:
            assert field in q_rec, f"Quarantine record missing field: {field}"

        assert q_rec["chunk_id"] == "chunk_quarantine_001"
        assert q_rec["retry_attempts"] == 1
        assert len(q_rec["raw_outputs"]) == 2
        assert q_rec["error_code"] == "ERR_SENTENCE_ALIGNMENT_MISMATCH"

    @pytest.mark.tier1
    def test_immediate_success_does_not_trigger_retry_or_quarantine(self, tmp_path):
        quarantine_file = tmp_path / "quarantine.jsonl"
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path, quarantine_path=quarantine_file)

        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.return_value = "[Câu 1] Câu một hoàn hảo.\n[Câu 2] Câu hai hoàn hảo."
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_success_001",
            "document_id": "doc_001",
            "text": "Câu một ban đầu. Câu hai ban đầu.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }

        rec = engine.generate_polish_record_with_retry(
            chunk,
            model_name="meta-llama/Llama-3.3-70B-Instruct",
            level="light",
            max_retries=1,
            quarantine_path=quarantine_file,
        )

        assert rec is not None
        assert mock_provider.generate.call_count == 1
        assert rec["retry_attempts"] == 0
        assert not quarantine_file.exists() or quarantine_file.stat().st_size == 0

    @pytest.mark.tier2
    def test_generation_bounded_retry_and_quarantine(self, tmp_path):
        quarantine_file = tmp_path / "quarantine_g.jsonl"
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path, quarantine_path=quarantine_file)

        # Custom provider to simulate real provider triggering quality gate
        class FailingGeneratorProvider:
            family = "anthropic"

            def __init__(self, output: str):
                self.output = output
                self.call_count = 0

            def generate(self, **kwargs):
                self.call_count += 1
                return self.output

        source_text = "Mô hình xử lý song song trên nhiều GPU giúp tăng tốc độ huấn luyện mạng nơ-ron học sâu."
        failing_provider = FailingGeneratorProvider(output=source_text)  # Verbatim copy causes G gate rejection
        router.get_provider = lambda m: failing_provider

        chunk = {
            "chunk_id": "chunk_g_001",
            "document_id": "doc_001",
            "text": source_text,
            "split": "train",
            "topic_cluster": "software_engineering",
            "core_claims": [
                {
                    "claim_id": "fact_001",
                    "source_sentence_index": 0,
                    "subject": "Mô hình xử lý song song",
                    "relation": "other",
                    "relation_detail": "tăng tốc độ",
                    "object": "huấn luyện mạng nơ-ron học sâu",
                    "polarity": "affirmed",
                    "qualifiers": [{"kind": "place", "value": "trên nhiều GPU"}],
                    "entities": ["GPU"],
                    "numeric_constraints": [],
                    "evidence_span": source_text,
                }
            ],
        }

        rec = engine.generate_generation_record_with_retry(
            chunk,
            model_name="claude-3-5-sonnet",
            max_retries=1,
            quarantine_path=quarantine_file,
        )

        assert rec is None
        assert failing_provider.call_count == 2

        assert quarantine_file.exists()
        lines = [json.loads(line) for line in quarantine_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        q_rec = lines[0]
        assert q_rec["error_code"] == "ERR_GENERATION_QUALITY_GATE_FAILURE"
        assert q_rec["retry_attempts"] == 1
        assert len(q_rec["raw_outputs"]) == 2
        assert "verbatim_overlap_detected" in q_rec["quarantine_reason"][0]
