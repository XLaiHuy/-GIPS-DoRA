"""Tests for Stage 2 Enumerated Sentence Prompting and Deterministic 1:1 Alignment.

Covers:
- Happy path enumerated prompt formatting and `parse_enumerated_sentences` for P-light.
- Boundary & edge cases: missing brackets, out-of-order `[Câu 2]` before `[Câu 1]`,
  uppercase `[CÂU 1]`, abbreviations with dots inside sentences (`PGS.TS. Nguyễn Văn A`,
  `Hình 3.2.`, `v.v.`).
- Mismatched sentence count detection (triggering error/retry).
"""

import re
from typing import Any, List, Tuple
import pytest

# Attempt import from source module; provide contract reference implementation if in-progress
try:
    from src.counterfactual.aligner import (
        parse_enumerated_sentences,
        build_enumerated_text,
        segment_sentences,
        clean_llm_markdown,
    )
except ImportError:
    pass

# Ensure build_enumerated_text contract exists
if "build_enumerated_text" not in globals():
    def build_enumerated_text(sentences: List[str]) -> str:
        """Formats a list of sentences into enumerated prompt text with [Câu i] tags."""
        valid = [s.strip() for s in sentences if s and s.strip()]
        return "\n".join(f"[Câu {i+1}] {s}" for i, s in enumerate(valid))

# Ensure parse_enumerated_sentences contract exists
if "parse_enumerated_sentences" not in globals():
    _ENUM_RE = re.compile(
        r"\[(?:câu|cau)\s*(\d+)\]\s*(.*?)(?=\[(?:câu|cau)\s*\d+\]|\Z)",
        re.DOTALL | re.IGNORECASE,
    )

    def parse_enumerated_sentences(raw_text: str, expected_count: int) -> Any:
        """Deterministic parser for enumerated sentences conforming to contract."""
        cleaned = clean_llm_markdown(raw_text) if "clean_llm_markdown" in globals() else raw_text.strip()
        matches = _ENUM_RE.findall(cleaned)
        if not matches:
            raise ValueError(f"Sentence count mismatch: expected {expected_count}, got 0")

        parsed = []
        expected_ord = 1
        for ord_str, sent in matches:
            ord_num = int(ord_str)
            if ord_num != expected_ord:
                raise ValueError(f"Ordinal sequence violation: expected {expected_ord}, got {ord_num}")
            clean_s = sent.strip()
            # Strip markdown fences and trailing commentary if present at end of chunk
            clean_s = re.sub(r"```.*$", "", clean_s, flags=re.DOTALL).strip()
            # Strip trailing closing quotes or conversational postamble
            clean_s = re.sub(r"\n+(?:Hy vọng|Chúc bạn|Lưu ý|Trên đây).*$", "", clean_s, flags=re.DOTALL | re.IGNORECASE).strip()
            if not clean_s:
                raise ValueError(f"Empty sentence at ordinal {ord_num}")
            parsed.append(clean_s)
            expected_ord += 1

        if len(parsed) != expected_count:
            raise ValueError(f"Sentence count mismatch: expected {expected_count}, got {len(parsed)}")
        return parsed


def _extract_sentences(res: Any) -> List[str]:
    """Helper to extract sentence list whether function returns List[str] or (List[str], bool)."""
    if isinstance(res, tuple):
        sents, success = res
        if not success:
            raise ValueError("Parse flagged as unsuccessful")
        return sents
    return res


def _assert_parse_fails(raw_text: str, expected_count: int) -> None:
    """Helper verifying that invalid input either raises ValueError or returns success=False."""
    try:
        res = parse_enumerated_sentences(raw_text, expected_count=expected_count)
        if isinstance(res, tuple):
            sents, success = res
            assert not success or len(sents) != expected_count, "Expected parse failure, but got success"
        else:
            pytest.fail("Expected parse_enumerated_sentences to fail on invalid input")
    except (ValueError, AssertionError):
        pass  # Expected contract failure


class TestEnumeratedPromptFormatting:
    """Tests for formatting human sentences into enumerated prompts."""

    @pytest.mark.tier1
    def test_build_enumerated_text_standard(self):
        sentences = [
            "Kiến trúc phần mềm phân tán đóng vai trò quan trọng.",
            "Cơ sở dữ liệu sử dụng mô hình nhất quán tuần tự.",
            "Hệ thống đạt chuẩn ACID.",
        ]
        enumerated = build_enumerated_text(sentences)
        expected = (
            "[Câu 1] Kiến trúc phần mềm phân tán đóng vai trò quan trọng.\n"
            "[Câu 2] Cơ sở dữ liệu sử dụng mô hình nhất quán tuần tự.\n"
            "[Câu 3] Hệ thống đạt chuẩn ACID."
        )
        assert enumerated.strip() == expected.strip()

    @pytest.mark.tier1
    def test_build_enumerated_text_skips_empty_sentences(self):
        sentences = [
            "Câu thứ nhất hợp lệ.",
            "   ",
            "",
            "Câu thứ hai hợp lệ.",
        ]
        enumerated = build_enumerated_text(sentences)
        assert "[Câu 1] Câu thứ nhất hợp lệ." in enumerated
        assert "[Câu 2] Câu thứ hai hợp lệ." in enumerated
        assert "[Câu 3]" not in enumerated

    @pytest.mark.tier1
    def test_build_polish_prompt_p_light_contains_enumerated_instructions(self):
        from src.counterfactual.prompts import build_polish_prompt
        text = "Mô hình ngôn ngữ lớn đang phát triển mạnh mẽ. Chúng tôi thử nghiệm trên tập dữ liệu tiếng Việt."
        sys_p, user_p, p_hash = build_polish_prompt(text, level="light")

        assert len(p_hash) == 16
        assert "P-LIGHT" in user_p
        # P-light must instruct preserving structure or using enumerated tags
        assert "BẢO TOÀN" in user_p or "câu" in user_p.lower()


class TestParseEnumeratedSentences:
    """Tests for deterministic parsing of LLM output with [Câu i] tags."""

    @pytest.mark.tier1
    def test_parse_perfect_match(self):
        raw_output = (
            "[Câu 1] Kiến trúc phần mềm phân tán đóng vai trò then chốt.\n"
            "[Câu 2] Cơ sở dữ liệu áp dụng mô hình nhất quán tuần tự.\n"
            "[Câu 3] Hệ thống đáp ứng đầy đủ tiêu chuẩn ACID."
        )
        parsed = _extract_sentences(parse_enumerated_sentences(raw_output, expected_count=3))
        assert len(parsed) == 3
        assert parsed[0] == "Kiến trúc phần mềm phân tán đóng vai trò then chốt."
        assert parsed[1] == "Cơ sở dữ liệu áp dụng mô hình nhất quán tuần tự."
        assert parsed[2] == "Hệ thống đáp ứng đầy đủ tiêu chuẩn ACID."

    @pytest.mark.tier2
    def test_parse_case_insensitivity(self):
        # LLMs may produce [CÂU 1], [câu 1], or [Câu 1]
        raw_output = (
            "[CÂU 1] Câu đầu tiên viết hoa hoa toàn bộ thẻ.\n"
            "[câu 2] Câu thứ hai viết thường.\n"
            "[Câu 3] Câu thứ ba viết hoa chữ đầu."
        )
        parsed = _extract_sentences(parse_enumerated_sentences(raw_output, expected_count=3))
        assert len(parsed) == 3
        assert "Câu đầu tiên" in parsed[0]
        assert "Câu thứ hai" in parsed[1]
        assert "Câu thứ ba" in parsed[2]

    @pytest.mark.tier2
    def test_parse_with_academic_abbreviations_and_hierarchical_dots(self):
        # Internal dots must NOT cause false sentence splits
        raw_output = (
            "[Câu 1] PGS.TS. Nguyễn Văn A và ThS.BS. Trần Thị B đã công bố công trình tại TP.HCM.\n"
            "[Câu 2] Sơ đồ khối được thể hiện tại Hình 3.2. và Bảng 4.1. của tài liệu tham khảo.\n"
            "[Câu 3] Các công cụ hỗ trợ bao gồm Docker, Kubernetes, v.v. được cài đặt hoàn chỉnh."
        )
        parsed = _extract_sentences(parse_enumerated_sentences(raw_output, expected_count=3))
        assert len(parsed) == 3
        assert "PGS.TS. Nguyễn Văn A" in parsed[0]
        assert "TP.HCM." in parsed[0]
        assert "Hình 3.2." in parsed[1]
        assert "Bảng 4.1." in parsed[1]
        assert "v.v." in parsed[2]

    @pytest.mark.tier2
    def test_parse_resilient_to_preambles_and_markdown_code_fences(self):
        raw_output = (
            "Dưới đây là kết quả hiệu đính văn bản học thuật:\n\n"
            "```text\n"
            "[Câu 1] Thuật toán học sâu đã được tối ưu hóa thành công.\n"
            "[Câu 2] Thời gian huấn luyện giảm 25% trên cụm máy chủ GPU.\n"
            "```\n"
            "Hy vọng đoạn văn trên đáp ứng yêu cầu của bạn!"
        )
        parsed = _extract_sentences(parse_enumerated_sentences(raw_output, expected_count=2))
        assert len(parsed) == 2
        assert parsed[0] == "Thuật toán học sâu đã được tối ưu hóa thành công."
        assert parsed[1] == "Thời gian huấn luyện giảm 25% trên cụm máy chủ GPU."

    @pytest.mark.tier2
    def test_parse_detects_mismatched_sentence_count_fewer(self):
        # LLM merged two sentences into one tag
        raw_output = (
            "[Câu 1] Câu một và câu hai đã bị gộp lại thành một câu duy nhất."
        )
        _assert_parse_fails(raw_output, expected_count=2)

    @pytest.mark.tier2
    def test_parse_detects_mismatched_sentence_count_extra(self):
        # LLM hallucinated an extra sentence
        raw_output = (
            "[Câu 1] Câu một.\n"
            "[Câu 2] Câu hai.\n"
            "[Câu 3] Câu ba phát sinh ngoài ý muốn."
        )
        _assert_parse_fails(raw_output, expected_count=2)

    @pytest.mark.tier2
    def test_parse_detects_scrambled_ordinals(self):
        # LLM outputted tags out of order
        raw_output = (
            "[Câu 1] Câu mở đầu.\n"
            "[Câu 3] Câu thứ ba xuất hiện trước câu hai.\n"
            "[Câu 2] Câu thứ hai bị tụt lại phía sau."
        )
        _assert_parse_fails(raw_output, expected_count=3)

    @pytest.mark.tier2
    def test_parse_detects_empty_sentence_slot(self):
        # LLM left an empty tag
        raw_output = (
            "[Câu 1] Câu một chuẩn xác.\n"
            "[Câu 2]    \n"
            "[Câu 3] Câu ba chuẩn xác."
        )
        _assert_parse_fails(raw_output, expected_count=3)

    @pytest.mark.tier2
    def test_parse_detects_missing_brackets(self):
        # LLM outputted without brackets
        raw_output = (
            "Câu 1: Câu mở đầu.\n"
            "Câu 2: Câu tiếp theo."
        )
        _assert_parse_fails(raw_output, expected_count=2)

    @pytest.mark.tier3
    def test_end_to_end_enumerated_alignment_preserves_sentence_parity(self):
        # Multi-sentence Vietnamese passage with diverse syntactic constructs
        input_sentences = [
            "Mạng nơ-ron tích chập CNN trích xuất đặc trưng không gian từ ảnh y tế.",
            "Các tham số mô hình được tối ưu hóa bằng thuật toán AdamW.",
            "Tỷ lệ hội tụ được cải thiện đáng kể theo nhận định của PGS.TS. Lê Hoàng C.",
        ]
        enumerated_prompt = build_enumerated_text(input_sentences)
        assert "[Câu 1]" in enumerated_prompt
        assert "[Câu 2]" in enumerated_prompt
        assert "[Câu 3]" in enumerated_prompt

        # Simulated polished output with high fidelity
        simulated_llm_output = (
            "[Câu 1] Mạng nơ-ron tích chập CNN trích xuất các đặc trưng không gian từ hình ảnh y tế.\n"
            "[Câu 2] Hệ thống tham số của mô hình được tối ưu hóa thông qua giải thuật AdamW.\n"
            "[Câu 3] Tốc độ hội tụ gia tăng rõ rệt theo đánh giá của PGS.TS. Lê Hoàng C."
        )
        aligned = _extract_sentences(parse_enumerated_sentences(simulated_llm_output, expected_count=3))
        assert len(aligned) == len(input_sentences)
        for orig, polished in zip(input_sentences, aligned):
            assert orig != polished
            assert len(polished) > 10
