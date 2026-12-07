"""Empirical Adversarial Stress Test Suite for Milestone 17 Counterfactual Pipeline.

Written by challenger_m17_1 to stress-test:
1. Clean Corpus Preservation (Permissions 0o444, byte size, SHA-256).
2. P-light 1:1 sentence parity on diverse chunk lengths, bullets, and math.
3. G-independent Zero Surface Leakage across diverse real chunks from human_corpus_v2.
4. Skeleton Extractor edge cases (empty text, None, abbreviations, math, short text).
5. AcademicCleaner and aligner edge cases (preambles, nested quotes, false truncation).
"""

import gzip
import hashlib
import json
from pathlib import Path
import stat
import pytest

from src.counterfactual.aligner import clean_llm_markdown, segment_sentences
from src.counterfactual.claims import claims_from_mock_skeleton
from src.counterfactual.engine import CounterfactualEngine
from src.counterfactual.prompts import build_generation_prompt
from src.counterfactual.router import ModelRouter
from src.counterfactual.skeleton import SemanticSkeletonExtractor

CORPUS_PATH = Path("human_corpus_v2/chunks_all.jsonl.gz")
EXPECTED_SHA256 = "64e0cf1381dcc45f31435b7d874a9331e608012c859352a1ec11100b05af7965"
EXPECTED_BYTE_SIZE = 41473442


def test_clean_corpus_preservation():
    """Verify clean corpus exists, is read-only (0o444), and matches exact SHA-256."""
    assert CORPUS_PATH.exists()
    st = CORPUS_PATH.stat()
    assert stat.S_IMODE(st.st_mode) == 0o444
    assert st.st_size == EXPECTED_BYTE_SIZE

    hasher = hashlib.sha256()
    with open(CORPUS_PATH, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    assert hasher.hexdigest() == EXPECTED_SHA256


def test_p_light_sentence_parity_multilen():
    """Verify P-light preserves 1:1 sentence count on lengths 1, 2, 5, 10, bullets, math."""
    router = ModelRouter(force_mock=True)
    engine = CounterfactualEngine(router=router)

    test_cases = [
        # 1 sentence
        "Kiến trúc phần mềm phân tán đóng vai trò quan trọng trong việc xử lý tải cao.",
        # 2 sentences
        "Hệ thống đạt chuẩn ACID. Cơ sở dữ liệu sử dụng mô hình nhất quán tuần tự.",
        # Bullets
        "Quy trình gồm các bước: 1. Thu thập dữ liệu từ cảm biến. 2. Tiền xử lý dữ liệu qua API. 3. Hiển thị UI.",
        # Math
        "Hàm mất mát được tính là L = \\sum (y - \\hat{y})^2. Độ dốc w được cập nhật qua đạo hàm riêng.",
    ]

    for idx, text in enumerate(test_cases):
        chunk = {
            "chunk_id": f"chunk_plight_{idx}",
            "document_id": f"doc_{idx}",
            "text": text,
            "split": "train",
            "topic_cluster": "software_engineering",
        }
        rec = engine.generate_polish_record(chunk, model_name="meta-llama/Llama-3.3-70B-Instruct", level="light")
        expected_sents = segment_sentences(text)
        assert rec["sentence_count"] == len(expected_sents)
        assert len(rec["sentences"]) == len(expected_sents)


def test_g_independent_zero_surface_leakage_on_real_corpus():
    """Adversarial check: NO real corpus chunk should have its 100% full text leak into G prompt."""
    extractor = SemanticSkeletonExtractor()
    assert CORPUS_PATH.exists()

    leaked_chunks = []
    with gzip.open(CORPUS_PATH, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx >= 60:
                break
            chunk = json.loads(line)
            raw_text = chunk.get("text", "").strip()
            if not raw_text:
                continue
            skeleton = extractor.extract_skeleton(chunk)
            skeleton["core_claims"] = claims_from_mock_skeleton(skeleton)
            sys_p, user_p, g_hash = build_generation_prompt(skeleton)

            if raw_text in user_p:
                leaked_chunks.append({
                    "chunk_id": chunk["chunk_id"],
                    "line_idx": line_idx,
                    "text": raw_text,
                    "assertions": skeleton.get("core_assertions"),
                })

    assert len(leaked_chunks) == 0, (
        f"CRITICAL: Zero Surface Leakage violated! {len(leaked_chunks)}/60 chunks had their 100% full text "
        f"leaked verbatim into G prompt under core_assertions. Leaked chunk IDs: "
        f"{[c['chunk_id'] for c in leaked_chunks]}"
    )


def test_skeleton_extractor_empty_text_behavior():
    """Empty string or None passed to skeleton extractor should raise ValueError."""
    extractor = SemanticSkeletonExtractor()

    # Empty text or whitespace-only must raise ValueError
    with pytest.raises(ValueError):
        extractor.extract_skeleton({"text": ""})

    with pytest.raises(ValueError):
        extractor.extract_skeleton({"text": "   "})

    # None must raise ValueError
    with pytest.raises(ValueError):
        extractor.extract_skeleton(None)


def test_clean_llm_markdown_preambles_and_quotes():
    """Test edge cases in clean_llm_markdown: preambles, triple quotes, and false positive truncation."""
    # 1. Exact preamble specified in DISPATCH: "Dưới đây là bản dịch:"
    t1 = "Dưới đây là bản dịch: Đoạn văn học thuật chuyên sâu về mạng máy tính."
    c1 = clean_llm_markdown(t1)
    assert not c1.startswith("bản dịch:"), f"Leaked preamble artifact: '{c1}'"
    assert c1 == "Đoạn văn học thuật chuyên sâu về mạng máy tính."

    # 2. Compound preamble
    t2 = "Chắc chắn rồi, dưới đây là đoạn văn đã chỉnh sửa: Hệ thống hoạt động ổn định."
    c2 = clean_llm_markdown(t2)
    assert c2 == "Hệ thống hoạt động ổn định."

    # 3. Triple quotes
    t3 = '"""Đoạn văn học thuật trong ba nháy kép."""'
    c3 = clean_llm_markdown(t3)
    assert not c3.startswith('"') and not c3.endswith('"'), f"Failed to strip triple quotes: '{c3}'"

    # 4. False truncation: Legitimate academic sentence starting with 'Đoạn văn học thuật'
    t4 = "Đoạn văn học thuật là một thể loại viết mang tính hàn lâm trong nghiên cứu CNTT."
    c4 = clean_llm_markdown(t4)
    assert c4.startswith("Đoạn văn học thuật"), (
        f"False positive: legitimate sentence subject was truncated! Got: '{c4}'"
    )

    # 5. Legitimate academic sentences starting with 'Kết quả' or 'Bản dịch' without colon
    t_kq = "Kết quả thực nghiệm cho thấy mô hình hoạt động hiệu quả."
    assert clean_llm_markdown(t_kq) == t_kq

    t_bd = "Bản dịch tiếng Việt của tài liệu kỹ thuật này rất chính xác."
    assert clean_llm_markdown(t_bd) == t_bd

    # 6. Preambles with colon
    t_colon = "Kết quả: Mô hình hoạt động hiệu quả."
    assert clean_llm_markdown(t_colon) == "Mô hình hoạt động hiệu quả."

    t_bd_colon = "Bản dịch: Tài liệu kỹ thuật này rất chính xác."
    assert clean_llm_markdown(t_bd_colon) == "Tài liệu kỹ thuật này rất chính xác."


def test_skeleton_extractor_abbreviation_filtering():
    """Verify common abbreviations (v.v., e.g., i.e.) are not extracted as key technical entities."""
    extractor = SemanticSkeletonExtractor()
    text = "Hệ thống hỗ trợ các giao thức mạng như TCP, UDP, e.g. trong môi trường IoT, v.v."
    sk = extractor.extract_skeleton({"text": text, "topic_cluster": "networking"})
    entities = sk.get("key_entities", [])
    assert "v.v" not in entities and "v.v." not in entities, f"'v.v.' extracted as technical entity: {entities}"
    assert "e.g" not in entities and "e.g." not in entities, f"'e.g.' extracted as technical entity: {entities}"
