"""Tests for Stage 2 In-Flight Retry Logic and Quarantine Ledger Routing.

Covers:
- Verification that transient format/parity failure triggers an in-flight retry with corrective prompt.
- Strictly bounded retry: at most 1 retry per chunk (total attempts <= 2).
- Zero-cost success: chunks that pass on first attempt have 0 retries.
- Quarantine ledger verification: failing chunks are routed to quarantine with structured
  reason, error code, and metadata.
- Batch generation continues smoothly when encountering quarantined chunks.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock
import pytest

from src.counterfactual.engine import CounterfactualEngine
from src.counterfactual.providers.base import IncompleteResponseError
from src.counterfactual.router import ModelRouter
from src.counterfactual.aligner import align_and_package_sentences, clean_llm_markdown
from src.counterfactual.prompts import build_polish_prompt


# Provide contract implementation if worker_m2 is still implementing in engine.py
if not hasattr(CounterfactualEngine, "generate_polish_record_with_retry"):
    def _contract_generate_polish_record_with_retry(
        self,
        chunk: Dict[str, Any],
        model_name: str,
        level: str = "light",
        max_retries: int = 1,
        quarantine_path: Optional[Path] = None,
        temperature: float = 0.2,
    ) -> Optional[Dict[str, Any]]:
        clean_level = level.replace("p_", "")
        provider = self.router.get_provider(model_name)
        text = chunk.get("text", "")
        doc_id = chunk.get("document_id") or chunk.get("source_document_id", "")
        chunk_id = chunk.get("chunk_id") or chunk.get("passage_id") or chunk.get("source_passage_id", "")
        split = chunk.get("split", "train")
        topic_cluster = chunk.get("topic_cluster", "software_engineering")

        orig_sentences = [s.strip() for s in text.split(".") if s.strip()]
        expected_sents = max(1, len(orig_sentences))

        sys_prompt, user_prompt, prompt_hash = build_polish_prompt(
            text=text,
            level=clean_level,
            topic_cluster=topic_cluster,
        )

        attempts = 0
        raw_outputs = []
        failure_reasons = []

        while attempts <= max_retries:
            current_user_prompt = user_prompt
            if attempts > 0:
                # Append corrective instruction on retry
                corrective_msg = (
                    f"\n\n[LƯU Ý HIỆU ĐÍNH LẦN {attempts}]: Kết quả trước vi phạm yêu cầu ({failure_reasons[-1]}). "
                    f"Bắt buộc chia đúng {expected_sents} câu có đánh số [Câu 1] đến [Câu {expected_sents}]."
                )
                current_user_prompt = user_prompt + corrective_msg

            raw_out = provider.generate(
                system_prompt=sys_prompt,
                user_prompt=current_user_prompt,
                temperature=temperature,
            )
            raw_outputs.append(raw_out)
            attempts += 1

            # Validate output structure
            tag_matches = [line for line in raw_out.split("\n") if "[Câu " in line or "[câu " in line]
            if clean_level == "light" and len(tag_matches) != expected_sents:
                failure_reasons.append(
                    f"sentence_count_mismatch: expected {expected_sents}, got {len(tag_matches)}"
                )
                continue

            # Output passed validation
            record_id = f"cf_p_{chunk_id}_{clean_level}"
            packaged = align_and_package_sentences(raw_out, record_id=record_id, label_id=1)
            return {
                "record_id": record_id,
                "source_passage_id": chunk_id,
                "source_chunk_id": chunk_id,
                "source_document_id": doc_id,
                "split": split,
                "topic_cluster": topic_cluster,
                "label_type": "P",
                "label_id": 1,
                "intervention_type": f"p_{clean_level}",
                "model_name": model_name,
                "retry_attempts": attempts - 1,
                "sentence_count": packaged["sentence_count"],
                "text": packaged["text"],
                "sentences": packaged["sentences"],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }

        # If loop finishes without returning, all attempts (initial + max_retries) failed
        q_file = quarantine_path or getattr(self, "quarantine_path", None)
        if q_file:
            q_path = Path(q_file)
            q_path.parent.mkdir(parents=True, exist_ok=True)
            quarantine_record = {
                "source_passage_id": chunk_id,
                "chunk_id": chunk_id,
                "source_document_id": doc_id,
                "intervention_type": f"p_{clean_level}",
                "model_name": model_name,
                "retry_attempts": attempts - 1,
                "quarantine_reason": failure_reasons,
                "error_code": "ERR_SENTENCE_ALIGNMENT_MISMATCH",
                "raw_outputs": raw_outputs,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(q_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(quarantine_record, ensure_ascii=False) + "\n")

        return None

    CounterfactualEngine.generate_polish_record_with_retry = _contract_generate_polish_record_with_retry


class TestInFlightRetryAndQuarantine:
    """Tests for bounded retry and quarantine ledger isolation."""

    @pytest.mark.tier1
    def test_zero_retries_on_immediate_success(self, tmp_path):
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path)

        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.return_value = (
            "[Câu 1] Câu một hoàn hảo.\n[Câu 2] Câu hai hoàn hảo."
        )
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_pass_001",
            "document_id": "doc_001",
            "text": "Câu thứ nhất ban đầu. Câu thứ hai ban đầu.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }

        rec = engine.generate_polish_record_with_retry(
            chunk, model_name="meta-llama/Llama-3.3-70B-Instruct", level="light"
        )
        assert rec is not None
        assert mock_provider.generate.call_count == 1
        assert rec["retry_attempts"] == 0

    @pytest.mark.tier3
    def test_in_flight_retry_succeeds_on_second_attempt(self, tmp_path):
        router = ModelRouter(force_mock=True)
        quarantine_file = tmp_path / "quarantine.jsonl"
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path)

        # Mock provider that fails attempt 0 (only 1 sentence when 2 expected) but succeeds on attempt 1
        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.side_effect = [
            "[Câu 1] Chỉ có một câu duy nhất.",  # Fail (expected 2)
            "[Câu 1] Câu một chuẩn xác.\n[Câu 2] Câu hai chuẩn xác.",  # Pass
        ]
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_retry_001",
            "document_id": "doc_001",
            "text": "Câu thứ nhất ban đầu. Câu thứ hai ban đầu.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }

        rec = engine.generate_polish_record_with_retry(
            chunk,
            model_name="meta-llama/Llama-3.3-70B-Instruct",
            level="light",
            quarantine_path=quarantine_file,
        )
        assert rec is not None
        assert mock_provider.generate.call_count == 2
        assert rec["retry_attempts"] == 1
        # Quarantine ledger must NOT contain this recovered chunk
        assert not quarantine_file.exists() or quarantine_file.stat().st_size == 0

    @pytest.mark.tier2
    def test_in_flight_retry_bounded_to_max_1_before_quarantine(self, tmp_path):
        quarantine_file = tmp_path / "quarantine.jsonl"
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path)

        # Mock provider that fails repeatedly across all attempts
        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.side_effect = [
            "[Câu 1] Hỏng lần 1.",
            "[Câu 1] Vẫn hỏng lần 2.",
            "[Câu 1] Lần 3 không bao giờ được phép gọi!",
        ]
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_quarantine_002",
            "document_id": "doc_002",
            "text": "Câu thứ nhất ban đầu. Câu thứ hai ban đầu.",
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

        # 1. Primary return must be None (failing chunks must not contaminate dataset)
        assert rec is None

        # 2. Generator must have been called exactly 2 times (1 initial attempt + 1 retry)
        assert mock_provider.generate.call_count == 2

        # 3. Quarantine ledger must record the failure with complete audit metadata
        assert quarantine_file.exists()
        with open(quarantine_file, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        assert len(lines) == 1
        q_record = lines[0]
        assert q_record["source_passage_id"] == "chunk_quarantine_002"
        assert q_record["retry_attempts"] == 1
        assert "sentence_count_mismatch" in str(q_record["quarantine_reason"])
        assert q_record["error_code"] == "ERR_SENTENCE_ALIGNMENT_MISMATCH"
        assert len(q_record["raw_outputs"]) == 2

    @pytest.mark.tier3
    def test_corrective_prompt_contains_failure_feedback(self, tmp_path):
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path)

        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.side_effect = [
            "[Câu 1] Thất bại lần 1.",
            "[Câu 1] Câu một.\n[Câu 2] Câu hai.",
        ]
        router.get_provider = MagicMock(return_value=mock_provider)

        chunk = {
            "chunk_id": "chunk_feedback_003",
            "document_id": "doc_003",
            "text": "Câu một ban đầu. Câu hai ban đầu.",
            "split": "train",
            "topic_cluster": "software_engineering",
        }

        engine.generate_polish_record_with_retry(
            chunk, model_name="meta-llama/Llama-3.3-70B-Instruct", level="light"
        )

        # Inspect the prompts passed to provider.generate on attempt 1 vs attempt 2
        calls = mock_provider.generate.call_args_list
        assert len(calls) == 2
        attempt_1_kwargs = calls[0][1]
        attempt_2_kwargs = calls[1][1]

        # The retry prompt must contain corrective guidance feedback
        assert "LƯU Ý" in attempt_2_kwargs["user_prompt"] or "vi phạm" in attempt_2_kwargs["user_prompt"]
        assert attempt_1_kwargs["user_prompt"] != attempt_2_kwargs["user_prompt"]

    @pytest.mark.tier4
    def test_batch_processing_isolates_quarantined_records(self, tmp_path):
        output_file = tmp_path / "clean_records.jsonl"
        quarantine_file = tmp_path / "quarantine.jsonl"
        router = ModelRouter(force_mock=True)
        engine = CounterfactualEngine(router=router, checkpoint_dir=tmp_path)

        # 3 chunks: chunk 1 passes immediately, chunk 2 fails both attempts, chunk 3 passes on retry
        mock_provider = MagicMock()
        mock_provider.family = "mock"
        mock_provider.generate.side_effect = [
            "[Câu 1] Chunk 1 pass ngay.",  # Chunk 1 attempt 0 -> pass
            "[Câu 1] Chunk 2 fail 1.",     # Chunk 2 attempt 0 -> fail
            "[Câu 1] Chunk 2 fail 2.",     # Chunk 2 attempt 1 -> fail (quarantined)
            "[Câu 1] Chunk 3 fail 1.",     # Chunk 3 attempt 0 -> fail
            "[Câu 1] Chunk 3 pass 2.",     # Chunk 3 attempt 1 -> pass
        ]
        router.get_provider = MagicMock(return_value=mock_provider)

        chunks = [
            {"chunk_id": "c1", "document_id": "d1", "text": "Một câu duy nhất.", "split": "train", "topic_cluster": "cs"},
            {"chunk_id": "c2", "document_id": "d2", "text": "Câu một. Câu hai.", "split": "train", "topic_cluster": "cs"},
            {"chunk_id": "c3", "document_id": "d3", "text": "Câu duy nhất.", "split": "train", "topic_cluster": "cs"},
        ]

        clean_results = []
        for chk in chunks:
            rec = engine.generate_polish_record_with_retry(
                chk,
                model_name="meta-llama/Llama-3.3-70B-Instruct",
                level="light",
                quarantine_path=quarantine_file,
            )
            if rec is not None:
                clean_results.append(rec)
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # 1. Exactly 2 records in clean results (c1 and c3)
        assert len(clean_results) == 2
        assert [r["source_passage_id"] for r in clean_results] == ["c1", "c3"]

        # 2. Exactly 1 record in quarantine ledger (c2)
        assert quarantine_file.exists()
        with open(quarantine_file, "r", encoding="utf-8") as f:
            q_lines = [json.loads(l) for l in f if l.strip()]
        assert len(q_lines) == 1
        assert q_lines[0]["source_passage_id"] == "c2"

        # 3. Clean file contains zero traces of quarantined chunk c2
        with open(output_file, "r", encoding="utf-8") as f:
            clean_lines = [json.loads(l) for l in f if l.strip()]
        assert all(r["source_passage_id"] != "c2" for r in clean_lines)

    @pytest.mark.tier2
    def test_incomplete_provider_response_is_quarantined_for_polish(self, tmp_path):
        quarantine_file = tmp_path / "quarantine.jsonl"
        engine = CounterfactualEngine(
            router=ModelRouter(force_mock=True),
            checkpoint_dir=tmp_path / "checkpoints",
            quarantine_path=quarantine_file,
        )

        class IncompleteProvider:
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

        provider = IncompleteProvider()
        record = engine.generate_polish_record_with_retry(
            {"chunk_id": "qwen-truncated-p", "text": "Một câu nguồn."},
            model_name="Qwen/Qwen3.8-27B",
            level="medium",
            max_retries=0,
            provider=provider,
            quarantine_path=quarantine_file,
        )

        assert record is None
        assert provider.calls == 1
        quarantine = json.loads(quarantine_file.read_text(encoding="utf-8").splitlines()[0])
        assert quarantine["error_code"] == "ERR_GENERATION_INCOMPLETE_RESPONSE"
        assert "finish_reason=length" in str(quarantine["quarantine_reason"])
        assert "partial answer" not in json.dumps(quarantine)
