import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scripts.aggregate_full_study_paper import (
    PATTERN_ORDER,
    _macro_f1_from_cm,
    aggregate_study,
    paired_bootstrap_pvalue,
    paired_document_bootstrap_pvalue,
    paired_multiseed_document_bootstrap_pvalue,
)
from scripts.evaluate_detector import build_eval_report
from scripts.package_gpu_bundle import REQUIREMENTS_GPU
from scripts.prepare_full_study_bundle import (
    _canonical_creator_family,
    audit_dataset_integrity,
    deduplicate_counterfactual_file,
    render_audit_markdown,
    sanitize_counterfactual_file,
)
from src.counterfactual.claims import CLAIM_EXTRACTOR_VERSION
from src.counterfactual.hybrid import HybridSequenceSynthesizer
from src.counterfactual.prompts import PROMPT_TEMPLATE_VERSION
from src.counterfactual.providers import LocalVLLMProvider
from src.counterfactual.router import resolve_provider
from src.counterfactual.text_sanitize import (
    canonical_compare_key,
    detect_corrupt_record_reason,
    normalize_surface_typography,
    strip_markdown_artifacts,
)
from src.evaluation.protocols import EvaluationSample
from src.models.baselines import SentenceBiLSTMCRFDetector, SentenceTextCNNDetector
from src.models.dora import build_adapter_linear, locate_target_linear_modules
from src.training.gips_pipeline import (
    PassageExample,
    _mean_module_input_and_head_embeddings,
    _save_layer_bases_npz,
    _tokenize_with_offsets,
    load_split_examples,
    train_gips_dora,
)


def _write_gz_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_fake_eval_report(
    *,
    encoder_model: str,
    overall_f1: float,
    unseen_scores: dict[str, float],
    exact_bnd_f1: float = 0.70,
    windowdiff: float = 0.30,
) -> dict:
    per_gen = {
        g: {
            "macro_f1": val,
            "accuracy": val,
            "f1_H": val + 0.05,
            "f1_P": val - 0.10,
            "f1_G": val + 0.02,
            "auroc": min(0.99, val + 0.10),
            "auprc": min(0.99, val + 0.09),
            "pg_exact_recall": val,
            "pg_binary_ai_recall": min(0.99, val + 0.08),
        }
        for g, val in unseen_scores.items()
    }
    vals = list(unseen_scores.values())
    mean_u = sum(vals) / len(vals)
    return {
        "checkpoint": "ckpt",
        "split": "test",
        "encoder_model": encoder_model,
        "overall": {
            "macro_f1": overall_f1,
            "accuracy": overall_f1 + 0.01,
            "auroc": min(0.99, overall_f1 + 0.10),
        },
        "per_generator_ood": per_gen,
        "per_generator_summary": {"macro_f1": {"mean": mean_u, "std": 0.01}},
        "per_intervention_tier": {
            "p_light": {"target_class_recall": overall_f1 - 0.15},
            "p_medium": {"target_class_recall": overall_f1 - 0.05},
            "p_heavy": {"target_class_recall": overall_f1},
            "g_independent": {"target_class_recall": overall_f1 + 0.05},
        },
        "hybrid_segmentation": {
            "overall": {
                "exact_boundary_f1": exact_bnd_f1,
                "slack_boundary_f1": exact_bnd_f1 + 0.08,
                "windowdiff": windowdiff,
                "ai_ratio_g_mae": 0.09,
            },
            "by_pattern": {
                pat: {
                    "exact_boundary_f1": exact_bnd_f1,
                    "slack_boundary_f1": exact_bnd_f1 + 0.08,
                    "windowdiff": windowdiff,
                }
                for pat in ("H-P-H", "H-G-H", "H-P-G-H", "H-G", "G-H")
            },
        },
    }


class FullStudyPrepTests(unittest.TestCase):
    def test_requirements_gpu_includes_quantization_deps(self):
        self.assertIn("bitsandbytes>=", REQUIREMENTS_GPU)
        self.assertIn("accelerate>=", REQUIREMENTS_GPU)
        self.assertIn("python-dotenv>=", REQUIREMENTS_GPU)
        self.assertIn("httpx>=", REQUIREMENTS_GPU)

    def test_audit_dataset_integrity_pass_and_leakage_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({
                "seen_models": ["gpt-6-luna", "minimaxai/minimax-m3.1-flash"],
                "unseen_models": ["Qwen/Qwen3.8-27B", "anthropic/claude-haiku-5.5"],
                "cross_version_models": ["MiniMaxAI/MiniMax-M3"],
            }), encoding="utf-8")

            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [{"doc_id": "d1", "pdf_sha256": "s1", "chunk_id": "c1"}])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"doc_id": "d2", "pdf_sha256": "s2", "chunk_id": "c2"}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"doc_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3"}])

            cf_path = root / "cf.jsonl"
            _write_jsonl(cf_path, [
                {"split": "train", "chunk_id": "c1", "model_name": "gpt-6-luna", "intervention_type": "p_light"},
                {"split": "dev", "chunk_id": "c2", "model_name": "gpt-6-luna", "intervention_type": "g_independent"},
                {"split": "train", "chunk_id": "c1", "model_name": "minimaxai/minimax-m3.1-flash", "intervention_type": "p_medium"},
                {"split": "dev", "chunk_id": "c2", "model_name": "minimaxai/minimax-m3.1-flash", "intervention_type": "g_independent"},
                {"split": "test", "chunk_id": "c3", "model_name": "Qwen/Qwen3.8-27B", "intervention_type": "g_independent"},
                {"split": "test", "chunk_id": "c3", "model_name": "anthropic/claude-haiku-5.5", "intervention_type": "p_heavy"},
                {"split": "test", "chunk_id": "c3", "model_name": "MiniMaxAI/MiniMax-M3", "intervention_type": "g_independent"},
            ])

            audit_ok = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=cf_path,
            )
            self.assertTrue(audit_ok["passed"], msg=audit_ok["issues"])
            self.assertEqual(audit_ok["doc_overlaps"], {"train__dev": 0, "train__test": 0, "dev__test": 0})
            self.assertEqual(audit_ok["family_collisions"], [])
            md = render_audit_markdown(audit_ok)
            self.assertIn("PASS (0 Leakage, Complete)", md)
            self.assertIn("cross_version", md)

            # Inject doc leakage between train and test
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"doc_id": "d1", "pdf_sha256": "s3", "chunk_id": "c3"}])
            audit_doc_leak = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=cf_path,
            )
            self.assertFalse(audit_doc_leak["passed"])
            self.assertTrue(any("Document leakage" in x for x in audit_doc_leak["issues"]))

            # Restore clean splits, inject family leakage (MiniMaxAI/MiniMax-M3 in unseen instead of cross_version)
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"doc_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3"}])
            plan_path.write_text(json.dumps({
                "seen_models": ["gpt-6-luna", "minimaxai/minimax-m3.1-flash"],
                "unseen_models": ["Qwen/Qwen3.8-27B", "MiniMaxAI/MiniMax-M3"],
                "cross_version_models": [],
            }), encoding="utf-8")
            audit_fam_leak = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=cf_path,
            )
            self.assertFalse(audit_fam_leak["passed"])
            self.assertEqual(len(audit_fam_leak["family_collisions"]), 1)

            # Verify duplicate detection + cross-split source_chunk_id mismatch + deduplicate_counterfactual_file
            plan_path.write_text(json.dumps({
                "seen_models": ["gpt-6-luna", "minimaxai/minimax-m3.1-flash"],
                "unseen_models": ["Qwen/Qwen3.8-27B", "anthropic/claude-haiku-5.5"],
                "cross_version_models": ["MiniMaxAI/MiniMax-M3"],
            }), encoding="utf-8")
            _write_jsonl(cf_path, [
                {"split": "train", "source_chunk_id": "c1", "model_name": "gpt-6-luna", "intervention_type": "p_light", "v": 1},
                {"split": "train", "source_chunk_id": "c1", "model_name": "gpt-6-luna", "intervention_type": "p_light", "v": 2},
                {"split": "dev", "source_chunk_id": "c2", "model_name": "gpt-6-luna", "intervention_type": "g_independent"},
                {"split": "train", "source_chunk_id": "c1", "model_name": "minimaxai/minimax-m3.1-flash", "intervention_type": "p_medium"},
                {"split": "dev", "source_chunk_id": "c2", "model_name": "minimaxai/minimax-m3.1-flash", "intervention_type": "g_independent"},
                {"split": "test", "source_chunk_id": "c3", "model_name": "Qwen/Qwen3.8-27B", "intervention_type": "g_independent"},
                {"split": "test", "source_chunk_id": "c3", "model_name": "anthropic/claude-haiku-5.5", "intervention_type": "p_heavy"},
                {"split": "test", "source_chunk_id": "c3", "model_name": "MiniMaxAI/MiniMax-M3", "intervention_type": "g_independent"},
                {"split": "test", "source_chunk_id": "c1", "model_name": "MiniMaxAI/MiniMax-M3", "intervention_type": "p_light"},
            ])
            audit_dup = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=cf_path,
            )
            self.assertFalse(audit_dup["passed"])
            self.assertEqual(audit_dup["duplicate_key_count"], 1)
            self.assertTrue(any("not present in human 'test' split" in x for x in audit_dup["issues"]))

            dedup_path = root / "cf_dedup.jsonl"
            dedup_info = deduplicate_counterfactual_file(cf_path, dedup_path)
            self.assertEqual(dedup_info["duplicates_removed"], 1)
            dedup_rows = [json.loads(line) for line in dedup_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept = [r for r in dedup_rows if r["model_name"] == "gpt-6-luna" and r["split"] == "train"][0]
            self.assertEqual(kept["v"], 2)

    def test_aggregate_full_study_paper_non_qwen_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study_root = root / "full_study_gcp"
            plan_path = root / "plan.json"
            unseen = [
                "google/gemma-4-31B-it",
                "Qwen/Qwen3.8-27B",
                "anthropic/claude-haiku-5.5",
                "gemini-3.5-flash-lite",
                "mistralai/mistral-small-2603",
                "moonshotai/Kimi-K2.6",
                "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
            ]
            plan_path.write_text(json.dumps({
                "seen_models": ["gpt-6-luna"],
                "unseen_models": unseen,
                "cross_version_models": ["MiniMaxAI/MiniMax-M3"],
            }), encoding="utf-8")

            # Baseline: BiLSTM-CRF (seed 42, 43)
            for seed in (42, 43):
                bdir = study_root / "baselines" / f"bilstm_crf_s{seed}"
                bdir.mkdir(parents=True, exist_ok=True)
                (bdir / "train_manifest.json").write_text(json.dumps({"model": "bilstm_crf", "seed": seed}), encoding="utf-8")
                scores = {g: 0.62 for g in unseen}
                scores["MiniMaxAI/MiniMax-M3"] = 0.60
                (bdir / "eval_report.json").write_text(json.dumps(_make_fake_eval_report(
                    encoder_model="bilstm_crf", overall_f1=0.61, unseen_scores=scores, exact_bnd_f1=0.55,
                )), encoding="utf-8")

            # Qwen2.5-3B: DoRA vs GIPS-DoRA (BF16) — verify Qwen3.8-27B is higher while Non-Qwen mean excludes it
            for mode, lam, base_val, qwen_val in [
                ("dora", 0.0, 0.78, 0.90),
                ("gips_dora_soft", 0.5, 0.81, 0.92),
            ]:
                for seed in (42, 43):
                    rdir = study_root / "qwen25_3b" / "runs" / f"{mode}_s{seed}"
                    (rdir / "eval").mkdir(parents=True, exist_ok=True)
                    (rdir / "training_manifest.json").write_text(json.dumps({
                        "config": {
                            "encoder_model": "Qwen/Qwen2.5-3B",
                            "adapter_mode": mode,
                            "gips_reg_lambda": lam,
                            "quantization": "bf16",
                            "center_gips": False,
                            "adapt_backbone_layers": 6,
                            "seed": seed,
                        }
                    }), encoding="utf-8")
                    scores = {g: base_val for g in unseen}
                    scores["Qwen/Qwen3.8-27B"] = qwen_val
                    scores["MiniMaxAI/MiniMax-M3"] = base_val - 0.02
                    (rdir / "eval" / "eval_report.json").write_text(json.dumps(_make_fake_eval_report(
                        encoder_model="Qwen/Qwen2.5-3B",
                        overall_f1=base_val,
                        unseen_scores=scores,
                        exact_bnd_f1=base_val - 0.03,
                    )), encoding="utf-8")

            payload = aggregate_study(
                study_root=study_root,
                plan_path=plan_path,
                bootstrap_resamples=500,
                seed=42,
            )
            self.assertEqual(payload["n_discovered_runs"], 6)
            gips_grp = next(g for g in payload["groups"] if g["adapter_mode"] == "gips_dora_soft")
            # 6 non-Qwen models = 0.81; 7-Unseen includes 0.92 => (6*0.81 + 0.92)/7 = 0.825714...
            self.assertAlmostEqual(gips_grp["metrics"]["non_qwen_unseen_mean_macro_f1"]["mean"], 0.81, places=5)
            self.assertAlmostEqual(
                gips_grp["metrics"]["unseen_mean_macro_f1"]["mean"], (6 * 0.81 + 0.92) / 7.0, places=5
            )
            self.assertTrue((study_root / "PAPER_FINAL_TABLES.md").is_file())
            self.assertTrue((study_root / "PAPER_FINAL_TABLES.tex").is_file())
            self.assertTrue((study_root / "PAPER_FINAL_STATS.json").is_file())
            self.assertGreaterEqual(len(payload["paired_bootstrap"]), 2)
            bt = paired_bootstrap_pvalue([0.81, 0.82, 0.80, 0.83], [0.78, 0.79, 0.77, 0.80], n_resamples=500)
            self.assertAlmostEqual(bt["delta_mean"], 0.03, places=5)
            self.assertLess(bt["p_value"], 0.05)

    def test_vllm_provider_resolution_and_mock_http_call(self):
        with patch.dict(os.environ, {"VLLM_BASE_URL": "http://127.0.0.1:8000/v1", "GIPS_TEST_MODE": "0"}, clear=False):
            p_glm = resolve_provider("THUDM/glm-4-9b-chat", force_mock=False)
            p_phi = resolve_provider("microsoft/phi-4", force_mock=False)
            self.assertIsInstance(p_glm, LocalVLLMProvider)
            self.assertIsInstance(p_phi, LocalVLLMProvider)
            self.assertEqual(p_glm.base_url, "http://127.0.0.1:8000/v1")
            self.assertTrue(p_glm.rate_limit_key.startswith("vllm:"))
            self.assertNotEqual(p_glm.rate_limit_key, p_phi.rate_limit_key)

            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "Kết quả thử nghiệm."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }
            p_glm._http_client.post = MagicMock(return_value=mock_resp)
            out = p_glm._call_api("system", "user", 0.2, 64)
            self.assertEqual(out, "Kết quả thử nghiệm.")
            p_glm.close()
            p_phi.close()

    def test_vllm_5seen_9unseen_plan_and_manifest_integrity(self):
        repo_root = Path(__file__).resolve().parent.parent
        plan_path = repo_root / "configs" / "generation_plan_5seen_9unseen_vllm.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        seen_fams = {_canonical_creator_family(m) for m in plan["seen_models"]}
        unseen_fams = {_canonical_creator_family(m) for m in plan["unseen_models"]}
        self.assertEqual(len(seen_fams), 5)
        self.assertEqual(len(unseen_fams), 9)
        self.assertEqual(seen_fams & unseen_fams, set())
        self.assertEqual(plan["cross_version_models"], [])

        manifest_path = repo_root / "data" / "counterfactual_stage2_v2" / "wave2_vllm_seen_manifest.jsonl"
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assignments = [r for r in rows if r.get("record_type") == "assignment"]
        self.assertEqual(len(assignments), 6000)
        self.assertTrue(all(r["split"] in {"train", "dev"} for r in assignments))
        by_model_split = {}
        for r in assignments:
            k = (r["split"], r["model_name"])
            by_model_split[k] = by_model_split.get(k, 0) + 1
        self.assertEqual(by_model_split, {
            ("train", "THUDM/glm-4-9b-chat"): 2000,
            ("dev", "THUDM/glm-4-9b-chat"): 1000,
            ("train", "microsoft/phi-4"): 2000,
            ("dev", "microsoft/phi-4"): 1000,
        })

    def test_text_sanitize_and_strict_allowlist_and_corrupt_gate(self):
        self.assertEqual(normalize_surface_typography("Thuật ngữ “AI” — phổ biến."), 'Thuật ngữ "AI" - phổ biến.')
        self.assertEqual(strip_markdown_artifacts("**Tác nhân** và __dữ liệu__ — sạch."), 'Tác nhân và dữ liệu - sạch.')
        self.assertEqual(detect_corrupt_record_reason("Đây là đoạn văn bình thường."), None)
        self.assertEqual(detect_corrupt_record_reason("Nội dung có chữ 大 lượng."), "cjk_leak")
        self.assertEqual(detect_corrupt_record_reason("Lỗi font \ufffd trong câu."), "mojibake")
        self.assertEqual(detect_corrupt_record_reason("Dưới đây là đoạn viết lại:"), "bot_prefix")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({
                "seen_models": ["gpt-6-luna"],
                "unseen_models": ["poolside/laguna-xs-2.1"],
                "cross_version_models": [],
            }), encoding="utf-8")

            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [{"doc_id": "d1", "pdf_sha256": "s1", "chunk_id": "c1", "text": "Câu “gốc” một. Câu hai."}])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"doc_id": "d2", "pdf_sha256": "s2", "chunk_id": "c2", "text": "Câu dev một. Câu dev hai."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"doc_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3", "text": "Câu test một. Câu test hai."}])

            dirty_cf = root / "dirty.jsonl"
            _write_jsonl(dirty_cf, [
                {
                    "split": "train", "source_chunk_id": "c1", "model_name": "gpt-6-luna",
                    "intervention_type": "p_light", "text": "Thuật ngữ **AI** — rất rõ. Câu hai.",
                    "sentences": [{"text": "Thuật ngữ **AI** — rất rõ."}, {"text": "Câu hai."}],
                },
                {
                    "split": "dev", "source_chunk_id": "c2", "model_name": "gpt-6-luna",
                    "intervention_type": "g_independent", "text": "Đoạn dev sạch hoàn toàn.",
                },
                {
                    "split": "train", "source_chunk_id": "c1", "model_name": "poolside/laguna-xs-2.1",
                    "intervention_type": "g_independent", "text": "Rò rỉ họ unseen vào train.",
                },
                {
                    "split": "train", "source_chunk_id": "c1", "model_name": "gpt-6-luna",
                    "intervention_type": "g_independent", "text": "Chèn chữ Hán 大 vào câu.",
                },
                {
                    "split": "test", "source_chunk_id": "c3", "model_name": "poolside/laguna-xs-2.1",
                    "intervention_type": "g_independent", "text": "Đoạn test hợp lệ.",
                },
            ])

            # Dirty file must FAIL audit_dataset_integrity on out-of-plan + cjk + markdown
            dirty_audit = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=dirty_cf,
            )
            self.assertFalse(dirty_audit["passed"])
            self.assertEqual(dirty_audit["out_of_plan_count"], 1)
            self.assertEqual(dirty_audit["corrupt_record_count"], 1)
            self.assertEqual(dirty_audit["markdown_record_count"], 1)

            # Sanitize + filter
            clean_cf = root / "clean.jsonl"
            summary = sanitize_counterfactual_file(dirty_cf, clean_cf, plan_path=plan_path)
            self.assertEqual(summary["dropped_out_of_plan_total"], 1)
            self.assertEqual(summary["dropped_corrupt_total"], 1)
            self.assertEqual(summary["markdown_stripped_count"], 1)
            self.assertEqual(summary["total_output"], 3)

            clean_audit = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=clean_cf,
            )
            self.assertTrue(clean_audit["passed"], msg=clean_audit["issues"])
            md = render_audit_markdown(clean_audit)
            self.assertIn("# 1 Seen -> 1 Unseen Dataset Audit", md)

    def test_hybrid_7_patterns_and_pipeline_allowlist_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {
                    "document_id": f"d{i}", "chunk_id": f"c{i}", "section_id": "s1", "source_start": i,
                    "text": f'Câu người {i} “một”. Câu người {i} hai. Câu người {i} ba.',
                    "sentences": [f'Câu người {i} “một”.', f'Câu người {i} hai.', f'Câu người {i} ba.'],
                }
                for i in range(12)
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"document_id": "dd", "chunk_id": "cd", "text": "Dev một. Dev hai."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"document_id": "dt", "chunk_id": "ct", "text": "Test một. Test hai."}])

            cf_path = root / "cf.jsonl"
            cf_rows = []
            for i in range(12):
                cf_rows.append({
                    "record_id": f"rp_{i}", "source_passage_id": f"c{i}", "source_chunk_id": f"c{i}",
                    "source_document_id": f"d{i}", "split": "train", "label_type": "P", "label_id": 1,
                    "intervention_type": "p_light", "generator_family": "gpt-6-luna", "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "text": f"Câu polish {i} — một. Câu polish {i} hai. Câu polish {i} ba.",
                    "sentences": [{"text": f"Câu polish {i} — một."}, {"text": f"Câu polish {i} hai."}, {"text": f"Câu polish {i} ba."}],
                })
                cf_rows.append({
                    "record_id": f"rg_{i}", "source_passage_id": f"c{i}", "source_chunk_id": f"c{i}",
                    "source_document_id": f"d{i}", "split": "train", "label_type": "G", "label_id": 2,
                    "intervention_type": "g_independent", "generator_family": "gpt-6-luna", "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "text": f"Câu AI {i} một. Câu AI {i} hai.",
                    "sentences": [{"text": f"Câu AI {i} một."}, {"text": f"Câu AI {i} hai."}],
                })
            cf_rows.extend([
                {
                    "record_id": "rp_dev", "source_passage_id": "cd", "source_chunk_id": "cd",
                    "source_document_id": "dd", "split": "dev", "label_type": "P", "label_id": 1,
                    "intervention_type": "p_light", "generator_family": "gpt-6-luna", "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "text": "Dev polish một. Dev polish hai.",
                    "sentences": [{"text": "Dev polish một."}, {"text": "Dev polish hai."}],
                },
                {
                    "record_id": "rg_dev", "source_passage_id": "cd", "source_chunk_id": "cd",
                    "source_document_id": "dd", "split": "dev", "label_type": "G", "label_id": 2,
                    "intervention_type": "g_independent", "generator_family": "gpt-6-luna", "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "text": "Dev AI một. Dev AI hai.",
                    "sentences": [{"text": "Dev AI một."}, {"text": "Dev AI hai."}],
                },
            ])
            _write_jsonl(cf_path, cf_rows)

            hyb_rows = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_path],
                include_multi_boundary=True,
                include_hp_single_boundary=True,
            )
            patterns = {r["pattern"] for r in hyb_rows}
            self.assertEqual(patterns, {"H-P-H", "H-G-H", "H-G", "G-H", "H-P", "P-H", "H-P-G-H"})
            # Verify typography normalized in Hybrid
            self.assertTrue(all("“" not in r["text"] and "—" not in r["text"] for r in hyb_rows))

            hyb_path = root / "hyb.jsonl"
            _write_jsonl(hyb_path, hyb_rows)

            # Fail-fast guard when allowlist rejects model in train
            with self.assertRaises(ValueError):
                load_split_examples(
                    splits_dir, [cf_path], hybrid_files=[hyb_path],
                    evaluate_test=False,
                    allowed_models_by_split={"train": ["other-model"], "dev": ["other-model"]},
                )

            # Valid allowlist succeeds and normalizes H quotes too
            loaded, _ = load_split_examples(
                splits_dir, [cf_path], hybrid_files=[hyb_path],
                evaluate_test=False,
                allowed_models_by_split={"train": ["gpt-6-luna"], "dev": ["gpt-6-luna"]},
            )
            h_sample = next(ex for ex in loaded["train"] if ex.label == 0)
            self.assertIn('"một"', h_sample.text)

    def test_hybrid_coherence_guards_section_dangling_and_hpgh_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            # doc d1: c0 (sec1) ends with dangling "Và ..."; c1 (sec1) -> c2 (sec1, has G); c3 (sec2) MUST NOT bleed into sec1!
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {
                    "document_id": "d1", "chunk_id": "c0", "section_id": "sec1", "source_start": 0,
                    "text": "Mở đầu mục một rõ ràng. Và câu cuối mục c0 bị nối lửng.",
                    "sentences": ["Mở đầu mục một rõ ràng.", "Và câu cuối mục c0 bị nối lửng."],
                },
                {
                    "document_id": "d1", "chunk_id": "c1", "section_id": "sec1", "source_start": 1,
                    "text": "Đoạn chính c1 câu một. Đoạn chính c1 câu hai.",
                    "sentences": ["Đoạn chính c1 câu một.", "Đoạn chính c1 câu hai."],
                },
                {
                    "document_id": "d1", "chunk_id": "c2", "section_id": "sec1", "source_start": 2,
                    "text": "Đoạn kế tiếp c2 câu một. Đoạn kế tiếp c2 câu hai.",
                    "sentences": ["Đoạn kế tiếp c2 câu một.", "Đoạn kế tiếp c2 câu hai."],
                },
                {
                    "document_id": "d1", "chunk_id": "c3", "section_id": "sec2", "source_start": 3,
                    "text": "CHỦ ĐỀ KHÁC HOÀN TOÀN Ở MỤC HAI.",
                    "sentences": ["CHỦ ĐỀ KHÁC HOÀN TOÀN Ở MỤC HAI."],
                },
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"document_id": "dd", "chunk_id": "cd", "text": "Dev câu."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"document_id": "dt", "chunk_id": "ct", "text": "Test câu."}])

            cf_path = root / "cf.jsonl"
            _write_jsonl(cf_path, [
                {
                    "split": "train", "source_passage_id": "c1", "model_name": "gpt-6-luna",
                    "intervention_type": "p_light", "generator_family": "openai",
                    "text": "Bản polish c1 câu một. Bản polish c1 câu hai.",
                    "sentences": [{"text": "Bản polish c1 câu một."}, {"text": "Bản polish c1 câu hai."}],
                },
                {
                    "split": "train", "source_passage_id": "c1", "model_name": "gpt-6-luna",
                    "intervention_type": "g_independent", "generator_family": "openai",
                    "text": "Bản sinh độc lập c1 câu một. Bản sinh độc lập c1 câu hai.",
                    "sentences": [{"text": "Bản sinh độc lập c1 câu một."}, {"text": "Bản sinh độc lập c1 câu hai."}],
                },
                {
                    "split": "train", "source_passage_id": "c2", "model_name": "gpt-6-luna",
                    "intervention_type": "p_light", "generator_family": "openai",
                    "text": "Bản polish c2 câu một. Bản polish c2 câu hai.",
                    "sentences": [{"text": "Bản polish c2 câu một."}, {"text": "Bản polish c2 câu hai."}],
                },
                {
                    "split": "train", "source_passage_id": "c2", "model_name": "gpt-6-luna",
                    "intervention_type": "g_independent", "generator_family": "openai",
                    "text": "Bản sinh độc lập c2 câu một. Bản sinh độc lập c2 câu hai.",
                    "sentences": [{"text": "Bản sinh độc lập c2 câu một."}, {"text": "Bản sinh độc lập c2 câu hai."}],
                },
            ])

            hyb_rows = HybridSequenceSynthesizer(seed=7).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_path],
                include_multi_boundary=True,
                include_hp_single_boundary=True,
            )
            self.assertTrue(all("CHỦ ĐỀ KHÁC HOÀN TOÀN Ở MỤC HAI." not in r["text"] for r in hyb_rows))
            self.assertTrue(all(not r["text"].startswith("Và câu cuối") for r in hyb_rows))
            c1_hpgh = next(r for r in hyb_rows if r["source_passage_id"] == "c1" and r["pattern"] == "H-P-G-H")
            self.assertEqual(c1_hpgh["hybrid_quality"]["hpgh_source_mode"], "adjacent_chunk")
            c2_hpgh = next(r for r in hyb_rows if r["source_passage_id"] == "c2" and r["pattern"] == "H-P-G-H")
            self.assertEqual(c2_hpgh["hybrid_quality"]["hpgh_source_mode"], "non_overlapping_halves")

    def test_a03_bilstm_padding_invariance(self):
        import torch

        torch.manual_seed(0)
        model = SentenceBiLSTMCRFDetector(vocab_size=32, embed_dim=16, word_hidden=8, sent_hidden=8, num_tags=3, dropout=0.0)
        model.eval()
        # Same sequence embedded in unpadded (1x2x4) vs padded (2x5x7) batch
        s1 = [3, 5, 7, 9]
        s2 = [4, 6, 0, 0]
        x_small = torch.tensor([[s1, s2]], dtype=torch.long)
        mask_small = torch.tensor([[1, 1]], dtype=torch.bool)

        x_big = torch.zeros((2, 5, 7), dtype=torch.long)
        x_big[0, 0, :4] = torch.tensor(s1)
        x_big[0, 1, :2] = torch.tensor([4, 6])
        x_big[1, :, :] = 11  # completely different noisy sample in batch
        mask_big = torch.zeros((2, 5), dtype=torch.bool)
        mask_big[0, :2] = True
        mask_big[1, :5] = True

        with torch.no_grad():
            em_small_full, _, _ = model(x_small, mask_small)
            em_big_full, _, _ = model(x_big, mask_big)
            em_small = em_small_full[0, :2]
            em_big = em_big_full[0, :2]
        max_diff = float((em_small - em_big).abs().max().item())
        self.assertLess(max_diff, 1e-5)

    def test_a01_a05_a08_sanitization_and_pdf_document_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {
                    "document_id": "doc_shared",
                    "pdf_sha256": "sha_shared",
                    "chunk_id": "c_tr",
                    "text": "Mục tiêu năm 2020 đạt kết quả rõ rệt trong học tập.",
                    "sentences": ["Mục tiêu năm 2020 đạt kết quả rõ rệt trong học tập."],
                }
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [
                {
                    "document_id": "doc_dev",
                    "pdf_sha256": "sha_dev",
                    "chunk_id": "c_dev",
                    "text": "Đoạn dev hợp lệ.",
                    "sentences": ["Đoạn dev hợp lệ."],
                }
            ])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [
                {
                    "document_id": "doc_shared",
                    "pdf_sha256": "sha_shared",
                    "chunk_id": "c_te",
                    "text": "Đoạn test khác văn bản nhưng trùng document_id và sha.",
                    "sentences": ["Đoạn test khác văn bản nhưng trùng document_id và sha."],
                }
            ])

            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({
                "seen_models": ["m1"],
                "unseen_models": [],
            }), encoding="utf-8")

            raw_cf = root / "cf_raw.jsonl"
            clean_cf = root / "cf_clean.jsonl"
            _write_jsonl(raw_cf, [
                {
                    "record_id": "r1",
                    "split": "train",
                    "source_passage_id": "c_tr",
                    "model_name": "m1",
                    "generator_family": "openai",
                    "label_type": "G",
                    "intervention_type": "g_independent",
                    "text": "Đoạn sinh có token thừa.</|im_end|",
                    "sentences": [{"text": "Đoạn sinh có token thừa.</|im_end|"}],
                },
                {
                    "record_id": "r2",
                    "split": "train",
                    "source_passage_id": "c_tr",
                    "model_name": "m1",
                    "generator_family": "openai",
                    "label_type": "P",
                    "intervention_type": "p_heavy",
                    "text": "Đạt 100% kết quả rõ rệt trong học tập.",
                    "sentences": [{"text": "Đạt 100% kết quả rõ rệt trong học tập."}],
                    "quality_metrics": {"unsupported_numeric_anchors": ["100%"]},
                },
                {
                    "record_id": "r3",
                    "split": "train",
                    "source_passage_id": "c_tr",
                    "model_name": "m1",
                    "generator_family": "openai",
                    "label_type": "P",
                    "intervention_type": "p_light",
                    "text": "Mục tiêu năm 2020 đạt kết quả rõ rệt trong học tập.",
                    "sentences": [{"text": "Mục tiêu năm 2020 đạt kết quả rõ rệt trong học tập."}],
                    "quality_metrics": {"unsupported_numeric_anchors": []},
                },
            ])
            stats = sanitize_counterfactual_file(raw_cf, clean_cf, human_splits_dir=splits_dir)
            self.assertEqual(stats["total_output"], 0)
            self.assertEqual(stats["dropped_corrupt_by_reason"].get("protocol_token"), 1)
            self.assertEqual(stats["dropped_corrupt_by_reason"].get("p_unsupported_numeric_anchor"), 1)
            self.assertEqual(stats["dropped_corrupt_by_reason"].get("unchanged_from_human"), 1)

            report = audit_dataset_integrity(
                plan_path=plan_path,
                human_splits_dir=splits_dir,
                counterfactual_file=clean_cf,
            )
            self.assertGreater(report["doc_overlaps"].get("train__test", 0), 0)
            self.assertGreater(report["pdf_overlaps"].get("train__test", 0), 0)
            self.assertFalse(report["passed"])

    def test_a04_hybrid_no_repeat_dedup_and_seven_patterns(self):
        self.assertEqual(
            list(PATTERN_ORDER),
            ["H-P-H", "H-G-H", "H-P-G-H", "H-P", "P-H", "H-G", "G-H"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {
                    "document_id": "d1", "chunk_id": "c1", "section_id": "sec1", "source_start": 0,
                    "text": "Câu một người viết. Câu hai người viết. Câu ba người viết. Câu bốn người viết.",
                    "sentences": [
                        "Câu một người viết.",
                        "Câu hai người viết.",
                        "Câu ba người viết.",
                        "Câu bốn người viết.",
                    ],
                }
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"document_id": "dd", "chunk_id": "cd", "text": "Dev câu."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"document_id": "dt", "chunk_id": "ct", "text": "Test câu."}])

            cf_path = root / "cf.jsonl"
            _write_jsonl(cf_path, [
                {
                    "split": "train", "source_passage_id": "c1", "model_name": "m1",
                    "intervention_type": "p_light", "generator_family": "openai",
                    "text": "Câu P một. Câu P hai.",
                    "sentences": [{"text": "Câu P một."}, {"text": "Câu P hai."}],
                },
                {
                    "split": "train", "source_passage_id": "c1", "model_name": "m1",
                    "intervention_type": "g_independent", "generator_family": "openai",
                    "text": "Câu G một. Câu G hai.",
                    "sentences": [{"text": "Câu G một."}, {"text": "Câu G hai."}],
                },
            ])
            rows = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_path],
                include_multi_boundary=True,
                include_hp_single_boundary=True,
            )
            seen_keys = set()
            for r in rows:
                sents = [s["text"] if isinstance(s, dict) else s for s in r["sentences"]]
                self.assertEqual(len(sents), len(set(sents)))
                key = (r["split"], r["text"], tuple(r["sentence_labels"]))
                self.assertNotIn(key, seen_keys)
                seen_keys.add(key)
                # Pattern must reflect compressed runs of sentence_labels
                runs = []
                for lbl in r["sentence_labels"]:
                    lbl_name = {0: "H", 1: "P", 2: "G"}[int(lbl)] if isinstance(lbl, int) else str(lbl)
                    if not runs or runs[-1] != lbl_name:
                        runs.append(lbl_name)
                self.assertEqual(r["pattern"], "-".join(runs))

    def test_a02_paired_document_bootstrap_pvalue(self):
        # System A gets 100% accuracy across 10 docs, System B gets all wrong -> significant p < 0.05
        docs_a = {f"d{i}": {"macro_f1": 1.0, "y_true": [0, 1, 2], "y_pred": [0, 1, 2]} for i in range(10)}
        docs_b = {f"d{i}": {"macro_f1": 0.2, "y_true": [0, 1, 2], "y_pred": [1, 2, 0]} for i in range(10)}
        res = paired_document_bootstrap_pvalue(docs_a, docs_b, n_resamples=300, seed=42)
        self.assertEqual(res["n_pairs"], 10)
        self.assertEqual(res["unit"], "test_document")
        self.assertGreater(res["delta_mean"], 0.5)
        self.assertGreater(res["ci95_low"], 0.5)
        self.assertGreater(res["ci95_high"], 0.5)
        self.assertLess(res["p_value"], 0.05)

    def test_a07_module_aligned_gips_hooks(self):
        import numpy as np
        import torch
        import torch.nn as nn

        class _FakeBlock(nn.Module):
            def __init__(self, hidden: int = 8):
                super().__init__()
                self.norm = nn.LayerNorm(hidden)
                self.q_proj = nn.Linear(hidden, hidden, bias=False)
                self.k_proj = nn.Linear(hidden, hidden, bias=False)
                self.v_proj = nn.Linear(hidden, hidden, bias=False)
                self.o_proj = nn.Linear(hidden, hidden, bias=False)

            def forward(self, x):
                n = self.norm(x) * 3.0
                q = self.q_proj(n)
                k = self.k_proj(n)
                v = self.v_proj(n)
                attn_out = torch.tanh(q + k + v) + 5.0
                return self.o_proj(attn_out)

        class _FakeBackbone(nn.Module):
            def __init__(self, hidden: int = 8):
                super().__init__()
                self.emb = nn.Embedding(16, hidden)
                self.layers = nn.ModuleList([_FakeBlock(hidden), _FakeBlock(hidden)])
                self.classifier = nn.Linear(hidden, 3)

            def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
                h = self.emb(input_ids)
                for blk in self.layers:
                    h = h + blk(h)
                return type("Out", (), {"hidden_states": (h,)})()

        def _dummy_tok(texts, **_kwargs):
            bsz = len(texts)
            return {
                "input_ids": torch.tensor([[1, 2, 3, 0]] * bsz, dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 0]] * bsz, dtype=torch.long),
                "offset_mapping": torch.tensor([[[0, 1], [1, 2], [2, 3], [0, 0]]] * bsz, dtype=torch.long),
            }

        torch.manual_seed(1)
        model = _FakeBackbone(hidden=8)
        mods = locate_target_linear_modules(
            model,
            num_layers=2,
            target_module_names=("q_proj", "k_proj", "v_proj", "o_proj"),
        )
        self.assertEqual(len(mods), 8)
        ex = PassageExample(
            passage_id="ex1",
            document_id="d1",
            split="train",
            label=0,
            text="a b c",
            sentences=("a b c",),
            source_passage_id="ex1",
        )
        head_means, mod_means = _mean_module_input_and_head_embeddings(
            examples=[ex],
            tokenizer=_dummy_tok,
            encoder=model,
            target_modules=mods,
            head_layer_index=0,
            max_length=8,
            batch_size=1,
            device=torch.device("cpu"),
        )
        self.assertIn("ex1", head_means)
        # q_proj receives post-norm x (*3), whereas o_proj receives tanh(...) + 5.0
        q_name = next(k for k in mods if k.endswith(".q_proj"))
        o_name = next(k for k in mods if k.endswith(".o_proj"))
        self.assertGreater(float(np.max(np.abs(mod_means[q_name]["ex1"] - mod_means[o_name]["ex1"]))), 1.0)

    def test_b01_module_aligned_cache_ignores_legacy_layer_cache(self):
        import numpy as np
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = root / "tiny_bert"
            enc_dir.mkdir(parents=True, exist_ok=True)
            vocab = {"[PAD]": 0, "[UNK]": 1, "câu": 2, "một": 3, "hai": 4, "hệ": 5, "thống": 6, "mới": 7}
            tb = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
            tb.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tb, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(enc_dir)
            BertModel(BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2,
                num_attention_heads=4, intermediate_size=32, max_position_embeddings=64,
            )).save_pretrained(enc_dir)

            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {"document_id": "d1", "pdf_sha256": "s1", "chunk_id": "c1", "text": "câu một hai", "sentences": ["câu một hai"]},
                {"document_id": "d2", "pdf_sha256": "s2", "chunk_id": "c2", "text": "hệ thống mới", "sentences": ["hệ thống mới"]},
                {"document_id": "d5", "pdf_sha256": "s5", "chunk_id": "c5", "text": "một hai mới", "sentences": ["một hai mới"]},
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [
                {"document_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3", "text": "câu một mới", "sentences": ["câu một mới"]},
            ])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [
                {"document_id": "d4", "pdf_sha256": "s4", "chunk_id": "c4", "text": "câu một hai", "sentences": ["câu một hai"]},
            ])
            cf_file = root / "cf.jsonl"
            _write_jsonl(cf_file, [
                {"record_id": "p1", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "label_type": "P", "label_id": 1, "model_name": "m1", "generator_family": "m1", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "hệ một hai", "sentences": [{"text": "hệ một hai"}]},
                {"record_id": "g1", "split": "train", "source_passage_id": "c2", "source_document_id": "d2", "label_type": "G", "label_id": 2, "model_name": "m1", "generator_family": "m1", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "câu thống mới", "sentences": [{"text": "câu thống mới"}]},
                {"record_id": "p2", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "label_type": "P", "label_id": 1, "model_name": "m2", "generator_family": "m2", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "câu thống hai", "sentences": [{"text": "câu thống hai"}]},
                {"record_id": "g2", "split": "train", "source_passage_id": "c5", "source_document_id": "d5", "label_type": "G", "label_id": 2, "model_name": "m2", "generator_family": "m2", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "hệ một mới", "sentences": [{"text": "hệ một mới"}]},
                {"record_id": "pd", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "label_type": "P", "label_id": 1, "model_name": "m1", "generator_family": "m1", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "hệ một mới", "sentences": [{"text": "hệ một mới"}]},
                {"record_id": "gd", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "label_type": "G", "label_id": 2, "model_name": "m2", "generator_family": "m2", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "câu hệ mới", "sentences": [{"text": "câu hệ mới"}]},
            ])

            legacy_layer_npz = root / "legacy_layer_bases.npz"
            eye = np.eye(16, 2, dtype=np.float32)
            _save_layer_bases_npz(legacy_layer_npz, eye, {0: eye, 1: eye})
            shared_mod_npz = root / "shared_module_bases.npz"
            run_out = root / "run1"
            manifest = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                encoder_model=str(enc_dir),
                output_dir=run_out,
                rank=2,
                batch_size=2,
                epochs=1,
                patience=1,
                device_name="cpu",
                evaluate_test=False,
                adapt_backbone_layers=1,
                adapter_mode="gips_dora_soft",
                layer_aligned_gips=True,
                gips_layer_bases_path=legacy_layer_npz,
                gips_module_bases_path=shared_mod_npz,
            )
            self.assertNotIn("reused_gips_layer_bases", manifest["geometry_analysis"])
            self.assertTrue((run_out / "gips_module_bases.npz").is_file())
            self.assertTrue(shared_mod_npz.is_file())

    def test_b02_fp32_adapters_and_adamw_stability_under_fp16_base(self):
        import torch

        torch.manual_seed(0)
        base = torch.nn.Linear(16, 16, bias=False).half()
        for mode in ("gips_dora", "gips_dora_soft", "dora", "lora"):
            q, _ = torch.linalg.qr(torch.randn(16, 4, dtype=torch.float32), mode="reduced")
            adapter = build_adapter_linear(mode, 16, 16, 4, a_gips=q, base_layer=base, seed=42)
            for p in adapter.parameters():
                if p.requires_grad:
                    self.assertEqual(p.dtype, torch.float32)
            opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=2e-4)
            x = torch.randn(2, 5, 16, dtype=torch.float16)
            loss = adapter(x).float().pow(2).mean()
            loss.backward()
            opt.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in adapter.parameters() if p.requires_grad))

    def test_b03_slow_tokenizer_sequential_offsets(self):
        import torch

        class _SlowTok:
            is_fast = False
            pad_token = "<pad>"
            cls_token = "<s>"
            sep_token = "</s>"
            all_special_ids = [0, 1, 2]
            _toks = {0: "<s>", 1: "<pad>", 2: "</s>", 3: "Học@@", 4: "sinh", 5: "nghiên_cứu", 6: "."}

            def __call__(self, texts, **_kw):
                return {
                    "input_ids": torch.tensor([[0, 3, 4, 5, 6, 2]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1]], dtype=torch.long),
                }

            def convert_ids_to_tokens(self, ids):
                return [self._toks[i] for i in ids]

        text = "Học sinh nghiên cứu."
        encoded, offsets = _tokenize_with_offsets(_SlowTok(), [text], max_length=16)
        self.assertEqual(tuple(offsets.shape), (1, 6, 2))
        self.assertEqual(offsets[0, 0].tolist(), [0, 0])  # <s>
        self.assertEqual(text[offsets[0, 1, 0]:offsets[0, 1, 1]], "Học")
        self.assertEqual(text[offsets[0, 3, 0]:offsets[0, 3, 1]], "nghiên cứu")

    def test_b05_textcnn_padding_invariance(self):
        import torch

        torch.manual_seed(0)
        model = SentenceTextCNNDetector(vocab_size=32, embed_dim=16, kernels=(2, 3, 4), num_filters=8, num_tags=3, dropout=0.0)
        model.eval()
        s1, s2 = [3, 5, 7, 9, 11], [4, 6, 8, 0, 0]
        x_small = torch.tensor([[s1, s2]], dtype=torch.long)
        mask_small = torch.tensor([[1, 1]], dtype=torch.bool)
        x_big = torch.zeros((2, 4, 13), dtype=torch.long)
        x_big[0, 0, :5] = torch.tensor(s1)
        x_big[0, 1, :3] = torch.tensor([4, 6, 8])
        x_big[1, :, :] = 15
        mask_big = torch.zeros((2, 4), dtype=torch.bool)
        mask_big[0, :2] = True
        mask_big[1, :4] = True
        with torch.no_grad():
            e1, _, _ = model(x_small, mask_small)
            e2, _, _ = model(x_big, mask_big)
        self.assertLess(float((e1[0, :2] - e2[0, :2]).abs().max().item()), 1e-5)

    def test_b06_and_a08_foreign_script_and_missing_human_ids(self):
        self.assertEqual(detect_corrupt_record_reason("Hợp tác hợp동 nghiên cứu."), "foreign_script_leak")
        self.assertEqual(detect_corrupt_record_reason("Tài liệu văn헌 khoa học."), "foreign_script_leak")
        self.assertEqual(detect_corrupt_record_reason("Lựa chọn опション mới."), "foreign_script_leak")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({"seen_models": ["m1"], "unseen_models": []}), encoding="utf-8")
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [{"document_id": "d1", "text": "Thiếu sha và chunk."}])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"document_id": "d2", "pdf_sha256": "s2", "chunk_id": "c2", "text": "Ok."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"document_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3", "text": "Ok."}])
            cf_path = root / "cf.jsonl"
            _write_jsonl(cf_path, [])
            rep = audit_dataset_integrity(plan_path=plan_path, human_splits_dir=splits_dir, counterfactual_file=cf_path)
            self.assertFalse(rep["passed"])
            self.assertTrue(any("pdf_sha256" in x for x in rep["issues"]))
            self.assertTrue(any("chunk_id" in x for x in rep["issues"]))

    def test_a02_multiseed_document_bootstrap_and_macro_f1_parity(self):
        import numpy as np

        cm = np.zeros((3, 3), dtype=np.int64)
        cm[0, 0] = 1
        cm[0, 2] = 1
        self.assertAlmostEqual(float(_macro_f1_from_cm(cm)), 1.0 / 3.0, places=6)

        docs_a = {
            0: {
                "d1": {"y_true": [0, 1, 2], "y_pred": [0, 1, 2]},
                "d2": {"y_true": [0, 1, 2], "y_pred": [0, 1, 2]},
            },
            1: {
                "d1": {"y_true": [0, 1, 2], "y_pred": [0, 1, 0]},
                "d2": {"y_true": [0, 1, 2], "y_pred": [0, 1, 2]},
            },
        }
        docs_b = {
            0: {
                "d1": {"y_true": [0, 1, 2], "y_pred": [1, 2, 0]},
                "d2": {"y_true": [0, 1, 2], "y_pred": [0, 2, 1]},
            },
            1: {
                "d1": {"y_true": [0, 1, 2], "y_pred": [0, 2, 1]},
                "d2": {"y_true": [0, 1, 2], "y_pred": [1, 0, 2]},
            },
        }
        res = paired_multiseed_document_bootstrap_pvalue(docs_a, docs_b, n_resamples=200, seed=42)
        self.assertEqual(res["n_seeds"], 2)
        self.assertEqual(res["n_pairs"], 2)
        # Seed 0: A=1.0, B=1/6; Seed 1: A=37/45, B=1/3 -> mean delta = (41/45 - 1/4) = 119/180
        self.assertAlmostEqual(res["delta_mean"], 119.0 / 180.0, places=5)

        bad_b = {0: {"d1": {"y_true": [1, 1, 2], "y_pred": [0, 1, 2]}, "d2": {"y_true": [0, 1, 2], "y_pred": [0, 1, 2]}}}
        with self.assertRaises(ValueError):
            paired_multiseed_document_bootstrap_pvalue({0: docs_a[0]}, bad_b, n_resamples=50)

    def test_c01_document_sentence_key_alignment_and_bootstrap(self):
        def _mk(sid: str, did: str, yt: list[int], yp: list[int]) -> EvaluationSample:
            return EvaluationSample(
                sample_id=sid,
                document_id=did,
                split="test",
                topic="cs",
                generator_family="m1",
                intervention_type="p_light",
                sentence_texts=[f"s{i}" for i in range(len(yt))],
                sentence_lengths=[10 for _ in yt],
                true_labels=yt,
                predicted_labels=yp,
                probabilities=[[0.8, 0.1, 0.1] for _ in yt],
            )

        s_a1 = _mk("p_z", "d1", [0, 1], [0, 1])
        s_a2 = _mk("p_a", "d1", [2, 0], [2, 0])
        s_b1 = _mk("p_a", "d1", [2, 0], [1, 0])
        s_b2 = _mk("p_z", "d1", [0, 1], [0, 0])
        s_c1 = _mk("p_2", "d2", [1, 2], [1, 2])
        s_c2 = _mk("p_2", "d2", [1], [1])  # simulates 1 dropped trailing sentence on one system

        rep_a = build_eval_report(
            samples=[s_a1, s_a2, s_c1],
            sample_patterns={},
            sample_pred_ratios={},
            checkpoint_label="a",
            split="test",
            encoder_model="e1",
            truncated_count=0,
            data_manifest={},
        )
        rep_b = build_eval_report(
            samples=[s_b1, s_b2, s_c2],
            sample_patterns={},
            sample_pred_ratios={},
            checkpoint_label="b",
            split="test",
            encoder_model="e2",
            truncated_count=1,
            data_manifest={},
        )
        self.assertEqual(rep_a["per_document_predictions"]["d1"]["keys"], ["p_a#0", "p_a#1", "p_z#0", "p_z#1"])
        self.assertEqual(rep_a["per_document_predictions"]["d1"]["keys"], rep_b["per_document_predictions"]["d1"]["keys"])
        res = paired_multiseed_document_bootstrap_pvalue(
            {42: rep_a["per_document_predictions"]},
            {42: rep_b["per_document_predictions"]},
            n_resamples=100,
            seed=42,
        )
        self.assertEqual(res["n_pairs"], 2)
        self.assertGreater(res["delta_mean"], 0.0)

    def test_c03_c04_scripts_and_casefold_canonical_dedup(self):
        self.assertEqual(detect_corrupt_record_reason("Bốn biến đều nhỏกว่า 0,05."), "foreign_script_leak")
        self.assertEqual(detect_corrupt_record_reason("Văn bản có chữ नमस्ते xen vào."), "foreign_script_leak")
        self.assertEqual(detect_corrupt_record_reason("Đoạn văn có chữ مرحبا bên trong."), "foreign_script_leak")
        self.assertEqual(canonical_compare_key("Phân tích Web và “AI”"), canonical_compare_key('phân tích web và "ai"'))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [{
                "document_id": "d1", "pdf_sha256": "s1", "chunk_id": "c1", "section_id": "sec1", "source_start": 0,
                "text": "Hệ thống Web hoạt động ổn định. Câu hai người viết. Câu ba người viết.",
                "sentences": ["Hệ thống Web hoạt động ổn định.", "Câu hai người viết.", "Câu ba người viết."],
            }])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [{"document_id": "dd", "pdf_sha256": "sd", "chunk_id": "cd", "text": "Dev."}])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [{"document_id": "dt", "pdf_sha256": "st", "chunk_id": "ct", "text": "Test."}])

            cf_in = root / "cf_in.jsonl"
            cf_out = root / "cf_out.jsonl"
            _write_jsonl(cf_in, [
                {
                    "split": "train", "source_chunk_id": "c1", "model_name": "m1", "label_type": "P",
                    "intervention_type": "p_light",
                    "text": "hệ thống web hoạt động ổn định. Câu hai người viết. Câu ba người viết.",
                    "sentences": [{"text": "hệ thống web hoạt động ổn định."}, {"text": "Câu hai người viết."}, {"text": "Câu ba người viết."}],
                },
                {
                    "split": "train", "source_chunk_id": "c1", "model_name": "m1", "label_type": "P",
                    "intervention_type": "p_medium", "text": "Văn bản có chữ กว่า xen vào.",
                },
            ])
            st = sanitize_counterfactual_file(cf_in, cf_out, human_splits_dir=splits_dir)
            self.assertEqual(st["total_output"], 0)
            self.assertEqual(st["dropped_corrupt_by_reason"].get("unchanged_from_human"), 1)
            self.assertEqual(st["dropped_corrupt_by_reason"].get("foreign_script_leak"), 1)

            # Verify Hybrid rejects internal case-only repeats (e.g. Web vs web)
            cf_hyb = root / "cf_hyb.jsonl"
            _write_jsonl(cf_hyb, [
                {
                    "split": "train", "source_passage_id": "c1", "model_name": "m1",
                    "intervention_type": "p_light", "generator_family": "openai",
                    "text": "Hệ thống web hoạt động ổn định. Câu P mới khác hẳn.",
                    "sentences": [{"text": "Hệ thống web hoạt động ổn định."}, {"text": "Câu P mới khác hẳn."}],
                },
            ])
            hyb_rows = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_hyb],
                include_multi_boundary=True,
                include_hp_single_boundary=True,
            )
            for r in hyb_rows:
                keys = [canonical_compare_key(s["text"] if isinstance(s, dict) else s) for s in r["sentences"]]
                self.assertEqual(len(keys), len(set(keys)))

    def test_d01_d04_d05_quant_cache_and_paper_formatting(self):
        import contextlib
        import io
        import numpy as np
        from scripts.run_stage4_experiments import main as stage4_main
        from src.training.gips_pipeline import _read_module_bases_metadata, _save_module_bases_npz

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) D01: NPZ metadata distinguishes quantization / config
            npz_path = root / "mod_bf16.npz"
            eye = np.eye(16, 4, dtype=np.float32)
            _save_module_bases_npz(
                npz_path,
                eye,
                {"layer.0.q_proj": eye},
                metadata={"encoder_model": "Qwen/Qwen2.5-3B", "quantization": "bf16"},
            )
            meta = _read_module_bases_metadata(npz_path)
            self.assertEqual(meta, {"encoder_model": "Qwen/Qwen2.5-3B", "quantization": "bf16"})

            # 2) D01: run_stage4_experiments dry-run passes distinct bf16 vs nf4 module cache paths
            repo_root = Path(__file__).resolve().parent.parent
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = stage4_main([
                    "--profile", "gcp_full_qwen3b",
                    "--plan", str(repo_root / "configs" / "generation_plan_5seen_9unseen_vllm.json"),
                    "--output-root", str(root / "qwen_out"),
                    "--skip-geometry",
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            out_txt = buf.getvalue()
            self.assertIn("module_bases_r16_uncentered_dir_bf16.npz", out_txt)
            self.assertIn("module_bases_r16_uncentered_dir_nf4.npz", out_txt)

            # 3) D04 & D05: dynamic bootstrap_resamples label + \resizebox{\textwidth}{!}
            plan_path = root / "plan.json"
            unseen = ["g1", "g2"]
            plan_path.write_text(json.dumps({"seen_models": ["m1"], "unseen_models": unseen, "cross_version_models": []}), encoding="utf-8")
            study_root = root / "study"
            for mode, val in [("dora", 0.70), ("gips_dora_soft", 0.80)]:
                rdir = study_root / "qwen25_3b" / "runs" / f"{mode}_s42"
                (rdir / "eval").mkdir(parents=True, exist_ok=True)
                (rdir / "training_manifest.json").write_text(json.dumps({
                    "config": {
                        "encoder_model": "Qwen/Qwen2.5-3B", "adapter_mode": mode,
                        "gips_reg_lambda": 0.5 if mode == "gips_dora_soft" else 0.0,
                        "quantization": "bf16", "center_gips": False, "adapt_backbone_layers": 4, "seed": 42,
                    }
                }), encoding="utf-8")
                (rdir / "eval" / "eval_report.json").write_text(json.dumps(
                    _make_fake_eval_report(encoder_model="Qwen/Qwen2.5-3B", overall_f1=val, unseen_scores={g: val for g in unseen})
                ), encoding="utf-8")
            payload = aggregate_study(study_root=study_root, plan_path=plan_path, bootstrap_resamples=100, seed=42)
            self.assertEqual(payload["bootstrap_resamples"], 100)
            md = (study_root / "PAPER_FINAL_TABLES.md").read_text(encoding="utf-8")
            tex = (study_root / "PAPER_FINAL_TABLES.tex").read_text(encoding="utf-8")
            self.assertIn("100 resamples", md)
            self.assertIn("100 resamples", tex)
            self.assertIn("\\resizebox{\\textwidth}{!}", tex)

    def test_e01_e02_e03_strict_cache_metadata_resume_guard_and_nfkc(self):
        import numpy as np
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
        from src.training.gips_pipeline import _read_module_bases_metadata, _save_module_bases_npz

        # E03: NFKC + casefold equivalence (ellipsis vs three dots)
        self.assertEqual(canonical_compare_key("Thử nghiệm… Kết thúc."), canonical_compare_key("thử nghiệm... kết thúc."))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = root / "tiny_bert"
            enc_dir.mkdir(parents=True, exist_ok=True)
            vocab = {"[PAD]": 0, "[UNK]": 1, "câu": 2, "một": 3, "hai": 4, "hệ": 5, "thống": 6, "mới": 7}
            tb = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
            tb.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tb, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(enc_dir)
            BertModel(BertConfig(
                vocab_size=len(vocab), hidden_size=16, num_hidden_layers=2,
                num_attention_heads=4, intermediate_size=32, max_position_embeddings=64,
            )).save_pretrained(enc_dir)

            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {"document_id": "d1", "pdf_sha256": "s1", "chunk_id": "c1", "text": "câu một hai", "sentences": ["câu một hai"]},
                {"document_id": "d2", "pdf_sha256": "s2", "chunk_id": "c2", "text": "hệ thống mới", "sentences": ["hệ thống mới"]},
                {"document_id": "d5", "pdf_sha256": "s5", "chunk_id": "c5", "text": "một hai mới", "sentences": ["một hai mới"]},
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [
                {"document_id": "d3", "pdf_sha256": "s3", "chunk_id": "c3", "text": "câu một mới", "sentences": ["câu một mới"]},
            ])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [
                {"document_id": "d4", "pdf_sha256": "s4", "chunk_id": "c4", "text": "câu một hai", "sentences": ["câu một hai"]},
            ])
            cf_file = root / "cf.jsonl"
            _write_jsonl(cf_file, [
                {"record_id": "p1", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "label_type": "P", "label_id": 1, "model_name": "m1", "generator_family": "m1", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "hệ một hai", "sentences": [{"text": "hệ một hai"}]},
                {"record_id": "g1", "split": "train", "source_passage_id": "c2", "source_document_id": "d2", "label_type": "G", "label_id": 2, "model_name": "m1", "generator_family": "m1", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "câu thống mới", "sentences": [{"text": "câu thống mới"}]},
                {"record_id": "p2", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "label_type": "P", "label_id": 1, "model_name": "m2", "generator_family": "m2", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "câu thống hai", "sentences": [{"text": "câu thống hai"}]},
                {"record_id": "g2", "split": "train", "source_passage_id": "c5", "source_document_id": "d5", "label_type": "G", "label_id": 2, "model_name": "m2", "generator_family": "m2", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "hệ một mới", "sentences": [{"text": "hệ một mới"}]},
                {"record_id": "pd", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "label_type": "P", "label_id": 1, "model_name": "m1", "generator_family": "m1", "intervention_type": "p_light", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "hệ một mới", "sentences": [{"text": "hệ một mới"}]},
                {"record_id": "gd", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "label_type": "G", "label_id": 2, "model_name": "m2", "generator_family": "m2", "intervention_type": "g_independent", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "câu hệ mới", "sentences": [{"text": "câu hệ mới"}]},
            ])

            # E01: metadata-less module cache must be rejected & recomputed
            no_meta_npz = root / "no_meta_mod.npz"
            eye = np.eye(16, 2, dtype=np.float32)
            _save_module_bases_npz(no_meta_npz, eye, {
                "layer.1.attention.self.query": eye,
                "layer.1.attention.self.key": eye,
                "layer.1.attention.self.value": eye,
            }, metadata=None)
            self.assertIsNone(_read_module_bases_metadata(no_meta_npz))

            run_out = root / "run_e01"
            manifest = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                encoder_model=str(enc_dir),
                output_dir=run_out,
                rank=2,
                batch_size=2,
                epochs=1,
                patience=1,
                device_name="cpu",
                evaluate_test=False,
                adapt_backbone_layers=1,
                adapter_mode="gips_dora_soft",
                layer_aligned_gips=True,
                gips_module_bases_path=no_meta_npz,
            )
            self.assertNotIn("reused_gips_module_bases", manifest["geometry_analysis"])
            self.assertIn("train_pair_fingerprint", manifest["config"])
            self.assertIsNotNone(_read_module_bases_metadata(no_meta_npz))

            # E02: resuming in same output_dir with mismatched quantization or rank must fail closed
            with self.assertRaises(ValueError) as ctx:
                train_gips_dora(
                    human_splits_dir=splits_dir,
                    counterfactual_files=[cf_file],
                    encoder_model=str(enc_dir),
                    output_dir=run_out,
                    rank=2,
                    batch_size=2,
                    epochs=2,
                    patience=1,
                    device_name="cpu",
                    evaluate_test=False,
                    adapt_backbone_layers=1,
                    adapter_mode="gips_dora_soft",
                    layer_aligned_gips=True,
                    quantization="bf16",
                    resume=True,
                )
            self.assertIn("quantization", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
