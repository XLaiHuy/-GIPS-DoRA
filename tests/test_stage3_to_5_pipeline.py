import json
import gzip
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_detector import compute_windowdiff, evaluate_checkpoint, render_eval_markdown
from scripts.analyze_gips_geometry import main as geom_main
from scripts.run_stage4_experiments import (
    _package_reports_zip,
    aggregate_paper_results,
    build_profile_jobs,
    main as runner_main,
)
from src.models.detector import GIPSDoRADetector
from src.models.heads import SentenceAttentionPooling
from src.counterfactual.claims import CLAIM_EXTRACTOR_VERSION, SEMANTIC_REPRESENTATION_VERSION
from src.counterfactual.hybrid import HybridSequenceSynthesizer
from src.counterfactual.prompts import GENERATION_PROMPT_VERSION, PROMPT_TEMPLATE_VERSION
from src.training.gips_pipeline import load_split_examples, load_text_pipeline, train_gips_dora


def _create_tiny_encoder(target_dir: Path) -> Path:
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    words = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "câu", "một", "hai", "ba", "bốn", "năm", "học", "thuật", "nghiên",
        "cứu", "phân", "tích", "mô", "hình", "dữ", "liệu", "bài", "báo",
        "kết", "quả", "thực", "nghiệm", "hệ", "thống", ".", ",", "!", "?",
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)

    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tok_backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    tokenizer.save_pretrained(target_dir)

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    model = BertModel(config)
    model.save_pretrained(target_dir)
    return target_dir


def _build_synthetic_dataset(root: Path) -> tuple[Path, Path, Path]:
    splits_dir = root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    cf_file = root / "cf.jsonl"
    hyb_file = root / "hyb.jsonl"

    cf_rows = []
    vocab_pool = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    for sp, model_a, model_b in (
        ("train", "seen_m1", "seen_m2"),
        ("dev", "seen_m1", "seen_m2"),
        ("test", "unseen_m1", "unseen_m2"),
    ):
        human_rows = []
        for idx in range(1, 7):
            doc_id = f"d_{sp}_{idx}"
            cid = f"c_{sp}_{idx}"
            w0 = vocab_pool[(idx + 0) % len(vocab_pool)]
            w1 = vocab_pool[(idx + 1) % len(vocab_pool)]
            w2 = vocab_pool[(idx + 2) % len(vocab_pool)]
            h_sents = [
                f"câu một nghiên cứu {w0} {w1}.",
                f"câu hai phân tích {w1} {w2}.",
                f"câu ba kết quả {w2} {w0}.",
            ]
            human_rows.append({
                "chunk_id": cid,
                "document_id": doc_id,
                "split": sp,
                "topic_cluster": "computer_science",
                "text": " ".join(h_sents),
                "sentences": h_sents,
            })
            for m_idx, model_name in enumerate((model_a, model_b)):
                pw0 = vocab_pool[(idx + m_idx + 3) % len(vocab_pool)]
                pw1 = vocab_pool[(idx + m_idx + 4) % len(vocab_pool)]
                pw2 = vocab_pool[(idx + m_idx + 5) % len(vocab_pool)]
                p_sents = [
                    f"câu một mô hình {pw0} {w0}.",
                    f"câu hai dữ liệu {pw1} {w1}.",
                    f"câu ba hệ thống {pw2} {w2}.",
                ]
                cf_rows.append({
                    "record_id": f"p_{sp}_{idx}_{m_idx}",
                    "source_passage_id": cid,
                    "source_document_id": doc_id,
                    "split": sp,
                    "label_type": "P",
                    "label_id": 1,
                    "intervention_type": "p_light",
                    "generator_family": model_name,
                    "model_name": model_name,
                    "topic_cluster": "computer_science",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(p_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 6, "label_id": 1} for i, st in enumerate(p_sents)],
                    "sentence_count": len(p_sents),
                    "approx_tokens": 18,
                })
                gw0 = vocab_pool[(idx + m_idx + 6) % len(vocab_pool)]
                gw1 = vocab_pool[(idx + m_idx + 7) % len(vocab_pool)]
                g_sents = [
                    f"câu bốn bài báo {gw0} {pw0}.",
                    f"câu năm thực nghiệm {gw1} {pw1}.",
                ]
                cf_rows.append({
                    "record_id": f"g_{sp}_{idx}_{m_idx}",
                    "source_passage_id": cid,
                    "source_document_id": doc_id,
                    "split": sp,
                    "label_type": "G",
                    "label_id": 2,
                    "intervention_type": "g_independent",
                    "generator_family": model_name,
                    "model_name": model_name,
                    "topic_cluster": "computer_science",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(g_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 6, "label_id": 2} for i, st in enumerate(g_sents)],
                    "sentence_count": len(g_sents),
                    "approx_tokens": 12,
                })
        with gzip.open(splits_dir / f"{sp}.jsonl.gz", "wt", encoding="utf-8") as stream:
            for row in human_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n", encoding="utf-8")
    hybrids = HybridSequenceSynthesizer(seed=42).synthesize(
        human_splits_dir=splits_dir,
        counterfactual_files=[cf_file],
        include_multi_boundary=True,
    )
    hyb_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hybrids) + "\n", encoding="utf-8")
    return splits_dir, cf_file, hyb_file


class Stage3To5PipelineTests(unittest.TestCase):
    def test_hybrid_generator_model_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir, cf_file, hyb_file = _build_synthetic_dataset(root)
            examples, manifest = load_split_examples(
                splits_dir,
                [cf_file],
                hybrid_files=[hyb_file],
                evaluate_test=True,
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1"],
            )
            test_hybrids = [ex for ex in examples["test"] if ex.intervention_type == "hybrid"]
            self.assertGreater(len(test_hybrids), 0)
            self.assertEqual({ex.model_name for ex in test_hybrids}, {"unseen_m1"})
            self.assertEqual(manifest["generator_heldout_test"], True)

    def test_checkpoint_per_epoch_resume_cache_and_eval_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = _create_tiny_encoder(root / "tiny_enc")
            splits_dir, cf_file, hyb_file = _build_synthetic_dataset(root)
            out_dir = root / "run_resume"

            manifest_e1 = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1", "unseen_m2"],
                encoder_model=str(enc_dir),
                output_dir=out_dir,
                rank=4,
                batch_size=4,
                epochs=1,
                max_length=64,
                patience=5,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                balance_classes=True,
                adapter_mode="gips_dora",
                cache_frozen_features=True,
            )
            self.assertTrue((out_dir / "checkpoint.pt").is_file())
            self.assertTrue((out_dir / "latest_checkpoint.pt").is_file())
            self.assertEqual(len(manifest_e1["history"]), 1)

            manifest_e3 = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1", "unseen_m2"],
                encoder_model=str(enc_dir),
                output_dir=out_dir,
                rank=4,
                batch_size=4,
                epochs=3,
                max_length=64,
                patience=5,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                balance_classes=True,
                adapter_mode="gips_dora",
                resume=True,
                cache_frozen_features=True,
            )
            self.assertEqual([h["epoch"] for h in manifest_e3["history"]], [1, 2, 3])
            self.assertTrue(manifest_e3["completed"])

            # Verify weights_only=True loader works cleanly
            pipe = load_text_pipeline(out_dir / "checkpoint.pt", device="cpu")
            pred = pipe.predict_passage(["câu một nghiên cứu.", "câu hai phân tích."])
            self.assertEqual(len(pred["sentences"]), 2)

            # Verify cached vs uncached 3-epoch fresh-run parity
            out_cached_fresh = root / "run_cached_fresh"
            manifest_cached_fresh = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1", "unseen_m2"],
                encoder_model=str(enc_dir),
                output_dir=out_cached_fresh,
                rank=4,
                batch_size=4,
                epochs=3,
                max_length=64,
                patience=5,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                balance_classes=True,
                adapter_mode="gips_dora",
                cache_frozen_features=True,
            )
            out_uncached = root / "run_uncached"
            manifest_uncached = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1", "unseen_m2"],
                encoder_model=str(enc_dir),
                output_dir=out_uncached,
                rank=4,
                batch_size=4,
                epochs=3,
                max_length=64,
                patience=5,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                balance_classes=True,
                adapter_mode="gips_dora",
                cache_frozen_features=False,
            )
            self.assertEqual(manifest_uncached["best_epoch"], manifest_cached_fresh["best_epoch"])
            self.assertAlmostEqual(
                manifest_uncached["best_dev_macro_f1"],
                manifest_cached_fresh["best_dev_macro_f1"],
                places=3,
            )

            # Verify Stage 5 evaluate_detector CLI logic end-to-end
            report = evaluate_checkpoint(
                checkpoint_path=out_dir / "checkpoint.pt",
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                split="test",
                generator_models=["unseen_m1", "unseen_m2"],
                batch_size=4,
                device="cpu",
                drop_truncated_sentences=True,
            )
            eval_dir = out_dir / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            md = render_eval_markdown(report)
            (eval_dir / "EVAL_REPORT.md").write_text(md, encoding="utf-8")

            self.assertIn("overall", report)
            self.assertEqual(set(report["per_generator_ood"].keys()), {"unseen_m1", "unseen_m2"})
            self.assertIn("p_light", report["per_intervention_tier"])
            self.assertIn("g_independent", report["per_intervention_tier"])
            self.assertIn("overall", report["hybrid_segmentation"])
            self.assertIn("exact_boundary_f1", report["hybrid_segmentation"]["overall"])
            self.assertIn("windowdiff", report["hybrid_segmentation"]["overall"])
            self.assertIn("ai_ratio_g_mae", report["hybrid_segmentation"]["overall"])
            self.assertIn("Per-Generator OOD Breakdown", md)
            self.assertIn("Hybrid Boundary Segmentation", md)

            # Verify WindowDiff edge & mismatch math
            self.assertEqual(compute_windowdiff([0, 0, 2, 2], [0, 0, 2, 2]), 0.0)
            self.assertGreater(compute_windowdiff([0, 0, 2, 2], [0, 2, 0, 2]), 0.0)

            # Verify experiment summary aggregator works with training_manifest + eval_report
            runs_parent = root / "agg_test"
            sample_run = runs_parent / "runs" / "sample"
            sample_run.mkdir(parents=True, exist_ok=True)
            (sample_run / "training_manifest.json").write_text(json.dumps(manifest_e3), encoding="utf-8")
            (sample_run / "eval").mkdir(parents=True, exist_ok=True)
            (sample_run / "eval" / "eval_report.json").write_text(json.dumps(report), encoding="utf-8")
            summary = aggregate_paper_results(runs_parent)
            self.assertEqual(len(summary["groups"]), 1)
            self.assertTrue((runs_parent / "PAPER_RESULTS_SUMMARY.md").is_file())

    def test_truncation_guard_drops_overflow_sentences_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = _create_tiny_encoder(root / "tiny_enc")
            splits_dir = root / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            cf_file = root / "cf.jsonl"

            # Note: use only known vocab tokens so each sentence has >=6 tokens
            long_sents = [
                "câu một nghiên cứu phân tích alpha beta.",
                "câu hai mô hình dữ liệu gamma delta.",
                "câu ba hệ thống thực nghiệm epsilon zeta.",
                "câu bốn bài báo kết quả eta theta.",
                "câu năm nghiên cứu phân tích alpha beta.",
            ]
            short_h = ["câu một alpha.", "câu hai beta."]
            short_g = ["câu ba kết quả gamma delta.", "câu bốn thực nghiệm epsilon zeta."]
            for sp in ("train", "dev", "test"):
                with gzip.open(splits_dir / f"{sp}.jsonl.gz", "wt", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "chunk_id": f"c_{sp}",
                        "document_id": f"d_{sp}",
                        "split": sp,
                        "text": " ".join(short_h),
                        "sentences": short_h,
                    }, ensure_ascii=False) + "\n")

            cf_rows = []
            for sp in ("train", "dev", "test"):
                cf_rows.append({
                    "record_id": f"p_{sp}",
                    "source_passage_id": f"c_{sp}",
                    "source_document_id": f"d_{sp}",
                    "split": sp,
                    "label_type": "P",
                    "label_id": 1,
                    "intervention_type": "p_light",
                    "generator_family": "m1",
                    "model_name": "m1",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(long_sents),
                    "sentences": long_sents,
                    "sentence_count": len(long_sents),
                })
                cf_rows.append({
                    "record_id": f"g_{sp}",
                    "source_passage_id": f"c_{sp}",
                    "source_document_id": f"d_{sp}",
                    "split": sp,
                    "label_type": "G",
                    "label_id": 2,
                    "intervention_type": "g_independent",
                    "generator_family": "m2",
                    "model_name": "m2",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(short_g),
                    "sentences": short_g,
                    "sentence_count": len(short_g),
                })
            cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                train_gips_dora(
                    human_splits_dir=splits_dir,
                    counterfactual_files=[cf_file],
                    encoder_model=str(enc_dir),
                    output_dir=root / "fail_trunc",
                    rank=4,
                    batch_size=2,
                    epochs=1,
                    max_length=16,
                    patience=2,
                    seed=42,
                    device_name="cpu",
                    drop_truncated_sentences=False,
                )

            ok_manifest = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                encoder_model=str(enc_dir),
                output_dir=root / "ok_trunc",
                rank=4,
                batch_size=2,
                epochs=1,
                max_length=16,
                patience=2,
                seed=42,
                device_name="cpu",
                drop_truncated_sentences=True,
                cache_frozen_features=True,
            )
            self.assertGreater(ok_manifest["truncated_examples"]["train"], 0)
            self.assertTrue(ok_manifest["completed"])

    def test_evaluation_metrics_fallback_accuracy(self):
        from src.evaluation.metrics import average_precision_score, roc_auc_score

        self.assertAlmostEqual(roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]), 1.0)
        self.assertAlmostEqual(roc_auc_score([1, 1, 0, 0], [0.1, 0.2, 0.3, 0.4]), 0.0)
        self.assertAlmostEqual(roc_auc_score([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(average_precision_score([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), 5.0 / 6.0)

    def test_vectorized_pooling_and_decode_flag_parity(self):
        import torch
        import torch.nn.functional as F

        torch.manual_seed(7)
        pooler = SentenceAttentionPooling(hidden_dim=16)
        tokens = torch.randn((2, 12, 16), requires_grad=True)
        spans = [[(0, 3), (3, 7), (7, 12)], [(0, 4), (9, 9)]]
        vec_out = pooler(tokens, spans)

        ref_out = torch.zeros_like(vec_out)
        for b, item_spans in enumerate(spans):
            for s_idx, (start, end) in enumerate(item_spans):
                if start >= end:
                    continue
                st = tokens[b, start:end]
                w = F.softmax(pooler.attn_net(st), dim=0)
                ref_out[b, s_idx] = (st * w).sum(dim=0)

        self.assertTrue(torch.allclose(vec_out, ref_out, atol=1e-5))
        vec_out.sum().backward()
        self.assertIsNotNone(tokens.grad)
        self.assertTrue(torch.isfinite(tokens.grad).all())

        det = GIPSDoRADetector(hidden_dim=16, rank=4, num_tags=3, adapter_mode="lora").eval()
        det_tokens = torch.randn((2, 10, 16))
        det_spans = [[(0, 4), (4, 10)], [(0, 5), (5, 9)]]
        labels = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)
        mask = torch.ones((2, 2), dtype=torch.bool)
        with torch.no_grad():
            out_train = det(det_tokens, det_spans, labels=labels, mask=mask, decode=False)
            out_eval = det(det_tokens, det_spans, labels=labels, mask=mask, decode=True)
        self.assertEqual(out_train.predictions, [])
        self.assertEqual(len(out_eval.predictions), 2)
        self.assertAlmostEqual(float(out_train.loss.detach()), float(out_eval.loss.detach()), places=6)

    def test_skip_gips_for_non_gips_basis_reuse_grad_accum_and_geom_sweep(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = _create_tiny_encoder(root / "tiny_enc")
            splits_dir, cf_file, hyb_file = _build_synthetic_dataset(root)

            # 1. Single-pass multi-rank / multi-center geometry sweep
            geom_dir = root / "geom_sweep"
            rc = geom_main([
                "--encoder-model", str(enc_dir),
                "--human-splits-dir", str(splits_dir),
                "--counterfactual-files", str(cf_file),
                "--seen-models", "seen_m1", "seen_m2",
                "--unseen-models", "unseen_m1", "unseen_m2",
                "--ranks", "2", "4",
                "--centers", "centered", "uncentered",
                "--batch-size", "4",
                "--device", "cpu",
                "--output-dir", str(geom_dir),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((geom_dir / "GEOMETRY_SWEEP_SUMMARY.md").is_file())
            for label in ("centered", "uncentered"):
                for r in (2, 4):
                    self.assertTrue((geom_dir / f"r{r}_{label}" / "q_gips_basis.npy").is_file())

            # 2. Reuse q_gips_basis.npy + grad_accum_steps=2 + Warmup/Cosine + resume
            reused_basis = geom_dir / "r4_centered" / "q_gips_basis.npy"
            gips_out = root / "gips_reused"
            m1 = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                encoder_model=str(enc_dir),
                output_dir=gips_out,
                rank=4,
                batch_size=3,
                grad_accum_steps=2,
                epochs=1,
                max_length=64,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                adapter_mode="gips_dora",
                gips_basis_path=reused_basis,
                cache_frozen_features=True,
                lr_scheduler="cosine",
                warmup_ratio=0.1,
            )
            self.assertEqual(m1["geometry_analysis"]["reused_gips_basis"], str(reused_basis))
            self.assertTrue(np.allclose(np.load(gips_out / "gips_basis.npy"), np.load(reused_basis)))

            m2 = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                encoder_model=str(enc_dir),
                output_dir=gips_out,
                rank=4,
                batch_size=3,
                grad_accum_steps=2,
                epochs=2,
                max_length=64,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=True,
                adapter_mode="gips_dora",
                resume=True,
                cache_frozen_features=True,
                lr_scheduler="cosine",
                warmup_ratio=0.1,
            )
            self.assertEqual([h["epoch"] for h in m2["history"]], [1, 2])
            self.assertLess(m2["history"][1]["lr"], m2["history"][0]["lr"] + 1e-9)

            # 3. Standard DoRA skips GIPS SVD entirely
            dora_out = root / "dora_skip_gips"
            m_dora = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                encoder_model=str(enc_dir),
                output_dir=dora_out,
                rank=4,
                batch_size=4,
                epochs=1,
                max_length=64,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                adapter_mode="dora",
                cache_frozen_features=True,
            )
            self.assertEqual(m_dora["geometry_analysis"]["skipped_gips_svd_for_mode"], "dora")
            self.assertFalse((dora_out / "gips_basis.npy").exists())
            self.assertIsNone(m_dora["gips_basis_file"])

    def test_experiment_runner_dry_run_profiles(self):
        k_geom, k_train = build_profile_jobs("kaggle_pilot")
        k2_geom, k2_train = build_profile_jobs("kaggle_pilot_v2")
        g_geom, g_train = build_profile_jobs("gcp_full")
        self.assertEqual(len(k_geom), 1)
        self.assertEqual(len(k_train), 7)
        self.assertEqual(len(k2_geom), 1)
        self.assertEqual(len(k2_train), 4)
        self.assertEqual(len(g_geom), 1)
        self.assertEqual(len(g_train), 30)
        self.assertEqual(runner_main(["--profile", "kaggle_pilot", "--dry-run"]), 0)
        self.assertEqual(runner_main(["--profile", "kaggle_pilot_v2", "--dry-run"]), 0)
        self.assertEqual(runner_main(["--profile", "gcp_full", "--dry-run"]), 0)

    def test_experiment_runner_any_cwd_and_package_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                self.assertEqual(runner_main(["--profile", "kaggle_pilot", "--dry-run"]), 0)
            finally:
                os.chdir(old_cwd)

            out_root = Path(tmp) / "stage4_out"
            (out_root / "geometry" / "geom_r16_centered").mkdir(parents=True, exist_ok=True)
            (out_root / "geometry" / "geom_r16_centered" / "GEOMETRY_PROOF_REPORT.md").write_text("# Geom\n", encoding="utf-8")
            (out_root / "PAPER_RESULTS_SUMMARY.md").write_text("# Summary\n", encoding="utf-8")
            (out_root / "PAPER_RESULTS_SUMMARY.json").write_text("{}\n", encoding="utf-8")
            zpath = _package_reports_zip(out_root, "kaggle_pilot")
            self.assertTrue(zpath.is_file())
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("PAPER_RESULTS_SUMMARY.md", names)
                self.assertIn("geometry/geom_r16_centered/GEOMETRY_PROOF_REPORT.md", names)

    def test_adapter_inherits_base_layer_dtype_and_device(self):
        import torch
        import torch.nn as nn
        from src.models.dora import GIPSDoRALinear, LoRALinear, StandardDoRALinear, make_random_orthonormal_basis

        base = nn.Linear(8, 8).to(dtype=torch.float64)
        basis = make_random_orthonormal_basis(8, 2, seed=42, dtype=torch.float64)
        gips_adp = GIPSDoRALinear(8, 8, rank=2, a_gips=basis, base_layer=base)
        dora_adp = StandardDoRALinear(8, 8, rank=2, base_layer=base)
        lora_adp = LoRALinear(8, 8, rank=2, base_layer=base)
        for adp in (gips_adp, dora_adp, lora_adp):
            # Master trainable parameters stay in FP32 per B02 stability fix; outputs match input dtype
            self.assertEqual(adp.B.dtype, torch.float32)
            self.assertEqual(adp.B.device, base.weight.device)
            out = adp(torch.randn(2, 8, dtype=torch.float64))
            self.assertEqual(out.dtype, torch.float64)

    def test_gips_anchored_dora_soft_subspace_penalty_and_parity(self):
        import math
        import torch
        import torch.nn as nn
        from src.models.dora import (
            GIPSAnchoredDoRALinear,
            StandardDoRALinear,
            make_random_orthonormal_basis,
        )

        torch.manual_seed(0)
        base = nn.Linear(16, 16)
        q_gips = make_random_orthonormal_basis(16, 4, seed=42)
        adp = GIPSAnchoredDoRALinear(16, 16, rank=4, a_gips=q_gips, base_layer=base)
        std_adp = StandardDoRALinear(16, 16, rank=4, base_layer=base)

        # Zero penalty at init and matching Kaiming row-norm parity
        self.assertLess(float(adp.subspace_anchor_loss().detach()), 1e-6)
        row_norms = adp.A.detach().norm(p=2, dim=1)
        expected_norm = math.sqrt(1.0 / 3.0) * math.sqrt(16.0 / 16.0)
        # q_gips rows have unit L2 norm -> (1/sqrt(3)) * Q rows have L2 norm 1/sqrt(3)
        self.assertTrue(torch.allclose(row_norms, torch.full_like(row_norms, 1.0 / math.sqrt(3.0)), atol=1e-5))
        self.assertAlmostEqual(float(std_adp.A.detach().norm(p=2, dim=1).mean()), float(row_norms.mean()), delta=0.25)

        # In-subspace rotation M @ Q_gips keeps orthogonal drift == 0
        m_rot = torch.randn((4, 4))
        with torch.no_grad():
            adp.A.copy_(m_rot @ q_gips)
        self.assertLess(float(adp.subspace_anchor_loss().detach()), 1e-5)

        # Orthogonal drift produces strictly positive penalty
        ortho_vec = torch.randn(16)
        ortho_vec = ortho_vec - (ortho_vec @ q_gips.T) @ q_gips
        ortho_vec = ortho_vec / ortho_vec.norm().clamp_min(1e-6)
        with torch.no_grad():
            adp.A[0].add_(ortho_vec)
        self.assertGreater(float(adp.subspace_anchor_loss().detach()), 0.05)

        # Gradient flow through A, B, magnitude while Q_gips has no grad
        x = torch.randn((2, 5, 16))
        loss = adp(x).pow(2).mean() + adp.subspace_anchor_loss()
        loss.backward()
        self.assertIsNotNone(adp.A.grad)
        self.assertIsNotNone(adp.B.grad)
        self.assertIsNotNone(adp.magnitude.grad)
        self.assertFalse(adp.Q_gips.requires_grad)

    def test_layer_aligned_gips_soft_train_eval_reload(self):
        import numpy as np
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            enc_dir = _create_tiny_encoder(root / "tiny_enc")
            splits_dir, cf_file, hyb_file = _build_synthetic_dataset(root)
            out_dir = root / "soft_l2_run"

            manifest = train_gips_dora(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                train_generator_models=["seen_m1", "seen_m2"],
                test_generator_models=["unseen_m1", "unseen_m2"],
                encoder_model=str(enc_dir),
                output_dir=out_dir,
                rank=4,
                batch_size=4,
                epochs=2,
                max_length=64,
                seed=42,
                device_name="cpu",
                evaluate_test=False,
                center_gips=False,
                adapt_backbone_layers=2,
                adapter_mode="gips_dora_soft",
                gips_reg_lambda=0.1,
                layer_aligned_gips=True,
                balance_classes=True,
            )
            self.assertTrue(manifest["completed"])
            self.assertTrue(manifest["geometry_analysis"]["layer_aligned_gips"])
            npz_path = out_dir / "gips_module_bases.npz"
            self.assertTrue(npz_path.is_file())
            with np.load(npz_path) as data:
                self.assertIn("__head__", data.files)
                self.assertIn("__meta_json__", data.files)
                l0_mods = sorted(k for k in data.files if k.startswith("mod::layer.0."))
                l1_mods = sorted(k for k in data.files if k.startswith("mod::layer.1."))
                self.assertTrue(l0_mods and l1_mods)
                self.assertFalse(np.allclose(data[l0_mods[0]], data[l1_mods[0]]))
            self.assertIn("train_gips_anchor_loss", manifest["history"][0])

            # Reload checkpoint & verify load_text_pipeline + evaluate_checkpoint
            pipe = load_text_pipeline(out_dir / "checkpoint.pt", device="cpu")
            res = pipe.predict_passage(["câu một nghiên cứu alpha beta.", "câu hai phân tích beta gamma."])
            self.assertEqual(len(res["sentences"]), 2)

            report = evaluate_checkpoint(
                checkpoint_path=out_dir / "checkpoint.pt",
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                hybrid_files=[hyb_file],
                split="test",
                generator_models=["unseen_m1", "unseen_m2"],
                batch_size=4,
                device="cpu",
            )
            self.assertIn("overall", report)

    def test_clean_hybrid_synthesizer_removes_fixed_template_and_balances_hph(self):
        from collections import Counter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            cf_file = root / "cf.jsonl"

            human_rows = []
            cf_rows = []
            for idx in range(1, 7):
                cid = f"c_{idx}"
                doc_id = f"doc_{(idx - 1) // 3}"
                sec_id = f"sec_{(idx - 1) // 3}"
                h_sents = [f"câu một {idx}.", f"câu hai {idx}.", f"câu ba {idx}.", f"câu bốn {idx}."]
                human_rows.append({
                    "chunk_id": cid,
                    "document_id": doc_id,
                    "section_id": sec_id,
                    "source_start": idx * 100,
                    "source_spans": [{"page_index": idx}],
                    "split": "train",
                    "text": " ".join(h_sents),
                    "sentences": h_sents,
                })
                for tier in ("p_light", "p_medium", "p_heavy"):
                    p_sents = [f"sửa một {tier} {idx}.", f"sửa hai {tier} {idx}.", f"sửa ba {tier} {idx}.", f"sửa bốn {tier} {idx}."]
                    cf_rows.append({
                        "record_id": f"{tier}_{idx}",
                        "source_passage_id": cid,
                        "source_document_id": doc_id,
                        "split": "train",
                        "label_type": "P",
                        "intervention_type": tier,
                        "model_name": "seen_m1",
                        "completion_status": "complete",
                        "text": " ".join(p_sents),
                        "sentences": p_sents,
                    })
                g_sents = [f"sinh một {idx}.", f"sinh hai {idx}.", f"sinh ba {idx}.", f"sinh bốn {idx}."]
                cf_rows.append({
                    "record_id": f"g_{idx}",
                    "source_passage_id": cid,
                    "source_document_id": doc_id,
                    "split": "train",
                    "label_type": "G",
                    "intervention_type": "g_independent",
                    "model_name": "seen_m1",
                    "completion_status": "complete",
                    "text": " ".join(g_sents),
                    "sentences": g_sents,
                })

            with gzip.open(splits_dir / "train.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in human_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            for empty_sp in ("dev", "test"):
                with gzip.open(splits_dir / f"{empty_sp}.jsonl.gz", "wt", encoding="utf-8"):
                    pass
            cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n", encoding="utf-8")

            records = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
                include_multi_boundary=True,
            )
            pats = Counter(r["pattern"] for r in records)
            self.assertGreater(pats["H-P-H"], 6)
            self.assertGreater(pats["H-G"] + pats["G-H"], 0)
            hph_tiers = {r["hybrid_quality"].get("p_tier") for r in records if r["pattern"] == "H-P-H"}
            self.assertTrue(len(hph_tiers) >= 2, f"Expected multiple paraphrase tiers in H-P-H, got {hph_tiers}")
            hpgh_boundaries = {tuple(r["boundary_indices"]) for r in records if r["pattern"] == "H-P-G-H"}
            self.assertGreater(len(hpgh_boundaries), 1, f"H-P-G-H boundaries locked to constant: {hpgh_boundaries}")

    def test_slack_boundary_f1_never_exceeds_one(self):
        from src.evaluation.boundary import score_boundary_sequences

        # Many predicted boundaries clustered inside +/-1 of 1 true boundary must match 1-to-1
        scores = score_boundary_sequences(
            y_true_seqs=[[0, 0, 1, 1, 1, 0]],
            y_pred_seqs=[[0, 1, 0, 1, 0, 1]],
            slack_window=1,
        )
        self.assertGreaterEqual(scores["exact_boundary_f1"], 0.0)
        self.assertLessEqual(scores["exact_boundary_f1"], scores["slack_boundary_f1"])
        self.assertLessEqual(scores["slack_boundary_f1"], 1.0)
        self.assertLessEqual(scores["slack_boundary_precision"], 1.0)
        self.assertLessEqual(scores["slack_boundary_recall"], 1.0)

        nb_path = REPO_ROOT / "outputs" / "gips_dora_kaggle_pilot_v2.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(len(nb["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
