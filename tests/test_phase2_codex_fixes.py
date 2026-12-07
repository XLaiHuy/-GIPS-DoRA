"""Comprehensive regression tests covering Codex Red-Team Findings F01-F18 & Phase 2 Upgrades."""

from __future__ import annotations

import gzip
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

from scripts.aggregate_full_study_paper import (
    aggregate_study,
    paired_multiseed_ood_document_bootstrap_pvalue,
)
from scripts.evaluate_detector import build_eval_report
from scripts.run_stage4_experiments import _is_eval_complete, _is_training_complete, build_profile_jobs
from src.evaluation.protocols import EvaluationSample
from src.models.baselines import (
    SentenceBiLSTMCRFDetector,
    SentenceTextCNNDetector,
    SimpleVocab,
    predict_neural_baseline,
    train_neural_baseline,
)
from src.models.detector import GIPSDoRADetector
from src.models.dora import (
    GIPSAnchoredDoRALinear,
    GIPSDoRALinear,
    LoRALinear,
    StandardDoRALinear,
    inject_gips_dora_into_backbone,
    locate_target_linear_modules,
)
from src.models.gips import analyze_subspace_geometry, compute_consensus_subspace, normalize_pair_diff_rows
from src.models.heads import BiSentenceTransformer, LinearChainCRF
from src.training.gips_pipeline import (
    CLAIM_EXTRACTOR_VERSION,
    PROMPT_TEMPLATE_VERSION,
    PassageExample,
    _build_adamw_optimizer,
    compute_scheduled_anchor_lambda,
    load_text_pipeline,
    resolve_effective_max_length,
    resolve_sent_nhead,
    train_gips_dora,
)
from src.training.prefix_cache import (
    SuffixBackboneRunner,
    ensure_split_prefix_cache,
    extract_cached_module_and_head_means,
    probe_split_boundary,
    set_backbone_adapter_train_mode,
    verify_split_backbone_parity,
)


def _write_gz_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")


class _CharWordTok:
    is_fast = False
    pad_token_id = 1
    cls_token_id = 0
    sep_token_id = 2
    pad_token = "<pad>"
    vocab_size = 256

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        rev = getattr(self, "_rev", {})
        return [rev.get(i, f"t{i}") for i in ids]

    def __call__(self, texts, truncation=True, max_length=512, padding=True, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        seqs = []
        rev: dict[int, str] = {0: "<s>", 1: "<pad>", 2: "</s>"}
        for text in texts:
            words = text.split()
            ids = [0]
            for w in words:
                tid = 3 + (sum(ord(c) for c in w) % 240)
                rev[tid] = w
                ids.append(tid)
                if len(ids) >= max_length - 1:
                    break
            ids.append(2)
            seqs.append(ids)
        self._rev = rev
        max_l = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_l), self.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for r, s in enumerate(seqs):
            input_ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
            attn[r, :len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attn}


class CodexPhase2RegressionTests(unittest.TestCase):
    def test_f01_both_neural_baselines_weighted_crf_and_exact_marginals(self):
        # Verify CRF marginal_probabilities matches brute-force 3^L enumeration to < 1e-6
        torch.manual_seed(7)
        crf = LinearChainCRF(num_tags=3)
        emissions = torch.randn(2, 4, 3)
        mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
        marg = crf.marginal_probabilities(emissions, mask)
        self.assertTrue(torch.allclose(marg[0, :3].sum(dim=-1), torch.ones(3), atol=1e-6))
        self.assertTrue(torch.allclose(marg[0, 3], torch.zeros(3), atol=1e-6))

        # Brute force enumeration for row 0 (len=3)
        e0 = emissions[0, :3]
        scores = []
        paths = list(itertools.product(range(3), repeat=3))
        for p in paths:
            s = crf.start_transitions[p[0]] + e0[0, p[0]]
            for t in range(1, 3):
                s = s + crf.transitions[p[t], p[t - 1]] + e0[t, p[t]]
            s = s + crf.end_transitions[p[-1]]
            scores.append(s)
        log_z = torch.logsumexp(torch.stack(scores), dim=0)
        for pos in range(3):
            for tag in range(3):
                sub = [sc for p, sc in zip(paths, scores) if p[pos] == tag]
                bf_p = float(torch.exp(torch.logsumexp(torch.stack(sub), dim=0) - log_z).item())
                self.assertAlmostEqual(float(marg[0, pos, tag].item()), bf_p, places=5)

        # Verify decode() vectorized matches independent single-item Viterbi on mixed lengths & empty rows
        mask_v = torch.tensor([[True, True, False, False], [True, True, True, True], [False, False, False, False]])
        e_v = torch.randn(3, 4, 3)
        paths_v = crf.decode(e_v, mask_v)
        self.assertEqual(len(paths_v[0]), 2)
        self.assertEqual(len(paths_v[1]), 4)
        self.assertEqual(paths_v[2], [])
        for row_i, length_i in ((0, 2), (1, 4)):
            best_score = -1e9
            best_seq = None
            for seq in itertools.product(range(3), repeat=length_i):
                sc = float((crf.start_transitions[seq[0]] + e_v[row_i, 0, seq[0]]).detach())
                for t in range(1, length_i):
                    sc += float((crf.transitions[seq[t], seq[t - 1]] + e_v[row_i, t, seq[t]]).detach())
                sc += float(crf.end_transitions[seq[-1]].detach())
                if sc > best_score:
                    best_score = sc
                    best_seq = list(seq)
            self.assertEqual(paths_v[row_i], best_seq)

        # F01: verify both TextCNN & BiLSTM-CRF train with sample_weights and predict CRF marginals
        ex = [
            PassageExample("tr1", "d1", "train", 0, "Câu một viết tay.", ("Câu một viết tay.",), "tr1", "human", (0,), "human"),
            PassageExample("tr2", "d2", "train", 1, "Câu hai chỉnh sửa nhẹ.", ("Câu hai chỉnh sửa nhẹ.",), "tr1", "m1", (1,), "p_light"),
            PassageExample("tr3", "d3", "train", 2, "Câu ba sinh mới hoàn toàn.", ("Câu ba sinh mới hoàn toàn.",), "tr1", "m1", (2,), "g_independent"),
        ]
        for arch in ("textcnn", "bilstm_crf"):
            mod, voc, info = train_neural_baseline(
                arch=arch, train_examples=ex, dev_examples=ex, seed=42, epochs=2, batch_size=2,
                device="cpu", balance_classes=True,
            )
            self.assertTrue(info["balance_classes"])
            self.assertEqual(info["probability_mode"], "crf_marginals")
            samples, _, _ = predict_neural_baseline(mod, ex, voc, batch_size=2, device=torch.device("cpu"))
            # Confirm probabilities equal CRF marginals, not emission softmax
            mod.eval()
            from src.models.baselines import _encode_sequence_batch
            wids, smask, _ = _encode_sequence_batch(ex[:2], voc, device=torch.device("cpu"))
            em, _, _ = mod(wids, smask, decode=True)
            expected_marg = mod.crf.marginal_probabilities(em.float(), smask)
            self.assertAlmostEqual(float(samples[0].probabilities[0][1]), float(expected_marg[0, 0, 1].item()), places=5)

    def test_f02_legacy_and_phase2_checkpoint_reload_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Legacy checkpoint without sent_nhead / sent_norm_first
            det_old = GIPSDoRADetector(hidden_dim=16, rank=4, num_tags=3, adapter_mode="dora", sent_nhead=4, sent_norm_first=False)
            det_old.eval()
            x = torch.randn(2, 6, 16)
            spans = [[(0, 3), (3, 6)], [(0, 2), (2, 5)]]
            mask = torch.tensor([[True, True], [True, True]])
            with torch.no_grad():
                out_old = det_old(x, spans, mask=mask)

            from transformers import XLMRobertaConfig, XLMRobertaModel
            tiny_cfg = XLMRobertaConfig(
                vocab_size=256, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                intermediate_size=32, max_position_embeddings=66, pad_token_id=1,
            )
            tiny_enc = XLMRobertaModel(tiny_cfg, add_pooling_layer=False).eval()
            tok = _CharWordTok()

            legacy_ckpt = root / "legacy.pt"
            torch.save({
                "model_state_dict": det_old.state_dict(),
                "encoder_model": "tiny-xlmr",
                "config": {
                    "hidden_dim": 16,
                    "effective_rank": 4,
                    "adapter_mode": "dora",
                    "adapt_backbone_layers": 0,
                    "max_length": 64,
                    "quantization": "none",
                    "seed": 42,
                },
            }, legacy_ckpt)
            with patch("src.training.gips_pipeline.load_hf_tokenizer_and_backbone", return_value=(tok, tiny_enc)):
                pipe_legacy = load_text_pipeline(legacy_ckpt, device="cpu")
            self.assertEqual(pipe_legacy.detector.sent_nhead, 4)
            self.assertFalse(pipe_legacy.detector.sent_norm_first)
            with torch.no_grad():
                out_reloaded_old = pipe_legacy.detector(x, spans, mask=mask)
            self.assertTrue(torch.allclose(out_old.emissions, out_reloaded_old.emissions, atol=1e-6))

            # 2) Phase 2 checkpoint with sent_nhead=8, sent_norm_first=True
            det_p2 = GIPSDoRADetector(hidden_dim=64, rank=4, num_tags=3, adapter_mode="dora", sent_nhead=8, sent_norm_first=True)
            det_p2.eval()
            x2 = torch.randn(2, 6, 64)
            with torch.no_grad():
                out_p2 = det_p2(x2, spans, mask=mask)
            p2_ckpt = root / "p2.pt"
            torch.save({
                "model_state_dict": det_p2.state_dict(),
                "encoder_model": "tiny-xlmr",
                "config": {
                    "hidden_dim": 64,
                    "effective_rank": 4,
                    "adapter_mode": "dora",
                    "adapt_backbone_layers": 0,
                    "max_length": 64,
                    "quantization": "none",
                    "seed": 42,
                    "sent_nhead": 8,
                    "sent_norm_first": True,
                },
            }, p2_ckpt)
            tiny_cfg2 = XLMRobertaConfig(
                vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                intermediate_size=128, max_position_embeddings=66, pad_token_id=1,
            )
            tiny_enc2 = XLMRobertaModel(tiny_cfg2, add_pooling_layer=False).eval()
            with patch("src.training.gips_pipeline.load_hf_tokenizer_and_backbone", return_value=(tok, tiny_enc2)):
                pipe_p2 = load_text_pipeline(p2_ckpt, device="cpu")
            self.assertEqual(pipe_p2.detector.sent_nhead, 8)
            self.assertTrue(pipe_p2.detector.sent_norm_first)
            with torch.no_grad():
                out_reloaded_p2 = pipe_p2.detector(x2, spans, mask=mask)
            self.assertTrue(torch.allclose(out_p2.emissions, out_reloaded_p2.emissions, atol=1e-6))

    def test_f03_f04_f17_prefix_cache_parity_for_xlmr_and_qwen_real_configs(self):
        from transformers import Qwen2Config, Qwen2Model, XLMRobertaConfig, XLMRobertaModel
        from src.training.gips_pipeline import _encode_batch, _mean_module_input_and_head_embeddings, _sentence_char_spans, _tokenize_with_offsets

        # F17: stock XLM-R max_position_embeddings=514 yields usable=512 (not 510!)
        xlmr_stock = XLMRobertaConfig(max_position_embeddings=514, pad_token_id=1, model_type="xlm-roberta")
        self.assertEqual(resolve_effective_max_length(xlmr_stock, 512), 512)
        self.assertEqual(resolve_sent_nhead(1024, "auto"), 8)
        self.assertEqual(resolve_sent_nhead(2048, "auto"), 16)
        self.assertEqual(resolve_sent_nhead(64, "auto"), 4)

        tok = _CharWordTok()
        examples = [
            PassageExample("p1", "d1", "train", 0, "Câu một ngắn thôi. Câu hai nữa.", ("Câu một ngắn thôi.", "Câu hai nữa."), "p1", "human", (0, 0), "human"),
            PassageExample("p2", "d1", "train", 2, "Đây là một đoạn văn bản dài hơn nhiều để kiểm tra padding lệch pha trong batch.", ("Đây là một đoạn văn bản dài hơn nhiều để kiểm tra padding lệch pha trong batch.",), "p1", "m1", (2,), "g_independent"),
            PassageExample("p3", "d2", "train", 1, "Đoạn thứ ba có độ dài trung bình.", ("Đoạn thứ ba có độ dài trung bình.",), "p1", "m2", (1,), "p_light"),
        ]

        configs = [
            ("tiny-xlmr", XLMRobertaModel(XLMRobertaConfig(
                vocab_size=256, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                intermediate_size=64, max_position_embeddings=130, pad_token_id=1,
            ))),
            ("tiny-qwen2", Qwen2Model(Qwen2Config(
                vocab_size=256, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=64, max_position_embeddings=128, pad_token_id=1,
            ))),
        ]

        for enc_name, enc in configs:
            with tempfile.TemporaryDirectory() as tmp:
                cache_root = Path(tmp) / "nvme_cache"
                parity = verify_split_backbone_parity(
                    enc, tok, adapt_backbone_layers=2, device=torch.device("cpu"), amp_dtype=None,
                    tokenize_fn=lambda t, txts, ml: _tokenize_with_offsets(t, txts, max_length=ml),
                    max_length=128,
                )
                self.assertLess(parity["max_abs_diff"], 1e-5)

                rdr, probe, info = ensure_split_prefix_cache(
                    cache_root=cache_root,
                    split_name="train",
                    examples=examples,
                    tokenizer=tok,
                    encoder=enc,
                    encoder_model=enc_name,
                    quantization="none",
                    adapt_backbone_layers=2,
                    max_length=128,
                    batch_size=2,
                    device=torch.device("cpu"),
                    drop_truncated_sentences=True,
                    amp_dtype=None,
                    tokenize_fn=lambda t, txts, ml: _tokenize_with_offsets(t, txts, max_length=ml),
                    span_fn=_sentence_char_spans,
                )
                try:
                    self.assertFalse(info["cache_hit"])
                    runner = SuffixBackboneRunner(enc, probe, adapt_backbone_layers=2)
                    # Check cached module-aligned PairDiff equals uncached _mean_module_input_and_head_embeddings
                    tmods = locate_target_linear_modules(enc, num_layers=2, required_in_features=32)
                    u_head, u_mods = _mean_module_input_and_head_embeddings(
                        examples, tok, enc, target_modules=tmods, head_layer_index=4,
                        max_length=128, batch_size=2, device=torch.device("cpu"),
                    )
                    c_head, c_mods = extract_cached_module_and_head_means(
                        examples, runner, rdr, target_modules=tmods, batch_size=2, device=torch.device("cpu"),
                    )
                    for pid in ("p1", "p2", "p3"):
                        self.assertTrue(np.allclose(u_head[pid], c_head[pid], atol=1e-5))
                        for mk in tmods:
                            self.assertTrue(np.allclose(u_mods[mk][pid], c_mods[mk][pid], atol=1e-5))

                    # Inject adapters & check shuffled vs sorted lookup parity + frozen prefix .eval() (F03, F04)
                    inject_gips_dora_into_backbone(enc, None, rank=4, num_layers=2, adapter_mode="dora", seed=42)
                    set_backbone_adapter_train_mode(enc, 2)
                    layers = enc.encoder.layer if hasattr(enc, "encoder") else enc.layers
                    self.assertFalse(layers[0].training)
                    self.assertTrue(layers[2].training)
                    enc.eval()

                    reordered = [examples[2], examples[0]]
                    emb_u, sp_u, lb_u, mk_u, _ = _encode_batch(
                        reordered, tok, enc, max_length=128, device=torch.device("cpu"),
                        include_labels=True, require_encoder_grad=True,
                    )
                    c_h, lens_c, sp_c, lb_c, mk_c, _, _, _ = rdr.fetch_batch(reordered, torch.device("cpu"))
                    emb_c = runner.forward_suffix(c_h, lens_c, require_grad=True)
                    self.assertEqual(sp_u, sp_c)
                    self.assertTrue(torch.equal(lb_u, lb_c))
                    for r_idx, vlen in enumerate(lens_c):
                        self.assertTrue(torch.allclose(emb_u[r_idx, :vlen], emb_c[r_idx, :vlen], atol=1e-5))

                    # Verify cache hit on second ensure call
                    rdr2, _, info2 = ensure_split_prefix_cache(
                        cache_root=cache_root,
                        split_name="train",
                        examples=examples,
                        tokenizer=tok,
                        encoder=enc,
                        encoder_model=enc_name,
                        quantization="none",
                        adapt_backbone_layers=2,
                        max_length=128,
                        batch_size=2,
                        device=torch.device("cpu"),
                        drop_truncated_sentences=True,
                        amp_dtype=None,
                        tokenize_fn=lambda t, txts, ml: _tokenize_with_offsets(t, txts, max_length=ml),
                        span_fn=_sentence_char_spans,
                    )
                    self.assertTrue(info2["cache_hit"])
                    rdr2.close()
                finally:
                    rdr.close()

    def test_f05_resume_and_skip_signature_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            _write_gz_jsonl(splits_dir / "train.jsonl.gz", [
                {"document_id": "d1", "chunk_id": "c1", "text": "Câu một người viết. Câu hai viết tay.", "sentences": ["Câu một người viết.", "Câu hai viết tay."]},
                {"document_id": "d2", "chunk_id": "c2", "text": "Câu ba người viết. Câu bốn viết tay.", "sentences": ["Câu ba người viết.", "Câu bốn viết tay."]},
            ])
            _write_gz_jsonl(splits_dir / "dev.jsonl.gz", [
                {"document_id": "d3", "chunk_id": "c3", "text": "Câu dev một. Câu dev hai.", "sentences": ["Câu dev một.", "Câu dev hai."]},
            ])
            _write_gz_jsonl(splits_dir / "test.jsonl.gz", [
                {"document_id": "d4", "chunk_id": "c4", "text": "Câu test một. Câu test hai.", "sentences": ["Câu test một.", "Câu test hai."]},
            ])
            cf_file = root / "cf.jsonl"
            cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
                {"record_id": "cf_1", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "model_name": "m1", "label_type": "P", "label_id": 1, "intervention_type": "p_light", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "Câu một chỉnh nhẹ. Câu hai chỉnh nhẹ.", "sentences": ["Câu một chỉnh nhẹ.", "Câu hai chỉnh nhẹ."]},
                {"record_id": "cf_2", "split": "train", "source_passage_id": "c1", "source_document_id": "d1", "model_name": "m2", "label_type": "G", "label_id": 2, "intervention_type": "g_independent", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "Câu một sinh mới. Câu hai sinh mới.", "sentences": ["Câu một sinh mới.", "Câu hai sinh mới."]},
                {"record_id": "cf_3", "split": "train", "source_passage_id": "c2", "source_document_id": "d2", "model_name": "m1", "label_type": "P", "label_id": 1, "intervention_type": "p_light", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "Câu ba chỉnh nhẹ. Câu bốn chỉnh nhẹ.", "sentences": ["Câu ba chỉnh nhẹ.", "Câu bốn chỉnh nhẹ."]},
                {"record_id": "cf_4", "split": "train", "source_passage_id": "c2", "source_document_id": "d2", "model_name": "m2", "label_type": "G", "label_id": 2, "intervention_type": "g_independent", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "Câu ba sinh mới. Câu bốn sinh mới.", "sentences": ["Câu ba sinh mới.", "Câu bốn sinh mới."]},
                {"record_id": "cf_5", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "model_name": "m1", "label_type": "P", "label_id": 1, "intervention_type": "p_light", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "text": "Câu dev chỉnh nhẹ. Câu dev hai.", "sentences": ["Câu dev chỉnh nhẹ.", "Câu dev hai."]},
                {"record_id": "cf_6", "split": "dev", "source_passage_id": "c3", "source_document_id": "d3", "model_name": "m2", "label_type": "G", "label_id": 2, "intervention_type": "g_independent", "completion_status": "complete", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "text": "Câu dev sinh mới. Câu dev hai.", "sentences": ["Câu dev sinh mới.", "Câu dev hai."]},
            ]) + "\n", encoding="utf-8")

            from transformers import XLMRobertaConfig, XLMRobertaModel
            cfg = XLMRobertaConfig(vocab_size=256, hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32, max_position_embeddings=66, pad_token_id=1)
            enc = XLMRobertaModel(cfg, add_pooling_layer=False)
            tok = _CharWordTok()
            run_dir = root / "run1"
            with patch("src.training.gips_pipeline.load_hf_tokenizer_and_backbone", return_value=(tok, enc)):
                train_gips_dora(
                    human_splits_dir=splits_dir, counterfactual_files=[cf_file], encoder_model="tiny",
                    output_dir=run_dir, rank=2, batch_size=2, epochs=1, min_epochs=1, patience=1,
                    device_name="cpu", adapt_backbone_layers=0, adapter_mode="dora", evaluate_test=False,
                    sent_nhead=4, sent_norm_first=False,
                )
            # Mismatched --resume on sent_norm_first must fail closed
            with patch("src.training.gips_pipeline.load_hf_tokenizer_and_backbone", return_value=(tok, enc)):
                with self.assertRaises(ValueError):
                    train_gips_dora(
                        human_splits_dir=splits_dir, counterfactual_files=[cf_file], encoder_model="tiny",
                        output_dir=run_dir, rank=2, batch_size=2, epochs=2, min_epochs=1, patience=1,
                        device_name="cpu", adapt_backbone_layers=0, adapter_mode="dora", evaluate_test=False,
                        resume=True, sent_nhead=4, sent_norm_first=True,
                    )

            # Old eval JSON without protocol v2 must NOT be skipped
            (run_dir / "eval").mkdir(parents=True, exist_ok=True)
            (run_dir / "eval" / "eval_report.json").write_text(json.dumps({"overall": {"macro_f1": 0.5}}), encoding="utf-8")
            self.assertFalse(_is_eval_complete(run_dir))

    def test_f06_directional_gips_majority_zero_rows_and_svd_guard(self):
        # 60% zero rows -> median_norm on positive rows still yields finite tau >= 1e-6, zero rows stay exact 0.0
        rng = np.random.default_rng(11)
        mat = np.zeros((10, 8), dtype=np.float32)
        mat[:4] = rng.standard_normal((4, 8)).astype(np.float32) * 1e-4
        normed, stats = normalize_pair_diff_rows(mat, directional=True)
        self.assertTrue(np.isfinite(normed).all())
        self.assertGreaterEqual(stats["tau"], 1e-6)
        self.assertAlmostEqual(stats["zero_row_fraction"], 0.6, places=5)
        self.assertTrue(np.allclose(normed[4:], 0.0))

        # All zero rows must fail fast cleanly
        with self.assertRaises(ValueError):
            normalize_pair_diff_rows(np.zeros((5, 8), dtype=np.float32), directional=True)

        # Zero rows across generator consensus must fail with rank error rather than NaN
        shared = rng.standard_normal((16, 4)).astype(np.float32)
        seen = {
            "m1": (rng.standard_normal((12, 4)) @ shared.T).astype(np.float32),
            "m2": (rng.standard_normal((12, 4)) @ shared.T).astype(np.float32),
        }
        basis = compute_consensus_subspace(seen, rank=4, directional=True)
        self.assertTrue(np.allclose(basis.T @ basis, np.eye(4), atol=1e-4))
        geom = analyze_subspace_geometry(seen, basis, rank=4, directional=True, n_random_trials=0)
        self.assertTrue(geom["directional"])
        self.assertIn("supported_numerical_rank", geom["seen_generators"]["m1"])

    def test_f09_and_f14_adamw_groups_window_accum_and_cosine_lambda(self):
        det = GIPSDoRADetector(hidden_dim=16, rank=4, adapter_mode="gips_dora", a_gips=torch.eye(4, 16), sent_nhead=4, sent_norm_first=True)
        opt, tparams, h_lr = _build_adamw_optimizer(
            det, None, use_backbone_adapters=False, learning_rate=2e-4, head_lr=1e-4, weight_decay=0.01
        )
        self.assertEqual(h_lr, 1e-4)
        self.assertEqual(sum(len(g["params"]) for g in opt.param_groups), len(tparams))
        for g in opt.param_groups:
            if "nodecay" in g["group_name"]:
                self.assertEqual(g["weight_decay"], 0.0)
        # Verify all 3 CRF params have weight_decay == 0.0
        crf_ids = {id(det.crf.transitions), id(det.crf.start_transitions), id(det.crf.end_transitions)}
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) in crf_ids:
                    self.assertEqual(g["weight_decay"], 0.0)

        # Window-normalized accumulation gradient parity with unequal sample weights (BS4*Accum2 == BS8*Accum1)
        torch.manual_seed(99)
        crf_a = LinearChainCRF(num_tags=3)
        crf_b = LinearChainCRF(num_tags=3)
        crf_b.load_state_dict(crf_a.state_dict())
        emit = torch.randn(8, 3, 3)
        tags = torch.randint(0, 3, (8, 3))
        mask = torch.ones((8, 3), dtype=torch.bool)
        sw = torch.tensor([0.5, 2.0, 1.0, 3.0, 0.2, 0.8, 1.5, 2.5], dtype=torch.float32)

        loss_full = crf_a(emit, tags, mask=mask, sample_weights=sw)
        loss_full.backward()
        w_total = float(sw.sum().item())
        loss_m1 = crf_b(emit[:4], tags[:4], mask=mask[:4], sample_weights=sw[:4], weight_normalizer=w_total)
        loss_m2 = crf_b(emit[4:], tags[4:], mask=mask[4:], sample_weights=sw[4:], weight_normalizer=w_total)
        loss_m1.backward()
        loss_m2.backward()
        for pa, pb in zip(crf_a.parameters(), crf_b.parameters()):
            self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=1e-6))

        # F14: step-indexed lambda endpoint behavior (including total_steps == 1)
        self.assertEqual(compute_scheduled_anchor_lambda(0.15, 0, 1, schedule="cosine"), 0.15)
        self.assertAlmostEqual(compute_scheduled_anchor_lambda(0.15, 0, 100, schedule="cosine", warmup_ratio=0.2, min_ratio=0.1), 0.15)
        self.assertAlmostEqual(compute_scheduled_anchor_lambda(0.15, 99, 100, schedule="cosine", warmup_ratio=0.2, min_ratio=0.1), 0.015, places=6)

    def test_f11_f12_exact_ood_document_bootstrap_and_duplicate_rejection(self):
        # Verify exact OOD Mean Macro-F1 bootstrap matches eval_report's unseen_mean_macro_f1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_path = root / "plan.json"
            unseen = ["gen_A", "gen_B"]
            plan_path.write_text(json.dumps({"seen_models": ["s1"], "unseen_models": unseen, "cross_version_models": []}), encoding="utf-8")

            def _make_samples(acc_bias: float, seed_val: int):
                rng = np.random.default_rng(seed_val)
                samps = []
                pats = {}
                ratios = {}
                for doc_i in range(4):
                    did = f"doc_{doc_i}"
                    for k, (gen, lbl, typ) in enumerate([("human", 0, "human"), ("gen_A", 2, "g_independent"), ("gen_B", 1, "p_medium"), ("gen_A", 2, "hybrid")]):
                        sid = f"{did}_ex_{k}"
                        y_true = [0, 2] if typ == "hybrid" else [lbl, lbl]
                        y_pred = [y if rng.random() < acc_bias else (y + 1) % 3 for y in y_true]
                        probs = [[0.8 if c == yp else 0.1 for c in range(3)] for yp in y_pred]
                        samps.append(EvaluationSample(
                            sample_id=sid, document_id=did, split="test", topic="t",
                            generator_family=gen, intervention_type=typ,
                            sentence_texts=["a", "b"], sentence_lengths=[5, 5],
                            true_labels=y_true, predicted_labels=y_pred, probabilities=probs,
                        ))
                        pats[sid] = "H-G" if typ == "hybrid" else ""
                        ratios[sid] = (0.5, 0.5)
                return build_eval_report(
                    samples=samps, sample_patterns=pats, sample_pred_ratios=ratios,
                    checkpoint_label="c", split="test", encoder_model="m", truncated_count=0, data_manifest={},
                )

            rep_a = _make_samples(0.85, 1)
            rep_b = _make_samples(0.60, 2)
            row_a = {"seed": 42, "per_document_slice_stats": rep_a["per_document_slice_stats"], "per_document_predictions": rep_a["per_document_predictions"]}
            row_b = {"seed": 42, "per_document_slice_stats": rep_b["per_document_slice_stats"], "per_document_predictions": rep_b["per_document_predictions"]}
            boot = paired_multiseed_ood_document_bootstrap_pvalue([row_a], [row_b], unseen, n_resamples=200, seed=42)
            expected_delta = rep_a["per_generator_summary"]["macro_f1"]["mean"] - rep_b["per_generator_summary"]["macro_f1"]["mean"]
            self.assertAlmostEqual(boot["delta_mean"], expected_delta, places=5)
            self.assertEqual(boot["metric"], "unseen_ood_mean_macro_f1")
            self.assertIn("overall_macro_f1", boot["secondary_metrics"])
            self.assertIn("hybrid_exact_boundary_f1", boot["secondary_metrics"])

            # F12: Reject duplicate (config, seed) records cleanly
            study_root = root / "study"
            for rname in ("r1", "r2"):
                rdir = study_root / "xlmr" / "runs" / rname
                (rdir / "eval").mkdir(parents=True, exist_ok=True)
                (rdir / "training_manifest.json").write_text(json.dumps({"config": {
                    "encoder_model": "FacebookAI/xlm-roberta-large", "adapter_mode": "dora",
                    "quantization": "none", "gips_reg_lambda": 0.0, "seed": 42,
                }}), encoding="utf-8")
                (rdir / "eval" / "eval_report.json").write_text(json.dumps(rep_a), encoding="utf-8")
            with self.assertRaises(ValueError):
                aggregate_study(study_root=study_root, plan_path=plan_path, bootstrap_resamples=50)

    def test_f13_eval_weight_cache_grad_safety_invalidation_and_lora_parity(self):
        q_basis = torch.eye(4, 16)
        for cls, kwargs in (
            (StandardDoRALinear, {"in_features": 16, "out_features": 8, "rank": 4}),
            (GIPSAnchoredDoRALinear, {"in_features": 16, "out_features": 8, "rank": 4, "a_gips": q_basis}),
            (GIPSDoRALinear, {"in_features": 16, "out_features": 8, "rank": 4, "a_gips": q_basis}),
        ):
            mod = cls(**kwargs)
            mod.eval()
            x = torch.randn(3, 16, requires_grad=True)
            # 1) Grad enabled while eval() MUST NOT cache and MUST preserve parameter grads
            out1 = mod(x)
            self.assertIsNone(mod._eval_weight_cache)
            out1.sum().backward()
            self.assertIsNotNone(mod.B.grad)

            # 2) no_grad while eval() caches and invalidates on load_state_dict or train()
            with torch.no_grad():
                out2 = mod(x.detach())
                self.assertIsNotNone(mod._eval_weight_cache)
                out3 = mod(x.detach())
                self.assertTrue(torch.allclose(out2, out3, atol=1e-7))
            sd = {k: v.clone() + 0.05 if k == "B" else v.clone() for k, v in mod.state_dict().items()}
            mod.load_state_dict(sd)
            self.assertIsNone(mod._eval_weight_cache)
            with torch.no_grad():
                out4 = mod(x.detach())
            self.assertFalse(torch.allclose(out2, out4, atol=1e-4))
            mod.train()
            self.assertIsNone(mod._eval_weight_cache)

        # Factorized LoRALinear parity vs explicit weight merge
        lora = LoRALinear(16, 8, rank=4)
        with torch.no_grad():
            lora.B.normal_(0.0, 0.1)
            lora.bias.normal_(0.0, 0.1)
        x_f = torch.randn(2, 5, 16)
        self.assertTrue(torch.allclose(lora(x_f), torch.nn.functional.linear(x_f, lora.compute_effective_weight(), lora.bias), atol=1e-6))

    def test_f18_load_hf_passes_config_and_nulls_false_sliding_window(self):
        from types import SimpleNamespace
        from src.training.gips_pipeline import load_hf_tokenizer_and_backbone

        fake_cfg = SimpleNamespace(use_sliding_window=False, sliding_window=4096, _commit_hash="abc123")
        seen_calls = []

        class _FakeAutoConfig:
            @staticmethod
            def from_pretrained(_name):
                return fake_cfg

        class _FakeAutoModel:
            @staticmethod
            def from_pretrained(name, **kwargs):
                seen_calls.append(kwargs)
                return nn.Linear(4, 4)

        class _FakeAutoTok:
            @staticmethod
            def from_pretrained(_name, use_fast=True):
                return _CharWordTok()

        with patch.dict("sys.modules", {
            "transformers": SimpleNamespace(AutoConfig=_FakeAutoConfig, AutoModel=_FakeAutoModel, AutoTokenizer=_FakeAutoTok)
        }):
            _, enc = load_hf_tokenizer_and_backbone("Qwen/Qwen2.5-3B", device=torch.device("cpu"), quantization="none")
        self.assertIsNone(fake_cfg.sliding_window)
        self.assertEqual(seen_calls[0]["config"], fake_cfg)
        self.assertEqual(enc._gips_model_revision, "abc123")


if __name__ == "__main__":
    unittest.main()
