"""Comprehensive verification suite for per-PDF audit, clean splits, Stage 2 gate, and Stage 3-4 fixes."""

import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import torch
import torch.nn as nn

from src.alignment.quality_gates import StratifiedQualityGate
from src.counterfactual.claims import CLAIM_EXTRACTOR_VERSION, SEMANTIC_REPRESENTATION_VERSION
from src.counterfactual.hybrid import HybridSequenceSynthesizer
from src.counterfactual.prompts import (
    CLAIM_EXTRACTION_RESPONSE_FORMAT, GENERATION_PROMPT_VERSION, PROMPT_TEMPLATE_VERSION,
)
from src.models.detector import GIPSDoRADetector
from src.models.dora import GIPSDoRALinear, inject_gips_dora_into_backbone
from src.models.gips import analyze_subspace_geometry, compute_consensus_subspace
from src.models.heads import BiSentenceTransformer
from src.training.gips_pipeline import load_split_examples
from scripts.build_stage2_ready_splits import (
    CLEAN, OOD, READY, REVIEW, SPLITS, non_cs_pdfs, normalize_for_dedup, read_jsonl,
    rejection_reasons, sha256_file,
)
from scripts.run_pilot_review import (
    OUTPUT, TASKS, render_report, select_chunks, summarize, validate_hybrid,
)
from src.counterfactual.engine import CounterfactualEngine, validate_counterfactual_record
from src.counterfactual.providers import GeminiProvider, MockLLMProvider
from src.counterfactual.router import MissingAPIKeyError, ModelRouter


class Stage2ReadyPilotTests(unittest.TestCase):
    def test_stage2_ready_partitions_and_rejection_ledger(self):
        _, non_cs = non_cs_pdfs()
        docs, texts = {}, {}
        source = {row["chunk_id"]: row for split in SPLITS
                  for row in read_jsonl(CLEAN / f"{split}.jsonl.gz")}
        paths = {split: READY / f"{split}.jsonl.gz" for split in SPLITS}
        paths["ood"] = OOD / "non_cs_chunks.jsonl.gz"
        for split, path in paths.items():
            docs[split], texts[split] = set(), set()
            for row in read_jsonl(path):
                self.assertEqual(row, source.pop(row["chunk_id"]))
                self.assertEqual(rejection_reasons(row), [], row["chunk_id"])
                normalized = normalize_for_dedup(row["text"])
                self.assertNotIn(normalized, texts[split])
                texts[split].add(normalized)
                docs[split].add(row["document_id"])
                if split != "ood":
                    self.assertEqual(row["split"], split)
            self.assertTrue(texts[split])
        for a, b in combinations(paths, 2):
            self.assertFalse(docs[a] & docs[b])
            self.assertFalse(texts[a] & texts[b])
        for split in SPLITS:
            self.assertFalse(docs[split] & non_cs.keys())
        self.assertLessEqual(docs["ood"], non_cs.keys())
        for directory in (READY, OOD):
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            for filename, digest in manifest["sha256"].items():
                self.assertEqual(sha256_file(directory / filename), digest)
        holdout_manifest = json.loads((OOD / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({doc["document_id"] for doc in holdout_manifest["documents"]}, non_cs.keys())
        self.assertEqual(sum(doc["chunks"] for doc in holdout_manifest["documents"]), len(texts["ood"]))
        for row in read_jsonl(READY / "removed_stage2_filter.jsonl.gz"):
            reasons = row.pop("rejection_reasons")
            self.assertEqual(row, source.pop(row["chunk_id"]))
            self.assertTrue(reasons)
            self.assertEqual(reasons, rejection_reasons(row))
        self.assertEqual(source, {})
        report = (REVIEW / "HUMAN_STAGE2_READY_SPOTCHECK.md").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"^### ", report, re.M)), 20)

    def test_gemini_router_r4(self):
        model = "gemini-3.8-flash"
        with patch.dict("os.environ", {"PYTEST_CURRENT_TEST": "local"}, clear=True):
            with self.assertRaises(MissingAPIKeyError):
                ModelRouter(strict=True).get_provider(model)
            with patch.dict("os.environ", {"GEMINI_API_KEY": "credential-one"}):
                provider = ModelRouter(strict=True).get_provider(model)
                self.assertIsInstance(provider, GeminiProvider)
                provider.close()
                self.assertIsInstance(ModelRouter(force_mock=True).get_provider(model), MockLLMProvider)
                with patch.dict("os.environ", {"GIPS_TEST_MODE": "1"}):
                    self.assertIsInstance(ModelRouter(strict=True).get_provider(model), MockLLMProvider)
            with patch.dict("os.environ", {
                "GEMINI_API_KEY": "your_gemini_key",
                "GEMINI_API_KEYS": "placeholder, credential-two ; credential-two",
            }):
                provider = ModelRouter(strict=True).get_provider("gemini-2.5-flash")
                self.assertIsInstance(provider, GeminiProvider)
                self.assertEqual(provider._keys, ("credential-two",))
                provider.close()

    def test_gemini_rotation_and_schema_fallback(self):
        with patch.dict("os.environ", {"GEMINI_API_KEYS": "credential-two"}, clear=True):
            provider = GeminiProvider(api_key="credential-one")
        provider.close()
        requests = []

        def respond(request):
            requests.append((request.headers["Authorization"], json.loads(request.content)))
            if len(requests) == 1:
                return httpx.Response(429)
            if len(requests) == 2:
                return httpx.Response(400, json=[{"error": {"message": "unsupported schema"}}])
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as provider._http_client:
            result = provider._call_api_with_response_format(
                "", "Return an object", 0, 300, {"type": "json_schema", "json_schema": {}},
            )
        self.assertEqual(result, "{}")
        self.assertEqual([key for key, _ in requests], [
            "Bearer credential-one", "Bearer credential-two", "Bearer credential-two",
        ])
        for _, payload in requests:
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(requests[-1][1]["response_format"], {"type": "json_object"})

        # Dead 402 keys are sidelined cleanly so 429 backoff still works and future calls skip dead keys.
        saw_dead_probe = []

        def respond_402_then_200(request):
            auth = request.headers["Authorization"]
            saw_dead_probe.append(auth)
            if auth == "Bearer dead-402-key":
                return httpx.Response(402, json=[{"error": {"message": "credits depleted"}}])
            if len(saw_dead_probe) == 2:
                return httpx.Response(429)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        with patch.dict("os.environ", {"GEMINI_API_KEYS": "live-429-key"}, clear=True):
            dead_pool_provider = GeminiProvider(api_key="dead-402-key")
        self.addCleanup(dead_pool_provider.close)
        with httpx.Client(transport=httpx.MockTransport(respond_402_then_200)) as dead_pool_provider._http_client:
            first = dead_pool_provider._post("https://example.invalid/chat/completions", {}, {})
            second = dead_pool_provider._post("https://example.invalid/chat/completions", {}, {})
        self.assertEqual(first.status_code, 429)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(saw_dead_probe, [
            "Bearer dead-402-key", "Bearer live-429-key", "Bearer live-429-key",
        ])

    def test_gemini_claim_extraction_requests_structured_json(self):
        sentence = "Mạng cảm biến không dây (WSN) thu thập dữ liệu."
        response = json.dumps({"claims": [{
            "claim_id": "fact_1", "source_sentence_index": 0,
            "subject": "WSN", "relation": "collects", "relation_detail": None,
            "object": "dữ liệu", "polarity": "affirmed", "qualifiers": [],
            "entities": [], "numeric_constraints": [], "evidence_span": sentence,
        }]}, ensure_ascii=False)
        provider = GeminiProvider(api_key="credential-one")
        self.addCleanup(provider.close)
        with tempfile.TemporaryDirectory() as directory:
            engine = CounterfactualEngine(checkpoint_dir=directory)
            with patch.object(provider, "generate", return_value=response) as generate:
                skeleton = engine._extract_validated_claim_skeleton(
                    chunk={"text": sentence, "sentences": [sentence]},
                    skeleton={"key_entities": ["WSN"]},
                    extractor_model_name=provider.model_name, extractor_provider=provider,
                    max_retries=0, max_tokens=1024, raw_outputs=[], failure_reasons=[],
                )
        self.assertEqual(generate.call_args.kwargs["response_format"], CLAIM_EXTRACTION_RESPONSE_FORMAT)
        self.assertEqual(skeleton["claim_extractor_model_name"], "gemini-3.8-flash")
        self.assertEqual(skeleton["core_claims"][0]["relation"], "collects")

    def test_pilot_stratification_and_hybrid_validator(self):
        rows = list(read_jsonl(READY / "dev.jsonl.gz"))
        selected = select_chunks(rows)
        self.assertEqual(selected, select_chunks(reversed(rows)))
        self.assertEqual(len({r["chunk_id"] for r in selected}), 5)
        self.assertEqual([sum(low <= r["approx_tokens"] <= high for r in selected)
                          for low, high in [(48, 96), (97, 160), (161, float("inf"))]], [2, 2, 1])
        for middle, middle_id in (("P", 1), ("G", 2)):
            row = {"text": "First. Middle. Last.", "pattern": f"H-{middle}-H",
                   "sentence_labels": [0, middle_id, 0], "boundary_indices": [1, 2],
                   "sentences": [{"text": text, "ordinal": ordinal, "label": label, "label_id": label_id}
                                 for ordinal, (text, label, label_id) in enumerate(
                                     [("First.", "H", 0), ("Middle.", middle, middle_id), ("Last.", "H", 0)])]}
            validate_hybrid(row)
            with self.assertRaises(ValueError):
                validate_hybrid({**row, "boundary_indices": [1]})

    def test_blocked_pilot_report_distinguishes_pending_targets(self):
        chunks = [{
            "chunk_id": "chunk_test", "text": "Đoạn văn nguồn.",
            "approx_tokens": 80, "sentence_count": 3,
        }]
        model = "gemini-3.8-flash"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            render_report(path, chunks, [], [], [], summarize(chunks, [], [], [], model),
                          blocked=True)
            report = path.read_text(encoding="utf-8")
        self.assertIn("Pilot stopped at Google API authentication", report)
        self.assertIn("Đoạn văn nguồn.", report)
        self.assertEqual(report.count("<td>Pending</td>"), len(TASKS))
        self.assertIn("Hybrid synthesis is pending.", report)

    def test_live_pilot_artifacts(self):
        if not (OUTPUT / "pilot_summary.json").exists():
            self.skipTest("Live Gemini pilot artifacts have not been generated")
        summary = json.loads((OUTPUT / "pilot_summary.json").read_text(encoding="utf-8"))
        chunks = select_chunks(read_jsonl(READY / "dev.jsonl.gz"))
        self.assertEqual(summary["chunk_ids"], [r["chunk_id"] for r in chunks])
        self.assertEqual(summary["model"], "gemini-3.8-flash")
        passed = list(read_jsonl(OUTPUT / "counterfactual_records.jsonl"))
        quarantined = list(read_jsonl(OUTPUT / "quarantine.jsonl"))
        self.assertCountEqual(
            [(r["source_passage_id"], r["intervention_type"]) for r in passed + quarantined],
            [(r["chunk_id"], task) for r in chunks for task in TASKS],
        )
        self.assertTrue(all(validate_counterfactual_record(r) for r in passed))
        for row in passed + quarantined:
            self.assertEqual(row["model_name"], summary["model"])
            self.assertEqual(row["split"], "dev")
            if row["intervention_type"] == "g_independent":
                self.assertEqual(row["claim_extractor_model_name"], summary["model"])
        for row in read_jsonl(OUTPUT / "hybrid_sequences.jsonl"):
            validate_hybrid(row)
        self.assertTrue((REVIEW / "PILOT_REVIEW_REPORT.md").is_file())
        cache = OUTPUT / "claim_skeletons.sqlite3"
        self.assertTrue(cache.is_file())
        with sqlite3.connect(cache) as connection:
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))


class FullAuditAndFixesTests(unittest.TestCase):
    def test_baseline_immutability_preserved(self):
        corpus = Path("human_corpus_v2/chunks_all.jsonl.gz")
        self.assertTrue(corpus.exists())
        self.assertEqual(corpus.stat().st_size, 41473442)
        h = hashlib.sha256()
        with corpus.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        self.assertEqual(h.hexdigest(), "64e0cf1381dcc45f31435b7d874a9331e608012c859352a1ec11100b05af7965")

        expected_counts = {"train": 22428, "dev": 3113, "test": 3094}
        for sp, exp in expected_counts.items():
            with gzip.open(Path("data/splits") / f"{sp}.jsonl.gz", "rt", encoding="utf-8") as f:
                cnt = sum(1 for line in f if line.strip())
            self.assertEqual(cnt, exp)

    def test_per_pdf_audit_and_clean_splits_guarantees(self):
        audit_path = Path("reports/per_pdf_audit/per_pdf_audit.json")
        self.assertTrue(audit_path.exists())
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["total_pdfs"], 427)
        self.assertEqual(audit["opened_ok"], 427)
        self.assertEqual(audit["page_count_matched"], 427)
        self.assertEqual(len(audit["per_pdf"]), 427)

        clean_dir = Path("data/splits_clean_v2")
        for fn in ("train.jsonl.gz", "dev.jsonl.gz", "test.jsonl.gz", "stats.json", "manifest.json"):
            self.assertTrue((clean_dir / fn).exists())

        vi_diac = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
        broken_cmap = re.compile(r"(?<!\w)(?:đ\s+ng|trở\s+l\s+n|nhân\s+vi\s+n|h\s+nh\s+vi|l\s+m\s+việc)(?!\w)", re.I)

        docs_by_split = {}
        texts_by_split = {}
        for sp in ("train", "dev", "test"):
            seen_texts = set()
            docs = set()
            with gzip.open(clean_dir / f"{sp}.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    txt = rec["text"]
                    self.assertFalse(txt.rstrip().endswith(":"), f"Colon ending leaked in {rec['chunk_id']}")
                    self.assertGreaterEqual(len(vi_diac.findall(txt)), 5)
                    self.assertGreaterEqual(len(vi_diac.findall(txt)) / max(1, len(txt)), 0.03)
                    self.assertIsNone(broken_cmap.search(txt), f"Broken CMap leaked in {rec['chunk_id']}")

                    norm = " ".join(txt.split()).casefold()
                    self.assertNotIn(norm, seen_texts, f"Within-split dup in {sp}")
                    seen_texts.add(norm)
                    docs.add(rec["document_id"])

                    # Verify sentences order matches text
                    pos = 0
                    for s in rec["sentences"]:
                        idx = txt.find(s, pos)
                        self.assertGreaterEqual(idx, 0)
                        pos = idx + len(s)
            docs_by_split[sp] = docs
            texts_by_split[sp] = seen_texts

        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            self.assertEqual(len(docs_by_split[a] & docs_by_split[b]), 0)
            self.assertEqual(len(texts_by_split[a] & texts_by_split[b]), 0)

    def test_stage2_quality_gate_qwen_paraphrase_and_fail_closed(self):
        qpath = Path("outputs/pilot_dev_verify_20261115/quarantine.jsonl")
        row = json.loads(qpath.read_text(encoding="utf-8").splitlines()[0])
        claims = json.loads(row["raw_outputs"][0])["claims"]
        orig = "Portal kiểm soát được các truy xuất đến từng nội dung để đảm bảo chỉ những người có quyền mới có thể truy nhập được các văn bản mà người sử dụng được cấp phép."
        qwen_g = row["raw_outputs"][1]

        gate = StratifiedQualityGate()
        ok = gate.evaluate(
            "g_independent",
            orig,
            qwen_g,
            context={"required_entities": ["Portal"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertEqual(ok.failure_reasons, [])

        # Missing required entity must fail closed
        bad_entity = qwen_g.replace("Portal", "Hệ thống")
        res_ent = gate.evaluate(
            "g_independent",
            orig,
            bad_entity,
            context={"required_entities": ["Portal"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertIn("required_entity_missing", res_ent.failure_reasons)

        # Unsupported number must fail closed
        bad_num = qwen_g + " Độ chính xác đạt 99.5% trong thử nghiệm."
        res_num = gate.evaluate(
            "g_independent",
            orig,
            bad_num,
            context={"required_entities": ["Portal"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertIn("unsupported_numeric_anchor", res_num.failure_reasons)

        # Negated polarity missing marker must fail closed
        neg_claim = [{
            "claim_id": "c1",
            "subject": "Hệ thống",
            "relation": "enables",
            "object": "truy cập",
            "polarity": "negated",
            "qualifiers": [],
            "entities": ["Hệ thống"],
            "numeric_constraints": [],
        }]
        res_pol = gate.evaluate(
            "g_independent",
            "Hệ thống không cho phép truy cập tự do.",
            "Hệ thống hoàn toàn cho phép truy cập tự do đối với người dùng.",
            context={"required_entities": ["Hệ thống"], "required_numeric_constraints": [], "core_claims": neg_claim},
        )
        self.assertIn("negative_claim_polarity_marker_missing", res_pol.failure_reasons)

    def test_bisentence_transformer_order_sensitivity(self):
        torch.manual_seed(0)
        trans = BiSentenceTransformer(hidden_dim=16, num_layers=1, nhead=4, dropout=0.0)
        trans.eval()
        s1 = torch.ones(1, 1, 16)
        s2 = -torch.ones(1, 1, 16)
        seq_ab = torch.cat([s1, s2], dim=1)
        seq_ba = torch.cat([s2, s1], dim=1)
        with torch.no_grad():
            out_ab = trans(seq_ab)
            out_ba = trans(seq_ba)
        self.assertFalse(torch.allclose(out_ab[:, 0], out_ba[:, 1], atol=1e-4))

    def test_length_weighted_ratios_and_crf_sample_weights(self):
        torch.manual_seed(7)
        q, _ = torch.linalg.qr(torch.randn(16, 4))
        det = GIPSDoRADetector(hidden_dim=16, rank=4, num_tags=3, a_gips=q)
        det.eval()
        toks = torch.randn(1, 20, 16)
        spans = [[(0, 2), (2, 20)]]  # 2 tokens vs 18 tokens (lengths 10 vs 90 chars)
        with torch.no_grad():
            out = det(toks, spans, sentence_lengths=[[10, 90]])
        preds = out.predictions[0]
        expected_g = sum(w for p, w in zip(preds, [10, 90]) if p == 2) / 100.0
        expected_ass = sum(w for p, w in zip(preds, [10, 90]) if p in (1, 2)) / 100.0
        self.assertAlmostEqual(out.ai_ratio_g[0], expected_g, places=6)
        self.assertAlmostEqual(out.ai_ratio_assisted[0], expected_ass, places=6)

        # Sample weights pass cleanly through CRF loss
        labels = torch.tensor([[0, 2]], dtype=torch.long)
        weights = torch.tensor([2.5], dtype=torch.float32)
        out_loss = det(toks, spans, labels=labels, sample_weights=weights, sentence_lengths=[[10, 90]])
        self.assertTrue(torch.isfinite(out_loss.loss).item())

    def test_gips_centering_geometry_and_backbone_injection(self):
        rng = np.random.default_rng(123)
        shared_dir = rng.normal(size=(32, 4))
        q_true, _ = np.linalg.qr(shared_dir)
        # Add strong generator-specific constant offset + shared subspace signal
        mats = {}
        for idx, name in enumerate(("gen_a", "gen_b")):
            mean_shift = rng.normal(size=(1, 32)) * (5.0 + idx)
            coeff = rng.normal(size=(40, 4)) * 2.0
            noise = rng.normal(size=(40, 32)) * 0.1
            mats[name] = mean_shift + coeff @ q_true.T + noise

        basis_centered = compute_consensus_subspace(mats, rank=4, center=True)
        basis_uncentered = compute_consensus_subspace(mats, rank=4, center=False)
        self.assertEqual(basis_centered.shape, (32, 4))
        self.assertEqual(basis_uncentered.shape, (32, 4))
        self.assertFalse(np.allclose(basis_centered, basis_uncentered, atol=1e-2))

        geom = analyze_subspace_geometry(mats, basis_centered, rank=4, center=True)
        self.assertIn("gen_a__vs__gen_b", geom["pairwise_principal_angles"])
        self.assertGreater(geom["seen_generators"]["gen_a"]["gain_over_random"], 2.0)

        # Backbone GIPS-DoRA injection check
        class DummyAttn(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.query = nn.Linear(d, d)
                self.key = nn.Linear(d, d)
                self.value = nn.Linear(d, d)

            def forward(self, x):
                return self.query(x) + self.key(x) + self.value(x)

        class DummyEncoder(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.layers = nn.ModuleList([DummyAttn(d), DummyAttn(d)])

            def forward(self, x):
                for lyr in self.layers:
                    x = lyr(x)
                return x

        enc = DummyEncoder(32)
        for p in enc.parameters():
            p.requires_grad_(False)
        injected = inject_gips_dora_into_backbone(enc, torch.from_numpy(basis_centered).float(), rank=4, num_layers=1)
        self.assertEqual(len(injected), 3)
        self.assertNotIsInstance(enc.layers[0].query, GIPSDoRALinear)
        self.assertIsInstance(enc.layers[1].query, GIPSDoRALinear)
        self.assertFalse(enc.layers[1].query.weight.requires_grad)
        self.assertFalse(enc.layers[1].query.A_gips.requires_grad)
        self.assertTrue(enc.layers[1].query.B.requires_grad)
        self.assertTrue(enc.layers[1].query.magnitude.requires_grad)

        out = enc(torch.randn(2, 5, 32)).sum()
        out.backward()
        self.assertIsNotNone(enc.layers[1].query.B.grad)
        self.assertIsNotNone(enc.layers[1].query.magnitude.grad)

    def test_hybrid_synthesizer_end_to_end_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            cf_file = root / "counterfactual.jsonl"
            hyb_file = root / "hybrid.jsonl"

            base_s = {
                "train": [
                    "Câu người viết thứ nhất trong tài liệu.",
                    "Câu người viết thứ hai trình bày phương pháp.",
                    "Câu người viết thứ ba nêu nhận xét ban đầu.",
                    "Câu người viết thứ tư tổng kết kết quả.",
                ],
                "dev": [
                    "Câu dev thứ nhất của tác giả.",
                    "Câu dev thứ hai mô tả dữ liệu.",
                    "Câu dev thứ ba kiểm chứng độ chính xác.",
                ],
                "test": [
                    "Câu test thứ nhất được viết bởi tác giả.",
                    "Câu test thứ hai phân tích kết quả thực nghiệm.",
                    "Câu test thứ ba đưa ra đánh giá tổng quan.",
                ],
            }
            cf_rows = []
            for sp, sents in base_s.items():
                rec = {
                    "chunk_id": f"c_{sp}_1",
                    "document_id": f"d_{sp}_1",
                    "split": sp,
                    "text": " ".join(sents),
                    "sentences": sents,
                }
                same_doc = {**rec, "chunk_id": f"c_{sp}_2",
                            "text": "Đoạn tiếp theo của tác giả.",
                            "sentences": ["Đoạn tiếp theo của tác giả."]}
                (splits_dir / f"{sp}.jsonl").write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False) for row in (rec, same_doc))
                    + "\n", encoding="utf-8",
                )
                p_sents = [s.replace("viết", "soạn thảo") for s in sents]
                cf_rows.append({
                    "record_id": f"p_{sp}_1",
                    "source_passage_id": f"c_{sp}_1",
                    "source_document_id": f"d_{sp}_1",
                    "split": sp,
                    "label_type": "P",
                    "label_id": 1,
                    "intervention_type": "p_light",
                    "generator_family": "openai",
                    "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(p_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 8, "label_id": 1} for i, st in enumerate(p_sents)],
                    "sentence_count": len(p_sents),
                    "approx_tokens": 30,
                })
                g_sents = ["Đoạn văn AI sinh độc lập câu một.", "Đoạn văn AI sinh độc lập câu hai."]
                cf_rows.append({
                    "record_id": f"g_{sp}_1",
                    "source_passage_id": f"c_{sp}_1",
                    "source_document_id": f"d_{sp}_1",
                    "split": sp,
                    "label_type": "G",
                    "label_id": 2,
                    "intervention_type": "g_independent",
                    "generator_family": "openai",
                    "model_name": "gpt-6-luna",
                    "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "claim_extractor_version": CLAIM_EXTRACTOR_VERSION,
                    "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION,
                    "completion_status": "complete",
                    "text": " ".join(g_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 8, "label_id": 2} for i, st in enumerate(g_sents)],
                    "sentence_count": len(g_sents),
                    "approx_tokens": 16,
                })
            cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n", encoding="utf-8")

            hybrids = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir,
                counterfactual_files=[cf_file],
            )
            self.assertEqual({r["split"] for r in hybrids}, {"train", "dev", "test"})
            self.assertEqual({r["pattern"] for r in hybrids}, {"H-P-H", "H-G-H"})
            for row in hybrids:
                validate_hybrid(row)
            hyb_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hybrids) + "\n", encoding="utf-8")

            examples, manifest = load_split_examples(splits_dir, [cf_file], hybrid_files=[hyb_file])
            self.assertEqual(manifest["hybrid_sequences_loaded"], len(hybrids))
            self.assertGreater(len(examples["train"]), 3)

    def test_citation_brackets_excluded_from_numeric_anchors(self):
        from src.numeric_anchors import extract_numeric_mentions

        sample = "Phân tích rút ra các kết luận về giả thuyết thử nghiệm [9] và [3, 20, 21] đạt 95% năm 2024."
        self.assertEqual(extract_numeric_mentions(sample), ["95%", "2024"])

    def test_entity_preservation_case_and_compound_normalization(self):
        from src.alignment.similarity import EntityPreservationScorer

        scorer = EntityPreservationScorer()
        src = "Khi nhắc đến Java, Framework SpringMVC là lựa chọn tốt."
        good = "Trong hệ sinh thái Java, framework Spring MVC là lựa chọn tốt."
        bad = "Trong hệ sinh thái lập trình, lựa chọn này khá tốt."
        self.assertEqual(scorer.compute_preservation(src, good), 1.0)
        self.assertLess(scorer.compute_preservation(src, bad), 0.50)

    def test_g_gate_multi_claim_anaphora_and_paraphrase(self):
        gate = StratifiedQualityGate()
        orig = "SpringMVC là Java Framework tốt nhất. Nó giúp tổ chức mã nguồn nhanh hơn."
        claims = [
            {
                "claim_id": "c1",
                "subject": "SpringMVC",
                "relation": "is_a",
                "object": "Java Framework",
                "polarity": "affirmed",
                "qualifiers": [{"kind": "degree", "value": "tốt nhất"}],
                "entities": ["SpringMVC", "Java Framework"],
                "numeric_constraints": [],
            },
            {
                "claim_id": "c2",
                "subject": "Nó",
                "relation": "used_for",
                "object": "tổ chức code",
                "polarity": "affirmed",
                "qualifiers": [{"kind": "manner", "value": "nhanh hơn"}],
                "entities": [],
                "numeric_constraints": [],
            },
        ]
        good_g = (
            "Spring MVC là một Java Framework hàng đầu hiện nay. "
            "Công cụ này hỗ trợ cấu trúc mã nguồn và tăng tốc độ phát triển phần mềm."
        )
        res_ok = gate.evaluate(
            "g_independent",
            orig,
            good_g,
            context={"required_entities": ["SpringMVC", "Java Framework"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertEqual(res_ok.failure_reasons, [])

        bad_ent = gate.evaluate(
            "g_independent",
            orig,
            "Công cụ lập trình này hỗ trợ cấu trúc mã nguồn và tăng tốc độ phát triển phần mềm.",
            context={"required_entities": ["SpringMVC", "Java Framework"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertIn("required_entity_missing", bad_ent.failure_reasons)

        bad_num = gate.evaluate(
            "g_independent",
            orig,
            good_g + " Thử nghiệm qua 42 bước.",
            context={"required_entities": ["SpringMVC", "Java Framework"], "required_numeric_constraints": [], "core_claims": claims},
        )
        self.assertIn("unsupported_numeric_anchor", bad_num.failure_reasons)

    def test_7_model_registry_plan_and_test_matched_cap(self):
        from scripts.create_assignment_manifest import build_manifest
        from scripts.run_counterfactual_gen import load_assignment_manifest
        from src.counterfactual.router import MODEL_REGISTRY

        plan = json.loads(Path("configs/generation_plan.json").read_text(encoding="utf-8"))
        seen = set(plan["seen_models"])
        unseen = set(plan["unseen_models"])
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(unseen), 6)
        self.assertEqual(seen & unseen, set())
        for m in seen | unseen:
            self.assertIn(m, MODEL_REGISTRY)
        self.assertEqual(
            MODEL_REGISTRY["deepseek-ai/DeepSeek-V4.1-Flash"].request_overrides,
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual(
            MODEL_REGISTRY["anthropic/claude-haiku-5.5"].request_overrides,
            {"reasoning": {"effort": "none"}},
        )
        self.assertEqual(MODEL_REGISTRY["MiniMaxAI/MiniMax-M3"].default_rpm, 90)
        self.assertEqual(
            MODEL_REGISTRY["MiniMaxAI/MiniMax-M3"].request_overrides,
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual(MODEL_REGISTRY["mistralai/mistral-small-2603"].default_rpm, 60)
        self.assertEqual(MODEL_REGISTRY["mistralai/mistral-small-2603"].provider_type, "openrouter")

        # Deterministic test_matched_chunks=800 cap check on stage2-ready splits
        splits_dir = Path("data/splits_stage2_ready")
        if splits_dir.exists():
            header, assignments = build_manifest(plan, splits_dir, seed=42)
            self.assertEqual(header["test_matched_chunks"], 800)
            test_cids = {row["chunk_id"] for row in assignments if row["split"] == "test"}
            self.assertEqual(len(test_cids), 800)

            manifest_path = splits_dir / "generation_assignment_manifest.jsonl"
            if manifest_path.exists():
                _, filtered_groups, _ = load_assignment_manifest(
                    manifest_path,
                    splits_dir,
                    ["test"],
                    manifest_models=["MiniMaxAI/MiniMax-M3"],
                )
                filtered_models = {k[1] for k, ids in filtered_groups.items() if ids}
                self.assertEqual(filtered_models, {"MiniMaxAI/MiniMax-M3"})

        from scripts.run_counterfactual_gen import load_quarantined_keys
        with tempfile.TemporaryDirectory() as tmp_dir:
            q_file = Path(tmp_dir) / "quarantine.jsonl"
            q_file.write_text(
                json.dumps({
                    "split": "test",
                    "source_passage_id": "chunk_001",
                    "model_name": "MiniMaxAI/MiniMax-M3",
                    "intervention_type": "g_independent",
                }) + "\n",
                encoding="utf-8",
            )
            q_keys = load_quarantined_keys(q_file)
            self.assertEqual(q_keys, {("test", "chunk_001", "MiniMaxAI/MiniMax-M3", "g_independent")})

    def test_windowed_claim_extraction_and_alternating_extractors(self):
        from scripts.run_counterfactual_gen import select_alternating_claim_extractor
        from src.counterfactual.engine import CounterfactualEngine
        from src.counterfactual.router import ModelRouter

        sents = [
            "Hệ thống A thu thập dữ liệu cảm biến.",
            "Dữ liệu được chuẩn hóa qua bộ lọc Kalman.",
            "Mô hình CNN đạt độ chính xác 94%.",
            "Phương pháp B dùng giao thức MQTT.",
            "Hệ thống A không hỗ trợ kết nối vệ tinh.",
            "Kiến trúc dùng Python để huấn luyện.",
            "Thử nghiệm trên cụm GPU cho độ trễ 12 ms.",
        ]
        chunk = {"chunk_id": "win_7_sents", "document_id": "d_win", "split": "dev", "text": " ".join(sents), "sentences": sents}
        engine = CounterfactualEngine(router=ModelRouter(force_mock=True), quality_gate=None)

        class MockWindowExtractor:
            family = "openai"
            def __init__(self):
                self.calls = 0
            def generate(self, *, user_prompt, **_kwargs):
                self.calls += 1
                win_sents = json.loads(user_prompt.split("Câu nguồn theo thứ tự: ", 1)[1])
                claims = []
                for idx, s in enumerate(win_sents):
                    words = s.split()
                    pol = "negated" if "không" in s.lower() else "affirmed"
                    nums = [w.strip(".,") for w in words if any(ch.isdigit() for ch in w)]
                    nums = [n for n in nums if n != "12"] + (["12 ms"] if "12 ms" in s else [])
                    claims.append({
                        "claim_id": f"fact_{idx + 1}",
                        "source_sentence_index": idx,
                        "subject": " ".join(words[:2]),
                        "relation": "other",
                        "relation_detail": words[2].strip(".,"),
                        "object": " ".join(words[3:5]) if len(words) > 4 else words[-1].strip(".,"),
                        "polarity": pol,
                        "qualifiers": [],
                        "entities": [],
                        "numeric_constraints": nums,
                        "evidence_span": s,
                    })
                return json.dumps({"claims": claims}, ensure_ascii=False)

        ext = MockWindowExtractor()
        sk = engine.skeleton_extractor.extract_skeleton(chunk)
        out = engine._extract_validated_claim_skeleton(
            chunk=chunk, skeleton=sk, extractor_model_name="gpt-6-luna",
            extractor_provider=ext, max_retries=0, max_tokens=1024,
            raw_outputs=[], failure_reasons=[],
        )
        self.assertEqual(ext.calls, 3)  # 7 sentences -> windows of 3+3+1
        self.assertEqual([c["source_sentence_index"] for c in out["core_claims"]], list(range(7)))
        self.assertEqual(len({c["claim_id"] for c in out["core_claims"]}), 7)

        picks = [select_alternating_claim_extractor(f"chunk_{i}")[0] for i in range(200)]
        gpt_count = sum(1 for p in picks if p == "gpt-6-luna")
        self.assertTrue(70 <= gpt_count <= 130)

    def test_hybrid_multi_boundary_patterns(self):
        from src.counterfactual.hybrid import HybridSequenceSynthesizer
        from src.counterfactual.claims import CLAIM_EXTRACTOR_VERSION, SEMANTIC_REPRESENTATION_VERSION
        from src.counterfactual.prompts import GENERATION_PROMPT_VERSION, PROMPT_TEMPLATE_VERSION
        from tests.test_full_audit_and_fixes import validate_hybrid

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            h_sents = [
                "Câu một trình bày kiến trúc hệ thống.",
                "Câu hai giải thích cách thu thập dữ liệu.",
                "Câu ba phân tích kết quả thực nghiệm.",
            ]
            other_sents = ["Đoạn khác cùng tài liệu mô tả phần kết luận."]
            h1 = {"chunk_id": "c1", "document_id": "d1", "split": "train", "text": " ".join(h_sents), "sentences": h_sents}
            h2 = {"chunk_id": "c2", "document_id": "d1", "split": "train", "text": other_sents[0], "sentences": other_sents}
            (splits_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (h1, h2)) + "\n", encoding="utf-8")
            (splits_dir / "dev.jsonl").write_text("", encoding="utf-8")
            (splits_dir / "test.jsonl").write_text("", encoding="utf-8")

            p_sents = [s.replace("trình bày", "mô tả").replace("giải thích", "diễn giải") for s in h_sents]
            g_sents = ["Đoạn sinh độc lập thứ nhất.", "Đoạn sinh độc lập thứ hai."]
            cf_file = root / "cf.jsonl"
            cf_rows = [
                {
                    "record_id": "p1", "source_passage_id": "c1", "source_document_id": "d1", "split": "train",
                    "label_type": "P", "label_id": 1, "intervention_type": "p_light", "generator_family": "openai",
                    "model_name": "gpt-6-luna", "prompt_template_version": PROMPT_TEMPLATE_VERSION, "completion_status": "complete",
                    "text": " ".join(p_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 8, "label_id": 1} for i, st in enumerate(p_sents)],
                },
                {
                    "record_id": "g1", "source_passage_id": "c1", "source_document_id": "d1", "split": "train",
                    "label_type": "G", "label_id": 2, "intervention_type": "g_independent", "generator_family": "openai",
                    "model_name": "gpt-6-luna", "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                    "claim_extractor_version": CLAIM_EXTRACTOR_VERSION, "semantic_representation_version": SEMANTIC_REPRESENTATION_VERSION,
                    "generation_prompt_version": GENERATION_PROMPT_VERSION, "completion_status": "complete",
                    "text": " ".join(g_sents),
                    "sentences": [{"ordinal": i, "text": st, "approx_tokens": 8, "label_id": 2} for i, st in enumerate(g_sents)],
                },
            ]
            cf_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cf_rows) + "\n", encoding="utf-8")

            legacy = HybridSequenceSynthesizer(seed=42).synthesize(human_splits_dir=splits_dir, counterfactual_files=[cf_file])
            self.assertEqual({r["pattern"] for r in legacy}, {"H-P-H", "H-G-H"})

            extended = HybridSequenceSynthesizer(seed=42).synthesize(
                human_splits_dir=splits_dir, counterfactual_files=[cf_file], include_multi_boundary=True,
            )
            self.assertEqual({r["pattern"] for r in extended}, {"H-P-H", "H-G-H", "H-G", "H-P-G-H"})
            label_names = {0: "H", 1: "P", 2: "G"}
            for row in extended:
                labels = row["sentence_labels"]
                expected_boundaries = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
                expected_pattern = "-".join(label_names[labels[i]] for i in [0, *expected_boundaries])
                self.assertEqual(row["boundary_indices"], expected_boundaries)
                self.assertEqual(row["pattern"], expected_pattern)
                self.assertEqual(len(row["sentences"]), len(labels))

    def test_stage4_four_adapter_modes_and_geometry_random_baseline(self):
        import numpy as np
        import torch
        from scripts.analyze_gips_geometry import render_geometry_markdown
        from src.models.detector import GIPSDoRADetector
        from src.models.dora import VALID_ADAPTER_MODES
        from src.models.gips import analyze_subspace_geometry, compute_consensus_subspace

        rng = np.random.default_rng(7)
        shared = rng.standard_normal((16, 4)).astype(np.float32)
        seen = {
            "m1": (rng.standard_normal((24, 4)) @ shared.T).astype(np.float32),
            "m2": (rng.standard_normal((24, 4)) @ shared.T).astype(np.float32),
        }
        basis = compute_consensus_subspace(seen, rank=4, center=True)
        geom = analyze_subspace_geometry(seen, basis, rank=4, center=True, n_random_trials=15)
        self.assertIn("random_principal_angle_baseline", geom)
        self.assertEqual(geom["random_principal_angle_baseline"]["n_trials"], 15)
        pair_info = next(iter(geom["pairwise_principal_angles"].values()))
        self.assertIn("z_score_vs_random", pair_info)
        self.assertGreater(pair_info["angle_reduction_vs_random_deg"], 20.0)
        md = render_geometry_markdown(geom)
        self.assertIn("Monte-Carlo Random Principal Angle", md)

        basis_t = torch.from_numpy(basis.T.copy())  # [4, 16]
        for mode in VALID_ADAPTER_MODES:
            det = GIPSDoRADetector(
                hidden_dim=16, rank=4, num_tags=3, num_transformer_layers=1,
                a_gips=basis_t if mode in ("gips_dora", "gips_dora_soft") else None,
                adapter_mode=mode,
            )
            x = torch.randn(2, 10, 16)
            spans = [[(0, 5), (5, 10)], [(0, 4), (4, 10)]]
            labels = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)
            out = det(x, spans, labels=labels)
            self.assertIsNotNone(out.loss)
            out.loss.backward()
            if mode in ("dora", "lora"):
                self.assertTrue(det.dora_proj.A.requires_grad)
            elif mode == "gips_dora_soft":
                self.assertTrue(det.dora_proj.A.requires_grad)
                self.assertFalse(det.dora_proj.Q_gips.requires_grad)
            else:
                self.assertFalse(det.dora_proj.A_gips.requires_grad)

    def test_wave1_g_catch22_fixes(self):
        from src.counterfactual.claims import parse_structured_claims
        from src.counterfactual.engine import _is_technical_entity
        from src.counterfactual.skeleton import compute_verbatim_leakage

        self.assertTrue(_is_technical_entity("SpringMVC"))
        self.assertTrue(_is_technical_entity("PageRank"))
        self.assertTrue(_is_technical_entity("Việt Nam"))
        self.assertTrue(_is_technical_entity("GPT-4"))
        self.assertFalse(_is_technical_entity("Bạn"))
        self.assertFalse(_is_technical_entity("tập hợp các biện pháp"))
        self.assertFalse(_is_technical_entity("các chính sách này"))

        # Chopped-syllable full-sentence masking (e.g. "nghệ thông tin" from "công nghệ thông tin")
        src_chop = "Việc đẩy mạnh ứng dụng công nghệ thông tin tại các xã vùng sâu vùng xa góp phần nâng cao quản lý."
        gen_chop = "Phát triển ứng dụng công nghệ thông tin tại các xã vùng sâu vùng xa là yếu tố cốt lõi cho địa phương."
        self.assertEqual(
            compute_verbatim_leakage(
                src_chop, [gen_chop],
                whitelist_entities=["công nghệ thông tin", "các xã vùng sâu vùng xa"],
                n=8,
            ),
            [],
        )

        src = "Hệ thống sử dụng ngưỡng 1,5 giây cho bài toán tối ưu."
        payload = json.dumps({
            "claims": [{
                "claim_id": "fact_1",
                "source_sentence_index": 0,
                "subject": "Hệ thống",
                "relation": "uses",
                "relation_detail": None,
                "object": "ngưỡng 1,5 giây",
                "polarity": "affirmed",
                "qualifiers": [{"kind": "purpose", "value": "cho bài toán tối ưu"}],
                "entities": [],
                "numeric_constraints": ["thứ ba", "1.5"],
                "evidence_span": src,
            }]
        }, ensure_ascii=False)
        parsed = parse_structured_claims(
            raw_text=payload, source_sentences=[src], source_text=src, key_entities=[], numeric_constraints=[],
        )
        self.assertEqual(parsed[0]["relation"], "used_for")
        self.assertNotIn("thứ ba", parsed[0]["numeric_constraints"])
        self.assertIn("1.5", parsed[0]["numeric_constraints"])

        # Invented numeric constraint with digits must still fail closed
        bad_payload = payload.replace('"1.5"', '"1988"')
        with self.assertRaises(ValueError):
            parse_structured_claims(
                raw_text=bad_payload, source_sentences=[src], source_text=src, key_entities=[], numeric_constraints=[],
            )

        # 5-token skeleton phrase wrapped with 3 glue words -> exempt; 8-token un-whitelisted copy -> caught
        human = "Phương pháp phân tích dữ liệu định lượng được áp dụng rộng rãi."
        gen_ok = "Theo nghiên cứu, phương pháp phân tích dữ liệu định lượng mang lại hiệu quả."
        gen_bad = "Ở đây phương pháp phân tích dữ liệu định lượng được áp dụng rộng rãi hơn."
        self.assertEqual(
            compute_verbatim_leakage(human, [gen_ok], whitelist_entities=["phương pháp phân tích dữ liệu định lượng"], n=8),
            [],
        )
        self.assertTrue(
            len(compute_verbatim_leakage(human, [gen_bad], whitelist_entities=["phương pháp"], n=8)) > 0
        )

        # Bridging two skeleton phrases with Vietnamese glue words -> exempt at n=8;
        # un-whitelisted 16-token copy -> always caught.
        src_bridge = (
            "Chính sách công được xây dựng nhằm giải quyết nhu cầu thay đổi hiện trạng "
            "xuất hiện trong đời sống kinh tế xã hội hiện nay."
        )
        gen_bridge = (
            "Để đáp ứng nhu cầu thay đổi hiện trạng của đời sống kinh tế xã hội, "
            "chính sách công đã được hình thành."
        )
        self.assertEqual(
            compute_verbatim_leakage(
                src_bridge, [gen_bridge],
                whitelist_entities=["nhu cầu thay đổi hiện trạng", "đời sống kinh tế xã hội"],
                n=8,
            ),
            [],
        )
        src_16 = (
            "chính sách công được xây dựng nhằm giải quyết nhu cầu thay đổi hiện trạng "
            "trong đời sống kinh tế xã hội và nâng cao năng lực quản trị nhà nước hiện đại"
        )
        self.assertTrue(
            len(compute_verbatim_leakage(
                src_16, [src_16],
                whitelist_entities=["chính sách công", "nhu cầu thay đổi hiện trạng", "năng lực quản trị"],
                n=8,
            )) > 0
        )

        # Long (>= 80 words) g_independent text with ~0.90 char-3-gram similarity passes, exact copy (1.0) fails
        long_orig = " ".join([
            "Chính sách công được ban hành nhằm giải quyết các vấn đề phát sinh trong đời sống kinh tế xã hội hiện đại.",
            "Việc hoạch định và thực thi chính sách đòi hỏi sự phối hợp đồng bộ giữa các cơ quan quản lý nhà nước.",
            "Quá trình đánh giá tác động giúp điều chỉnh kịp thời các giải pháp phù hợp với mục tiêu phát triển bền vững.",
            "Ngoài ra các nguồn lực tài chính và công nghệ thông tin đóng vai trò then chốt trong triển khai thực tế.",
            "Hệ thống thông tin quản trị hỗ trợ minh bạch hóa dữ liệu và nâng cao hiệu quả điều hành chung.",
        ])
        long_paraphrase = " ".join([
            "Chính sách công được ban hành nhằm xử lý những vấn đề của đời sống kinh tế xã hội hiện đại.",
            "Quá trình xây dựng và thực thi chính sách đòi hỏi phối hợp đồng bộ từ nhiều cơ quan chức năng nhà nước.",
            "Hoạt động đánh giá tác động giúp điều chỉnh kịp thời những giải pháp phù hợp mục tiêu phát triển bền vững.",
            "Bên cạnh đó, nguồn lực tài chính cùng công nghệ thông tin đóng vai trò then chốt khi triển khai thực tế.",
            "Hệ thống thông tin quản trị góp phần minh bạch hóa dữ liệu và nâng cao hiệu quả điều hành chung.",
        ])
        gate = StratifiedQualityGate()
        res_long_ok = gate.evaluate("g_independent", long_orig, long_paraphrase)
        self.assertGreater(res_long_ok.metrics["surface_similarity"], 0.88)
        self.assertLessEqual(res_long_ok.metrics["surface_similarity"], 0.93)
        self.assertNotIn("verbatim_overlap_detected", res_long_ok.failure_reasons)
        res_long_copy = gate.evaluate("g_independent", long_orig, long_orig)
        self.assertIn("verbatim_overlap_detected", res_long_copy.failure_reasons)

    def test_wave1_five_failure_mode_fixes(self):
        import types
        from src.counterfactual.providers.openai_provider import OpenAICompatibleProvider
        from src.numeric_anchors import extract_numeric_mentions
        from src.counterfactual.claims import parse_structured_claims
        from src.counterfactual.skeleton import compute_verbatim_leakage
        from src.counterfactual.engine import _is_technical_entity

        # 1. gpt-6-luna initializes _use_max_completion_tokens=True and safely handles max_tokens swap
        luna = OpenAICompatibleProvider(family="openai", model_name="gpt-6-luna", api_key="test")
        self.assertTrue(luna._use_max_completion_tokens)
        luna._use_max_completion_tokens = True
        sent_payloads = []

        def fake_post(url, headers, payload):
            sent_payloads.append(dict(payload))
            if "max_tokens" in payload:
                return types.SimpleNamespace(
                    status_code=400,
                    text='{"error":{"code":"unsupported_parameter","param":"max_tokens","message":"Use max_completion_tokens"}}',
                    json=lambda: {"error": {"code": "unsupported_parameter", "param": "max_tokens", "message": "Use max_completion_tokens"}},
                )
            return types.SimpleNamespace(
                status_code=200,
                text='{"choices":[{"message":{"content":"ok"}}]}',
                json=lambda: {"choices": [{"message": {"content": "ok"}}]},
            )

        raced = OpenAICompatibleProvider(family="openai", model_name="gpt-4o-mini", api_key="test")
        raced._post = fake_post
        raced._use_max_completion_tokens = False
        # Simulate another thread flipping flag before 400 loop runs
        orig_post = raced._post

        def race_post(url, headers, payload):
            raced._use_max_completion_tokens = True
            return orig_post(url, headers, payload)

        raced._post = race_post
        out = raced._call_api("sys", "usr", 0.5, 128)
        self.assertEqual(out, "ok")
        self.assertIn("max_completion_tokens", sent_payloads[-1])

        # 2. Numeric anchor boundary avoids splitting 3G into '3' while keeping 1.5MB and 2.5GHz
        nums = extract_numeric_mentions("3G, 1.5MB, 2.5GHz")
        self.assertNotIn("3", nums)
        self.assertIn("1.5MB", nums)
        self.assertIn("2.5GHz", nums)

        # 3. parse_structured_claims allows (4) list marker omission and collected_from alias
        src_list = "(4) Thư viện điện tử lưu trữ kết quả nghiên cứu tại Việt Nam."
        claim_payload = json.dumps({
            "claims": [{
                "claim_id": "c1",
                "source_sentence_index": 0,
                "subject": "Thư viện điện tử",
                "relation": "collected_from",
                "object": "kết quả nghiên cứu",
                "evidence_span": "Thư viện điện tử lưu trữ kết quả nghiên cứu tại Việt Nam.",
                "polarity": "affirmed",
                "qualifiers": [],
                "entities": ["Việt Nam"],
                "numeric_constraints": [],
            }]
        }, ensure_ascii=False)
        parsed = parse_structured_claims(
            raw_text=claim_payload,
            source_sentences=[src_list],
            source_text=src_list,
            key_entities=["Việt Nam"],
            numeric_constraints=[],
        )
        self.assertEqual(parsed[0]["relation"], "collects")

        # 4. compute_verbatim_leakage exempts skeleton-composed 16-gram while catching unmasked 16-gram
        skel_16 = "mục tiêu của bootstrap là ước tính mức phân phối của dữ liệu không xác định hiện nay"
        self.assertEqual(
            compute_verbatim_leakage(
                skel_16,
                [skel_16],
                whitelist_entities=["mục tiêu của bootstrap", "ước tính mức phân phối", "dữ liệu không xác định"],
                n=8,
            ),
            [],
        )
        raw_16 = "một đoạn văn bản được sao chép nguyên văn từ tài liệu gốc mà không thay đổi cấu trúc"
        self.assertTrue(len(compute_verbatim_leakage(raw_16, [raw_16], whitelist_entities=[], n=8)) > 0)

        # 5. _is_technical_entity rejects VN prose while keeping proper technical entities
        self.assertFalse(_is_technical_entity("Chương trình ban đầu"))
        self.assertFalse(_is_technical_entity("mua sắm Internet"))
        self.assertTrue(_is_technical_entity("IEEE 802.11"))


class NvidiaNimAndPilotV2TuneTests(unittest.TestCase):
    def test_nvidia_provider_payload_and_error_handling(self):
        from src.counterfactual.providers.base import AuthenticationError, IncompleteResponseError
        from src.counterfactual.providers.nvidia_provider import NvidiaProvider

        sent_payloads = []
        sent_headers = []

        class _FakeResp:
            def __init__(self, status_code, payload, text=""):
                self.status_code = status_code
                self._payload = payload
                self.text = text or json.dumps(payload)

            def json(self):
                return self._payload

        class _FakeClient:
            def __init__(self, responses):
                self._responses = list(responses)

            def post(self, url, headers=None, json=None):
                sent_headers.append(dict(headers or {}))
                sent_payloads.append(dict(json or {}))
                return self._responses.pop(0)

            def close(self):
                pass

        provider = NvidiaProvider(
            model_name="moonshotai/Kimi-K2.6",
            api_model_name="moonshotai/kimi-k2-instruct",
            api_key="nvapi-test-key",
            request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
        )
        provider._http_client = _FakeClient([
            _FakeResp(
                200,
                {
                    "choices": [{"message": {"content": "Văn bản tiếng Việt hợp lệ."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 6},
                },
            ),
            _FakeResp(401, {"error": "unauthorized"}, text="unauthorized"),
            _FakeResp(200, {"choices": [{"message": {"content": "   "}, "finish_reason": "length"}]}),
        ])

        out = provider._call_api("sys", "usr", 0.5, 128)
        self.assertEqual(out, "Văn bản tiếng Việt hợp lệ.")
        self.assertEqual(sent_payloads[0]["model"], "moonshotai/kimi-k2-instruct")
        self.assertEqual(sent_payloads[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent_headers[0]["Authorization"], "Bearer nvapi-test-key")

        with self.assertRaises(AuthenticationError):
            provider._call_api("sys", "usr", 0.5, 128)

        with self.assertRaises(IncompleteResponseError):
            provider._call_api("sys", "usr", 0.5, 128)

    def test_router_resolves_kimi_and_nemotron_to_nvidia_nim(self):
        from src.counterfactual.providers import NvidiaProvider, OpenRouterProvider
        from src.counterfactual.router import resolve_provider

        with patch.dict(
            "os.environ",
            {
                "GIPS_TEST_MODE": "0",
                "NVIDIA_API_KEY": "nvapi-dummy-live-test",
                "OPENROUTER_API_KEY": "sk-or-v1-dummy-live-test",
                "NVIDIA_KIMI_MODEL": "moonshotai/kimi-k2-0905-instruct",
            },
            clear=False,
        ):
            kimi_provider = resolve_provider("moonshotai/Kimi-K2.6", force_mock=False)
            self.assertIsInstance(kimi_provider, OpenRouterProvider)
            self.assertEqual(kimi_provider.model_name, "moonshotai/Kimi-K2.6")
            self.assertEqual(kimi_provider.api_model_name, "moonshotai/kimi-k2.6")
            self.assertTrue(kimi_provider.rate_limit_key.startswith("openrouter:"))
            kimi_provider.close()

            laguna_provider = resolve_provider("poolside/laguna-xs-2.1", force_mock=False)
            self.assertIsInstance(laguna_provider, NvidiaProvider)
            self.assertTrue(laguna_provider.rate_limit_key.startswith("nvidia:"))
            laguna_provider.close()

            nemotron_provider = resolve_provider("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B", force_mock=False)
            self.assertIsInstance(nemotron_provider, NvidiaProvider)
            self.assertTrue(nemotron_provider.rate_limit_key.startswith("nvidia:"))
            self.assertEqual(nemotron_provider.rate_limit_key, laguna_provider.rate_limit_key)
            nemotron_provider.close()

    def test_pilot_v2_tune_profile_and_lambda_aggregation_separation(self):
        from scripts.run_stage4_experiments import aggregate_paper_results, build_profile_jobs

        geom_jobs, train_jobs = build_profile_jobs("kaggle_pilot_v2_tune")
        self.assertEqual(len(geom_jobs), 1)
        self.assertEqual(geom_jobs[0].adapt_backbone_layers, 4)
        self.assertEqual(len(train_jobs), 3)
        self.assertTrue(all(j.epochs == 12 and j.patience == 4 for j in train_jobs))
        self.assertEqual([j.gips_reg_lambda for j in train_jobs], [0.0, 0.5, 2.0])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run_id, lam, f1 in [
                ("run_lam05", 0.5, 0.7500),
                ("run_lam20", 2.0, 0.7610),
            ]:
                rdir = root / "runs" / run_id
                edir = rdir / "eval"
                edir.mkdir(parents=True, exist_ok=True)
                (rdir / "training_manifest.json").write_text(
                    json.dumps({
                        "best_epoch": 11,
                        "best_dev_macro_f1": f1 + 0.02,
                        "config": {
                            "encoder_model": "FacebookAI/xlm-roberta-base",
                            "adapter_mode": "gips_dora_soft",
                            "adapt_backbone_layers": 4,
                            "center_gips": False,
                            "gips_reg_lambda": lam,
                            "seed": 42,
                        },
                    }),
                    encoding="utf-8",
                )
                (edir / "eval_report.json").write_text(
                    json.dumps({
                        "overall": {"macro_f1": f1, "auroc": 0.95},
                        "per_generator_summary": {"macro_f1": {"mean": f1}},
                        "hybrid_segmentation": {"overall": {"exact_boundary_f1": 0.74, "slack_boundary_f1": 0.83, "windowdiff": 0.27}},
                    }),
                    encoding="utf-8",
                )

            payload = aggregate_paper_results(root)
            self.assertEqual(len(payload["groups"]), 2)
            self.assertEqual([g["gips_reg_lambda"] for g in payload["groups"]], [0.5, 2.0])
            md_text = (root / "PAPER_RESULTS_SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("| Lambda |", md_text)
            self.assertIn("| 0.5 |", md_text)
            self.assertIn("| 2 |", md_text)


class FullStudyGqAAndBaselinesTests(unittest.TestCase):
    def test_gqa_decoder_injection_and_anchor_loss(self):
        from src.models.dora import GIPSAnchoredDoRALinear, compute_gips_anchor_loss, make_random_orthonormal_basis

        class _GQAAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32, bias=False)
                self.k_proj = nn.Linear(32, 8, bias=False)
                self.v_proj = nn.Linear(32, 8, bias=False)
                self.o_proj = nn.Linear(32, 32, bias=True)

        class _GQABlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _GQAAttn()

        class _GQABackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_GQABlock(), _GQABlock()])

        backbone = _GQABackbone()
        rank = 4
        basis = make_random_orthonormal_basis(32, rank, seed=17, dtype=torch.float32)
        injected = inject_gips_dora_into_backbone(
            backbone,
            basis,
            rank=rank,
            num_layers=2,
            adapter_mode="gips_dora_soft",
            a_gips_by_layer={0: basis, 1: basis},
        )
        self.assertEqual(len(injected), 8)
        for layer in backbone.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj):
                self.assertIsInstance(proj, GIPSAnchoredDoRALinear)
        x = torch.randn(2, 5, 32)
        q_out = backbone.layers[-1].self_attn.q_proj(x)
        k_out = backbone.layers[-1].self_attn.k_proj(x)
        self.assertEqual(tuple(q_out.shape), (2, 5, 32))
        self.assertEqual(tuple(k_out.shape), (2, 5, 8))
        anc_loss = compute_gips_anchor_loss(backbone)
        self.assertAlmostEqual(float(anc_loss.item()), 0.0, places=5)

    def test_classical_and_neural_baselines_smoke_with_stage5_report(self):
        from scripts.evaluate_detector import build_eval_report
        from src.models.baselines import (
            SentenceTfidfSvmDetector,
            predict_neural_baseline,
            train_neural_baseline,
        )
        from src.training.gips_pipeline import PassageExample

        train_ex = [
            PassageExample(
                passage_id=f"tr_{i}",
                document_id=f"doc_tr_{i}",
                split="train",
                label=i % 3,
                text="Câu người viết về thuật toán tìm kiếm. Câu AI chỉnh sửa lại cấu trúc ngữ pháp. Câu sinh mới hoàn toàn về mạng nơ-ron.",
                sentences=(
                    "Câu người viết về thuật toán tìm kiếm.",
                    "Câu AI chỉnh sửa lại cấu trúc ngữ pháp.",
                    "Câu sinh mới hoàn toàn về mạng nơ-ron.",
                ),
                source_passage_id=f"tr_{i}",
                model_name="human" if i % 3 == 0 else "meta-llama/Llama-3.3-70B-Instruct",
                sentence_labels=(0, 1, 2),
                intervention_type="hybrid" if i % 2 == 0 else ("human" if i % 3 == 0 else "p_medium"),
                pattern="H-P-G-H" if i % 2 == 0 else "",
            )
            for i in range(9)
        ]
        dev_ex = train_ex[:3]
        test_ex = [
            PassageExample(
                passage_id="te_hyb",
                document_id="doc_te_1",
                split="test",
                label=1,
                text="Câu người mở đầu bài nghiên cứu. Câu do AI paraphrase nhẹ. Câu do AI sinh độc lập hoàn toàn.",
                sentences=(
                    "Câu người mở đầu bài nghiên cứu.",
                    "Câu do AI paraphrase nhẹ.",
                    "Câu do AI sinh độc lập hoàn toàn.",
                ),
                source_passage_id="te_hyb",
                model_name="Qwen/Qwen3.8-27B",
                sentence_labels=(0, 1, 2),
                intervention_type="hybrid",
                pattern="H-P-G-H",
            ),
            PassageExample(
                passage_id="te_hum",
                document_id="doc_te_2",
                split="test",
                label=0,
                text="Đoạn văn bản hoàn toàn do sinh viên tự viết trong đồ án tốt nghiệp.",
                sentences=("Đoạn văn bản hoàn toàn do sinh viên tự viết trong đồ án tốt nghiệp.",),
                source_passage_id="te_hum",
                model_name=None,
                sentence_labels=(0,),
                intervention_type="human",
            ),
            PassageExample(
                passage_id="te_gen",
                document_id="doc_te_3",
                split="test",
                label=2,
                text="Hệ thống học sâu đạt kết quả cao trên bộ kiểm thử đa ngôn ngữ.",
                sentences=("Hệ thống học sâu đạt kết quả cao trên bộ kiểm thử đa ngôn ngữ.",),
                source_passage_id="te_gen",
                model_name="Qwen/Qwen3.8-27B",
                sentence_labels=(2,),
                intervention_type="g_independent",
            ),
        ]

        import importlib.util
        if importlib.util.find_spec("sklearn") is not None:
            svm = SentenceTfidfSvmDetector(seed=42, max_features=2000)
            svm.fit(train_ex, dev_ex)
            s_svm, p_svm, r_svm = svm.predict_samples(test_ex)
            rep_svm = build_eval_report(
                samples=s_svm,
                sample_patterns=p_svm,
                sample_pred_ratios=r_svm,
                checkpoint_label="tfidf_svm_s42",
                split="test",
                encoder_model="tfidf_svm",
                truncated_count=0,
                data_manifest={},
            )
            self.assertIn("macro_f1", rep_svm["overall"])
            self.assertIn("exact_boundary_f1", rep_svm["hybrid_segmentation"]["overall"])

        for arch in ("textcnn", "bilstm_crf"):
            nn_mod, vocab, info = train_neural_baseline(
                arch=arch,
                train_examples=train_ex,
                dev_examples=dev_ex,
                seed=42,
                epochs=2,
                batch_size=4,
                patience=2,
                device="cpu",
            )
            self.assertGreaterEqual(info["best_epoch"], 1)
            s_nn, p_nn, r_nn = predict_neural_baseline(nn_mod, test_ex, vocab, batch_size=4, device=torch.device("cpu"))
            rep_nn = build_eval_report(
                samples=s_nn,
                sample_patterns=p_nn,
                sample_pred_ratios=r_nn,
                checkpoint_label=f"{arch}_s42",
                split="test",
                encoder_model=arch,
                truncated_count=0,
                data_manifest={},
            )
            self.assertIn("windowdiff", rep_nn["hybrid_segmentation"]["overall"])

    def test_gcp_full_profiles_and_minimax_nim_routing(self):
        from scripts.run_stage4_experiments import build_profile_jobs
        from src.counterfactual.providers import NvidiaProvider
        from src.counterfactual.router import MODEL_REGISTRY, resolve_provider

        self.assertEqual(MODEL_REGISTRY["minimaxai/minimax-m3.1-flash"].tier, "train_seen")
        with patch.dict("os.environ", {"GIPS_TEST_MODE": "0", "NVIDIA_API_KEY": "nvapi-dummy-live-test"}, clear=False):
            mm = resolve_provider("minimaxai/minimax-m3.1-flash", force_mock=False)
            self.assertIsInstance(mm, NvidiaProvider)
            self.assertEqual(mm.api_model_name, "minimaxai/minimax-m3.1-flash")
            mm.close()

        g_xlmr, t_xlmr = build_profile_jobs("gcp_full_xlmr")
        self.assertEqual(len(g_xlmr), 1)
        self.assertTrue(g_xlmr[0].directional_gips)
        self.assertEqual(len(t_xlmr), 13)  # 6 flagship + 5 ablations + 2 causal F10 isolations
        self.assertTrue(all(j.epochs == 10 and j.min_epochs == 6 and j.patience == 3 for j in t_xlmr))
        xlmr_by_id = {j.run_id: j for j in t_xlmr}
        self.assertIn("xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s42", xlmr_by_id)
        self.assertEqual(xlmr_by_id["xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s42"].gips_reg_lambda, 0.15)
        self.assertTrue(xlmr_by_id["xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s42"].directional_gips)
        self.assertEqual(xlmr_by_id["xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s42"].anchor_schedule, "cosine")
        self.assertIn("xlmr-large_gips_dora_soft_L4_raw_cos_lam0p15_s42", xlmr_by_id)
        self.assertFalse(xlmr_by_id["xlmr-large_gips_dora_soft_L4_raw_cos_lam0p15_s42"].directional_gips)
        self.assertIn("xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s42", xlmr_by_id)
        self.assertEqual(xlmr_by_id["xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s42"].anchor_schedule, "constant")
        self.assertIn("xlmr-large_gips_dora_soft_L4_dir_cos_lam0p5_s42", xlmr_by_id)
        self.assertEqual(xlmr_by_id["xlmr-large_gips_dora_soft_L4_dir_cos_lam0p5_s42"].gips_reg_lambda, 0.5)

        g_qwen, t_qwen = build_profile_jobs("gcp_full_qwen3b")
        self.assertEqual(len(g_qwen), 1)
        self.assertEqual(g_qwen[0].quantization, "bf16")
        self.assertTrue(g_qwen[0].directional_gips)
        self.assertEqual(len(t_qwen), 10)  # 3 seeds x (dora + gips_dora_soft) + lora + random_fixed + gips_dora + nf4
        qwen_by_id = {j.run_id: j for j in t_qwen}
        self.assertIn("qwen25-3b_gips_dora_L4_bf16_dir_s42", qwen_by_id)
        self.assertEqual(qwen_by_id["qwen25-3b_gips_dora_L4_bf16_dir_s42"].adapter_mode, "gips_dora")
        self.assertEqual(qwen_by_id["qwen25-3b_gips_dora_L4_bf16_dir_s42"].quantization, "bf16")
        self.assertTrue(qwen_by_id["qwen25-3b_gips_dora_L4_bf16_dir_s42"].layer_aligned_gips)
        nf4_jobs = [j for j in t_qwen if j.quantization == "nf4"]
        self.assertEqual(len(nf4_jobs), 1)
        self.assertEqual(nf4_jobs[0].gips_reg_lambda, 0.15)
        self.assertTrue(nf4_jobs[0].directional_gips)
        self.assertEqual(nf4_jobs[0].anchor_schedule, "cosine")


if __name__ == "__main__":
    unittest.main()
