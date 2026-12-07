from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn

from scripts.aggregate_full_study_paper import aggregate_study
from scripts.analyze_post_training_subspace_and_plots import _normalize_adapter_prefix, compute_matrix_subspace_retention
from scripts.evaluate_detector import _compute_calibration_and_safety, render_eval_markdown
from scripts.phase2b_delta_checkpoints import is_frozen_backbone_base_key, strip_peft_checkpoint_to_delta
from scripts.run_stage4_experiments import build_profile_jobs
from src.evaluation.protocols import EvaluationSample
from src.models.dora import inject_gips_dora_into_backbone


def test_compute_calibration_and_safety_exact_ece_and_low_fpr():
    samples = []
    # 100 human sentences with tied and near-zero AI probability, plus 100 G and 100 P sentences
    for i in range(100):
        p_ai = 0.0 if i < 95 else (0.2 if i < 99 else 0.8)
        samples.append(EvaluationSample(
            sample_id=f"h_{i}",
            document_id=f"doc_h_{i % 5}",
            split="test",
            topic="cs",
            generator_family="human",
            intervention_type="human",
            sentence_texts=["human sentence"],
            sentence_lengths=[14],
            true_labels=[0],
            predicted_labels=[0 if p_ai < 0.5 else 2],
            probabilities=[[1.0 - p_ai, 0.0, p_ai]],
        ))
    for i in range(50):
        samples.append(EvaluationSample(
            sample_id=f"p_{i}",
            document_id=f"doc_p_{i % 5}",
            split="test",
            topic="cs",
            generator_family="gen_alpha",
            intervention_type="p_heavy",
            sentence_texts=["ai paraphrase"],
            sentence_lengths=[13],
            true_labels=[1],
            predicted_labels=[1],
            probabilities=[[0.05, 0.90, 0.05]],
        ))
        samples.append(EvaluationSample(
            sample_id=f"g_{i}",
            document_id=f"doc_g_{i % 5}",
            split="test",
            topic="cs",
            generator_family="gen_beta",
            intervention_type="g_independent",
            sentence_texts=["ai generated"],
            sentence_lengths=[12],
            true_labels=[2],
            predicted_labels=[2],
            probabilities=[[0.02, 0.03, 0.95]],
        ))

    cal = _compute_calibration_and_safety(samples)
    assert cal["sentence_count"] == 200
    assert 0.0 <= cal["multiclass_ece_15bin"] < 0.2
    assert 0.0 <= cal["binary_ai_ece_15bin"] < 0.2
    assert len(cal["reliability_bins_binary_ai"]) == 15

    # Low-FPR operating points must strictly respect alpha=0.01 and alpha=0.05 even with score ties
    f1 = cal["low_fpr_operating_points"]["fpr_1pct"]
    f5 = cal["low_fpr_operating_points"]["fpr_5pct"]
    assert f1["actual_human_fpr"] <= 0.01 + 1e-12
    assert f5["actual_human_fpr"] <= 0.05 + 1e-12
    assert f1["overall_ai_tpr"] >= 0.99
    assert set(f1["by_generator_tpr"].keys()) == {"gen_alpha", "gen_beta"}

    # Selective abstention monotonic coverage & 6 grid points
    curve = cal["selective_abstention"]
    assert [row["target_coverage"] for row in curve] == [1.0, 0.95, 0.90, 0.85, 0.80, 0.70]
    assert all(row["kept_sentences"] > 0 for row in curve)

    # Perfect calibrated binary-free test (prob=1.0 on true label) -> ECE == 0.0
    perfect = [
        EvaluationSample(
            sample_id=f"perf_{c}",
            document_id=f"d_{c}",
            split="test",
            topic="t",
            generator_family="human" if c == 0 else "gen_alpha",
            intervention_type="human" if c == 0 else "g_independent",
            sentence_texts=["s"],
            sentence_lengths=[1],
            true_labels=[c],
            predicted_labels=[c],
            probabilities=[[1.0 if c == 0 else 0.0, 1.0 if c == 1 else 0.0, 1.0 if c == 2 else 0.0]],
        )
        for c in (0, 1, 2)
    ]
    cal_perf = _compute_calibration_and_safety(perfect)
    assert cal_perf["multiclass_ece_15bin"] == 0.0
    assert cal_perf["binary_ai_ece_15bin"] == 0.0
    assert cal_perf["multiclass_brier"] == 0.0

    md = render_eval_markdown({
        "split": "test",
        "checkpoint": "dummy",
        "truncated_examples": 0,
        "overall": {
            "sequence_count": 1, "sentence_count": 3, "accuracy": 1.0, "macro_f1": 1.0,
            "f1_H": 1.0, "f1_P": 1.0, "f1_G": 1.0, "auroc": 1.0, "auprc": 1.0,
            "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        },
        "calibration_and_safety": cal,
    })
    assert "## 5. Calibration, Low-FPR Operating Points & Selective Abstention" in md


def test_delta_checkpoint_strip_and_reload_bit_exact():
    class TinyLayer(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d)
            self.self_attn.v_proj = nn.Linear(d, d)

    class TinyEnc(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.layers = nn.ModuleList([TinyLayer(d), TinyLayer(d)])

    torch.manual_seed(7)
    base_state = TinyEnc(16).state_dict()

    enc_full = TinyEnc(16)
    enc_full.load_state_dict(base_state)
    q = torch.linalg.qr(torch.randn(16, 4))[0].T.contiguous()
    inject_gips_dora_into_backbone(enc_full, q, rank=4, num_layers=1, adapter_mode="gips_dora_soft")
    with torch.no_grad():
        enc_full.layers[1].self_attn.q_proj.A.add_(0.05)
        enc_full.layers[1].self_attn.q_proj.B.normal_(0.0, 0.1)
        enc_full.layers[1].self_attn.v_proj.B.normal_(0.0, 0.1)

    full_sd = {k: v.clone() for k, v in enc_full.state_dict().items()}
    ckpt = {
        "model_state_dict": {"dora_proj.weight": torch.randn(16, 16), "dora_proj.B": torch.randn(16, 4)},
        "encoder_adapter_state_dict": full_sd,
    }
    delta = strip_peft_checkpoint_to_delta(ckpt, original_sha256="abc123", original_label="orig/checkpoint.pt")
    assert delta["model_state_dict"].keys() == ckpt["model_state_dict"].keys()
    assert not any(is_frozen_backbone_base_key(k) for k in delta["encoder_adapter_state_dict"])

    enc_rehydrated = TinyEnc(16)
    enc_rehydrated.load_state_dict(base_state)
    inject_gips_dora_into_backbone(enc_rehydrated, q, rank=4, num_layers=1, adapter_mode="gips_dora_soft")
    enc_rehydrated.load_state_dict(delta["encoder_adapter_state_dict"], strict=False)

    enc_full.eval()
    enc_rehydrated.eval()
    x = torch.randn(3, 16)
    with torch.no_grad():
        y1 = enc_full.layers[1].self_attn.q_proj(x)
        y2 = enc_rehydrated.layers[1].self_attn.q_proj(x)
    assert torch.equal(y1, y2)


def test_real_xlmr_and_qwen_checkpoint_strip_shapes():
    xlmr_ckpt = Path("outputs/full_study_gcp/xlmr_large/runs/xlmr-large_gips_dora_L4_s42/checkpoint.pt")
    qwen_ckpt = Path("outputs/full_study_gcp/qwen25_3b/runs/qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42/checkpoint.pt")
    if xlmr_ckpt.is_file():
        raw = torch.load(xlmr_ckpt, map_location="cpu", weights_only=False)
        delta = strip_peft_checkpoint_to_delta(raw)
        assert delta["model_state_dict"].keys() == raw["model_state_dict"].keys()
        assert len(delta["encoder_adapter_state_dict"]) > 0
        assert all(
            k.endswith((".A", ".B", ".magnitude", ".Q_gips", ".A_gips"))
            for k in delta["encoder_adapter_state_dict"]
        )
    if qwen_ckpt.is_file():
        raw_q = torch.load(qwen_ckpt, map_location="cpu", weights_only=False)
        delta_q = strip_peft_checkpoint_to_delta(raw_q)
        assert delta_q["model_state_dict"].keys() == raw_q["model_state_dict"].keys()
        assert len(delta_q["encoder_adapter_state_dict"]) > 0


def test_stage4_phase2b_profiles_and_aggregator_dry_run(tmp_path):
    geom_x, jobs_x = build_profile_jobs("gcp_phase2b_xlmr_topup")
    assert len(geom_x) == 1
    assert len(jobs_x) == 6
    assert all(j.epochs == 8 and j.min_epochs == 5 for j in jobs_x)
    assert {j.seed for j in jobs_x} == {43, 44}

    geom_q, jobs_q = build_profile_jobs("gcp_phase2b_qwen_geom")
    assert len(geom_q) == 1 and tuple(geom_q[0].ranks) == (8, 16, 32)
    assert jobs_q == []

    study_root = Path("outputs/full_study_gcp")
    plan_path = Path("configs/generation_plan_5seen_9unseen_vllm.json")
    if study_root.is_dir() and plan_path.is_file():
        payload = aggregate_study(
            study_root=study_root,
            plan_path=plan_path,
            output_dir=tmp_path,
            bootstrap_resamples=200,
            require_document_bootstrap=True,
        )
        assert payload["n_discovered_runs"] in (32, 38)
        assert (tmp_path / "PAPER_FINAL_TABLES.tex").is_file()
        tex = (tmp_path / "PAPER_FINAL_TABLES.tex").read_text(encoding="utf-8")
        assert tex.count("{") == tex.count("}")


def test_post_training_subspace_retention_exact_and_orthogonal():
    assert _normalize_adapter_prefix("encoder.layer.20.attention.self.query") == "layer.20.attention.self.query"
    assert _normalize_adapter_prefix("layers.32.self_attn.q_proj") == "layer.32.self_attn.q_proj"

    d_in, d_out, rank = 32, 24, 4
    q_full = torch.linalg.qr(torch.randn(d_in, rank * 2, dtype=torch.float64))[0]
    q_cols = q_full[:, :rank].numpy()
    q_perp = q_full[:, rank:]

    b_mat = torch.randn(d_out, rank, dtype=torch.float64)
    # 100% inside Q_GIPS
    a_in = torch.from_numpy(q_cols.T)
    res_in = compute_matrix_subspace_retention(a_mat=a_in, b_mat=b_mat, q_cols=q_cols)
    assert abs(res_in["retention_lowrank"] - 1.0) < 1e-12
    assert abs(res_in["retention_a"] - 1.0) < 1e-12

    # 100% orthogonal to Q_GIPS
    a_out = q_perp.T
    res_out = compute_matrix_subspace_retention(a_mat=a_out, b_mat=b_mat, q_cols=q_cols)
    assert res_out["retention_lowrank"] < 1e-12
    assert res_out["retention_a"] < 1e-12
