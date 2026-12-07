# Reproducibility & Verification Guide (`GIPS-DoRA`)

All scripts support both direct canonical JSONL files and pre-split Kaggle dataset directories (`human/`, `counterfactual/`, `hybrid/`) via [`expand_jsonl_paths`](../src/training/gips_pipeline.py).

---

## 1. Environment Setup

```bash
pip install -r requirements.txt
```

Verify core unit tests, diagram vector audits, and release manifest consistency:
```bash
pytest tests/test_phase2b_closure.py tests/test_full_study_prep.py tests/test_stage3_to_5_pipeline.py tests/test_paper_release_packaging.py -v
```

---

## 2. Dataset & Checkpoint Acquisition (Kaggle / GitHub Releases)

1. Download the **Dataset Bundle** (`kaggle_dataset_gips_dora`) and place or symlink it under `data/` (or pass its `human/`, `counterfactual/`, `hybrid/` folders directly to CLI arguments).
2. Optional: Download the **6 Flagship Checkpoints** from GitHub Releases or all **35 Checkpoints** from Kaggle (`kaggle_checkpoints_gips_dora`), then verify digests:
   ```bash
   python scripts/build_paper_release_artifacts.py --verify
   python scripts/build_kaggle_bundles.py --verify-only
   ```

---

## 3. Running Evaluation from a Trained Checkpoint

Example evaluating `xlmr-large_gips_dora_L4_s42.pt` across the `9` unseen test LLMs + hybrid segmentation + calibration & low-FPR safety (using pre-split Kaggle directories):

```bash
python scripts/evaluate_detector.py \
  --checkpoint release_bundles/github_release_flagships/xlmr-large_gips_dora_L4_s42.pt \
  --human-splits-dir release_bundles/kaggle_dataset_gips_dora/human \
  --counterfactual-files release_bundles/kaggle_dataset_gips_dora/counterfactual \
  --hybrid-files release_bundles/kaggle_dataset_gips_dora/hybrid \
  --split test \
  --generator-models google/gemma-4-31B-it Qwen/Qwen3.8-27B anthropic/claude-haiku-5.5 gemini-3.5-flash-lite mistralai/mistral-small-2603 MiniMaxAI/MiniMax-M3 poolside/laguna-xs-2.1 moonshotai/Kimi-K2.6 nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B \
  --batch-size 64 \
  --device auto \
  --amp auto \
  --drop-truncated-sentences \
  --output-dir outputs/re_eval_xlmr_s42
```

---

## 4. Training from Scratch (`Tier 1–3`)

### Single-Run GIPS-DoRA Training (`XLM-R-large` or `Qwen2.5-3B`)
```bash
python scripts/train_gips_dora.py \
  --human-splits-dir release_bundles/kaggle_dataset_gips_dora/human \
  --counterfactual-files release_bundles/kaggle_dataset_gips_dora/counterfactual \
  --hybrid-files release_bundles/kaggle_dataset_gips_dora/hybrid \
  --encoder-model FacebookAI/xlm-roberta-large \
  --adapter-mode gips_dora \
  --adapt-backbone-layers 4 \
  --directional-gips \
  --rank 16 \
  --seed 42 \
  --output-dir outputs/train_xlmr_gips_s42
```

### Full Multi-Seed GPU Campaign (`38` Runs on 24 GB GPU)
```bash
export OUT_BASE="$(pwd)/outputs/full_study_rerun"
export EPOCHS_OVERRIDE="8"
export MIN_EPOCHS_OVERRIDE="5"
export QWEN_BATCH_SIZE="16"
bash scripts/gcp_launch_full_study.sh

# Top-up XLM-R multi-seed runs & symmetric Qwen r=(8,16,32) geometry sweep:
python scripts/run_stage4_experiments.py --profile gcp_phase2b_xlmr_topup --skip-geometry --epochs-override 8 --min-epochs-override 5 --plan configs/generation_plan_5seen_9unseen_vllm.json --output-root "${OUT_BASE}/xlmr_large"
python scripts/run_stage4_experiments.py --profile gcp_phase2b_qwen_geom --only-geometry --plan configs/generation_plan_5seen_9unseen_vllm.json --output-root "${OUT_BASE}/qwen25_3b"
```

---

## 5. Regenerating Paper Tables, Subspace Retention & Vector Figures

1. **Aggregate `PAPER_FINAL_TABLES`, `CALIBRATION_AND_SAFETY_TABLES`, and `10,000`-resample bootstrap stats:**
   ```bash
   python scripts/aggregate_full_study_paper.py \
     --study-root outputs/full_study_gcp \
     --plan configs/generation_plan_5seen_9unseen_vllm.json \
     --output-dir outputs/full_study_gcp \
     --bootstrap-resamples 10000 \
     --seed 42 \
     --require-document-bootstrap
   ```
2. **Compute Post-Training $\mathcal{R}_{\text{GIPS}}$ Retention (`29` PEFT checkpoints) & `fig1..fig4`:**
   ```bash
   python scripts/analyze_post_training_subspace_and_plots.py --study-root outputs/full_study_gcp
   ```
3. **Build & Verify 3D Vector Architecture / Pipeline Diagrams (`arch_01..arch_04`):**
   ```bash
   python scripts/build_paper_diagrams.py --verify
   ```
