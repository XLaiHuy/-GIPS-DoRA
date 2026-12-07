# Checkpoint Registry and Verification

This directory catalogs all **35 trained `.pt` checkpoints** from the unified **38-run** `GIPS-DoRA` study (35 neural `.pt` runs across Tier 2 deep baselines, `XLM-R-large`, and `Qwen2.5-3B`, plus 3 classical `TF-IDF+SVM` runs recorded in `results/eval_summaries/`).

Because individual Transformer checkpoints are `125 MB–300 MB` (`> 100 MB` GitHub limit; `5.07 GiB` total), `.pt` binaries are distributed outside standard Git:
- **6 Curated Flagship Checkpoints (`~1.2 GB`):** Staged for GitHub Releases (`release_bundles/github_release_flagships/`).
- **Full 35-Checkpoint Archive (`~5.07 GiB`):** Staged for Kaggle Dataset hosting (`release_bundles/kaggle_checkpoints_gips_dora/`).

Every digest in [`CHECKPOINT_MANIFEST.json`](CHECKPOINT_MANIFEST.json) is verified bit-for-bit against [`REMOTE_SHA256SUMS.txt`](../results/manifests/REMOTE_SHA256SUMS.txt) and [`REEVAL_PARITY_REPORT.json`](../results/manifests/REEVAL_PARITY_REPORT.json) (`max_abs_f1_diff = 0.0`).

---

## Curated Flagship Checkpoints (`6` Models, `seed=42`)

| Checkpoint Asset | Backbone | Scientific Role | Unseen F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR ↑ | Size (Bytes) | SHA-256 Prefix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `xlmr-large_dora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Matched Unconstrained DoRA Encoder Baseline | 0.7654 | 0.7706 | 0.7656 | 0.1149 | 0.7951 | 125,683,373 | `8626bdb811ff3458...` |
| `xlmr-large_gips_dora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Primary Encoder Flagship (`gips_dora` hard, 50% low-rank params) | 0.7845 | 0.7494 | 0.7403 | 0.1516 | 0.7963 | 125,683,565 | `04c4f7ad52e36d65...` |
| `xlmr-large_lora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Matched Standard LoRA Encoder Baseline | 0.7718 | 0.7606 | 0.7604 | 0.1027 | 0.7899 | 125,625,926 | `f246b275f22ab731...` |
| `qwen25-3b_dora_L4_bf16_s42.pt` | Qwen/Qwen2.5-3B | Matched Unconstrained DoRA Decoder Baseline | 0.7331 | 0.7175 | 0.7109 | 0.1493 | 0.6947 | 297,473,481 | `05679ba7ca611cf6...` |
| `qwen25-3b_gips_dora_L4_bf16_dir_s42.pt` | Qwen/Qwen2.5-3B | Hard GIPS-DoRA Decoder Variant (Highest single-seed Decoder OOD F1) | 0.7536 | 0.6966 | 0.6651 | 0.1619 | 0.7159 | 297,473,673 | `6d4482061a0b0dc6...` |
| `qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42.pt` | Qwen/Qwen2.5-3B | Primary Decoder Flagship (`gips_dora_soft` BF16, `p=0.0004` over 3 seeds) | 0.7488 | 0.7211 | 0.7001 | 0.1486 | 0.7172 | 299,707,327 | `48e6fa6e5f4589fc...` |

> [!NOTE]
> Metrics above reflect each single `seed=42` checkpoint file. See [`results/tables/PAPER_FINAL_TABLES.md`](../results/tables/PAPER_FINAL_TABLES.md) and [`docs/RESULTS_AND_ABLATIONS.md`](../docs/RESULTS_AND_ABLATIONS.md) for the **3-seed means ± std** (`xlmr-large gips_dora` 3-seed ECE = `0.1014`, Unseen F1 = `0.7699`). Complete 64-character SHA-256 digests appear in [`CHECKPOINT_MANIFEST.json`](CHECKPOINT_MANIFEST.json) and [`docs/CHECKPOINTS.md`](../docs/CHECKPOINTS.md).

---

## Frozen Pretrained Backbones

Checkpoints store only adapter parameters and the hierarchical detector head; frozen backbones load automatically from HuggingFace Hub:
- `FacebookAI/xlm-roberta-large` (`560M` parameters, bidirectional encoder, FP32)
- `Qwen/Qwen2.5-3B` (`3B` parameters, causal decoder, BF16 / NF4)

## Verify Present Checkpoints Against Manifest
```bash
python scripts/build_paper_release_artifacts.py --verify
```
