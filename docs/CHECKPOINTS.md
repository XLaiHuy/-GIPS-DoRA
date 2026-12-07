# Checkpoint Registry and Verification (`35` Neural Checkpoints)

This document records the authoritative SHA-256 inventory of all **35 `.pt` checkpoints** across the 38-run `GIPS-DoRA` study (`6` neural baselines, `19` `XLM-R-large` runs, `10` `Qwen2.5-3B` runs; `3` `TF-IDF+SVM` runs are non-neural).

## Curated GitHub Release Flagships (`6` Checkpoints, `seed=42`)

| Asset Filename | Backbone | Role | Unseen F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR ↑ | Size (Bytes) | SHA-256 Prefix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `xlmr-large_dora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Matched Unconstrained DoRA Encoder Baseline | 0.7654 | 0.7706 | 0.7656 | 0.1149 | 0.7951 | 125,683,373 | `8626bdb811ff3458...` |
| `xlmr-large_gips_dora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Primary Encoder Flagship (`gips_dora` hard, 50% low-rank params) | 0.7845 | 0.7494 | 0.7403 | 0.1516 | 0.7963 | 125,683,565 | `04c4f7ad52e36d65...` |
| `xlmr-large_lora_L4_s42.pt` | FacebookAI/xlm-roberta-large | Matched Standard LoRA Encoder Baseline | 0.7718 | 0.7606 | 0.7604 | 0.1027 | 0.7899 | 125,625,926 | `f246b275f22ab731...` |
| `qwen25-3b_dora_L4_bf16_s42.pt` | Qwen/Qwen2.5-3B | Matched Unconstrained DoRA Decoder Baseline | 0.7331 | 0.7175 | 0.7109 | 0.1493 | 0.6947 | 297,473,481 | `05679ba7ca611cf6...` |
| `qwen25-3b_gips_dora_L4_bf16_dir_s42.pt` | Qwen/Qwen2.5-3B | Hard GIPS-DoRA Decoder Variant (Highest single-seed Decoder OOD F1) | 0.7536 | 0.6966 | 0.6651 | 0.1619 | 0.7159 | 297,473,673 | `6d4482061a0b0dc6...` |
| `qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42.pt` | Qwen/Qwen2.5-3B | Primary Decoder Flagship (`gips_dora_soft` BF16, `p=0.0004` over 3 seeds) | 0.7488 | 0.7211 | 0.7001 | 0.1486 | 0.7172 | 299,707,327 | `48e6fa6e5f4589fc...` |

---

## Full `35`-Checkpoint Registry (`kaggle_checkpoints_gips_dora`)

| Run ID | Tier | Role | Unseen F1 | Overall F1 | Size (Bytes) | Full SHA-256 Digest |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `bilstm_crf_s42` | Tier 2 (Deep Baseline) | — | 0.5838 | 0.5246 | 12,636,965 | `4940916ce80e7ff33ddd4ce0564a92b22be9f70354ec4eeef8ea86dded97d73f` |
| `bilstm_crf_s43` | Tier 2 (Deep Baseline) | — | 0.5744 | 0.5211 | 12,636,965 | `04f22c73fa77cc2652ccb679388b20a0f4aee35719a56630e1c52951636f5a28` |
| `bilstm_crf_s44` | Tier 2 (Deep Baseline) | — | 0.5712 | 0.5115 | 12,636,965 | `42fb57424ec5a05e1752ec9e2a7641270307bced1d4f3ed2f52a72ca552fafe5` |
| `textcnn_s42` | Tier 2 (Deep Baseline) | — | 0.6313 | 0.5633 | 9,559,729 | `8e4a0a25f7ae6199aa2d0ec9943c6d16e16df3dbb8e460f6f600d85573765993` |
| `textcnn_s43` | Tier 2 (Deep Baseline) | — | 0.6492 | 0.5891 | 9,559,729 | `7a0e3f429430fadd63b9fd28187784ac202f1c216110189ce969f7cecca80203` |
| `textcnn_s44` | Tier 2 (Deep Baseline) | — | 0.6343 | 0.5727 | 9,559,729 | `ea06c0b1690fa6ab4a660b28af09aa3ff82fa61ef48b206c855c2c92f1343920` |
| `qwen25-3b_dora_L4_bf16_s42` | Tier 3 (Decoder LLM) | Flagship | 0.7331 | 0.7175 | 297,473,481 | `05679ba7ca611cf695814f871eea58d75aacb56d900b3bcb2c98c7d23f8bd14d` |
| `qwen25-3b_dora_L4_bf16_s43` | Tier 3 (Decoder LLM) | — | 0.7168 | 0.6921 | 297,473,481 | `78dd4ef1ec0e0de7e6e652420d858bf84756fc152b7d5976c2c588c8f41dad8d` |
| `qwen25-3b_dora_L4_bf16_s44` | Tier 3 (Decoder LLM) | — | 0.7354 | 0.6850 | 297,473,481 | `828f18dd2ecca6ce179af95e941116f0a3e4d29962154bed0e58620c095c8944` |
| `qwen25-3b_gips_dora_L4_bf16_dir_s42` | Tier 3 (Decoder LLM) | Flagship | 0.7536 | 0.6966 | 297,473,673 | `6d4482061a0b0dc636dabee95912ed462cc2cfbe038dd05f0012dc8784c017fc` |
| `qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s42` | Tier 3 (Decoder LLM) | Flagship | 0.7488 | 0.7211 | 299,707,327 | `48e6fa6e5f4589fcae2f172c9ddc0274fd9ab226585f57682d75e64d1fbb0a0e` |
| `qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s43` | Tier 3 (Decoder LLM) | — | 0.7541 | 0.7127 | 299,707,135 | `276b8e0f27122d90155964665be3e98bf1f3a54447a9a2fc3d68a7fe9a988eb9` |
| `qwen25-3b_gips_dora_soft_L4_bf16_dir_cos_lam0p15_s44` | Tier 3 (Decoder LLM) | — | 0.7115 | 0.6733 | 299,707,135 | `a8b3febb477f7116b0c4753d8b23a17e43b55b6c0a9534e0d4ef49eb67f27d7a` |
| `qwen25-3b_gips_dora_soft_L4_nf4_dir_cos_lam0p15_s42` | Tier 3 (Decoder LLM) | — | 0.7518 | 0.7084 | 299,707,327 | `dcb4ef6b5b91109e277141c6971f0a199fc83dd76ee13727ef2e0276ecff15a6` |
| `qwen25-3b_lora_L4_bf16_s42` | Tier 3 (Decoder LLM) | — | 0.7345 | 0.7134 | 297,386,262 | `11d51f45bfccbe00792999656bf6a6d899a4f33d37e625012ee46ff180cb35e7` |
| `qwen25-3b_random_fixed_dora_L4_bf16_s42` | Tier 3 (Decoder LLM) | — | 0.7318 | 0.6923 | 297,473,609 | `f7ebc7e3eb42c79e2286c48c3093bc6e88f1d5555c41b8878e97a0411e120086` |
| `xlmr-large_dora_L4_s42` | Tier 3 (PEFT Encoder) | Flagship | 0.7654 | 0.7706 | 125,683,373 | `8626bdb811ff34587edbe10bbf8eb9347032a733115f0c4cec3246283c721d7d` |
| `xlmr-large_dora_L4_s43` | Tier 3 (PEFT Encoder) | — | 0.7751 | 0.7541 | 125,683,373 | `701067a9b62d0995db9b08f17dd70ebc0dc15f687c7d73e31d9bbfb66229cb7e` |
| `xlmr-large_dora_L4_s44` | Tier 3 (PEFT Encoder) | — | 0.7647 | 0.7546 | 125,683,373 | `ebe12d180afe3e4793a26b27c45bc8c5d9ac072c013002c89e5ec715ba244380` |
| `xlmr-large_gips_dora_L4_s42` | Tier 3 (PEFT Encoder) | Flagship | 0.7845 | 0.7494 | 125,683,565 | `04c4f7ad52e36d65aad04d4dd89e5636137dcd7fcb941768a35a5516dbf506b9` |
| `xlmr-large_gips_dora_L4_s43` | Tier 3 (PEFT Encoder) | — | 0.7614 | 0.7600 | 125,683,565 | `da0a8fafced9d39cae6c54002ae5b9485c42a7fc807ac99dcffd8daaefc64471` |
| `xlmr-large_gips_dora_L4_s44` | Tier 3 (PEFT Encoder) | — | 0.7637 | 0.7382 | 125,683,565 | `a83563f409b59e4467f2da5644c4f6b301813436a28c025f04c069423218c054` |
| `xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s42` | Tier 3 (PEFT Encoder) | — | 0.7820 | 0.7596 | 126,539,679 | `5122adf49cb86cdb8e3fdfd1dc80d97acd9248d3c79045f7d2443ce0639ef3c2` |
| `xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s43` | Tier 3 (PEFT Encoder) | — | 0.7597 | 0.7442 | 126,539,679 | `274a2754eed925844d5d99498686e4fd01127a54f31d8b663638ea7151074a71` |
| `xlmr-large_gips_dora_soft_L4_dir_const_lam0p15_s44` | Tier 3 (PEFT Encoder) | — | 0.7424 | 0.7505 | 126,539,679 | `1a4f88f38bd9a2206a13e980805319071594db166ea380c471e07355658a1bc2` |
| `xlmr-large_gips_dora_soft_L4_dir_cos_lam0p0_s42` | Tier 3 (PEFT Encoder) | — | 0.7767 | 0.7627 | 126,539,679 | `fe05d9e87b24ce123ed0b82a329b61ce5dde5a47336a5d91d7c91d81aa81d35f` |
| `xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s42` | Tier 3 (PEFT Encoder) | — | 0.7793 | 0.7519 | 126,539,871 | `66e1f1feef9d6fc9f3fbab470876ba28282344b87161ac3b839c0bdbde06cf06` |
| `xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s43` | Tier 3 (PEFT Encoder) | — | 0.7424 | 0.7398 | 126,539,679 | `12bc401f25213b705a9e2bfa70f08c31eceaf44e6ae2a06f402855037f1319a4` |
| `xlmr-large_gips_dora_soft_L4_dir_cos_lam0p15_s44` | Tier 3 (PEFT Encoder) | — | 0.7252 | 0.7522 | 126,539,679 | `0ecfe592314904ad1ff02e459f3c2232246caa174feef9f48a2da4af1fb9fe60` |
| `xlmr-large_gips_dora_soft_L4_dir_cos_lam0p5_s42` | Tier 3 (PEFT Encoder) | — | 0.7799 | 0.7487 | 126,539,679 | `3217865095c8b4c99ae6ebe44f5eaee131bc01a8f3c8b5abc2eacff1382be5f9` |
| `xlmr-large_gips_dora_soft_L4_raw_cos_lam0p15_s42` | Tier 3 (PEFT Encoder) | — | 0.7603 | 0.7376 | 126,539,871 | `8a7bdec34c975df5c760e99942516c21ad434c561278b85ab0f218c36bfefc17` |
| `xlmr-large_lora_L4_s42` | Tier 3 (PEFT Encoder) | Flagship | 0.7718 | 0.7606 | 125,625,926 | `f246b275f22ab731cedeb48d1a9f0618b260e4187e088069581fae2728c9906a` |
| `xlmr-large_lora_L4_s43` | Tier 3 (PEFT Encoder) | — | 0.7718 | 0.7559 | 125,625,926 | `b5aec6212e26b65adc6bb0f2f2515d8094236ba6f409a58e8ce3dd48249a0027` |
| `xlmr-large_lora_L4_s44` | Tier 3 (PEFT Encoder) | — | 0.7664 | 0.7543 | 125,625,926 | `1ee2ba871250b1a212422268141340d9cfe445221adb821bcdf0c398ad8d3948` |
| `xlmr-large_random_fixed_dora_L4_s42` | Tier 3 (PEFT Encoder) | — | 0.7697 | 0.7213 | 125,683,437 | `bbe63b2609c0958d4db51d971d8b62b668f7be9ad3097d21a34d4a5aae3660eb` |

---

## Base HuggingFace Models

- **Bidirectional Encoder:** `FacebookAI/xlm-roberta-large`
- **Causal Decoder LLM:** `Qwen/Qwen2.5-3B`

## Regenerating Manifests & Verifying Digests
```bash
python scripts/build_paper_release_artifacts.py --verify
python scripts/build_kaggle_bundles.py --verify
```
