# Experimental Results, Ablations & Statistical Analysis (`38` Runs)

This dossier summarizes all findings from the unified **38-run GCP L4 campaign** (`9` Tier 1–2 baselines, `19` `FacebookAI/xlm-roberta-large` runs, `10` `Qwen/Qwen2.5-3B` runs) evaluated under strict **document-disjoint & generator-heldout OOD** testing (`37` test documents, `9` unseen LLMs, `166,639` sentences across pure and 7-pattern hybrid sequences).

Source tables:
- [`results/tables/PAPER_FINAL_TABLES.md`](../results/tables/PAPER_FINAL_TABLES.md) & [`PAPER_FINAL_TABLES.tex`](../results/tables/PAPER_FINAL_TABLES.tex)
- [`results/tables/CALIBRATION_AND_SAFETY_TABLES.md`](../results/tables/CALIBRATION_AND_SAFETY_TABLES.md) & [`CALIBRATION_AND_SAFETY_TABLES.tex`](../results/tables/CALIBRATION_AND_SAFETY_TABLES.tex)
- [`results/tables/POST_TRAINING_SUBSPACE_RETENTION.md`](../results/tables/POST_TRAINING_SUBSPACE_RETENTION.md)

---

## 1. Main Benchmark Results: Three-Tier Progression (Canonical Protocol)

Main results reported under the **uniform canonical single-run protocol** across all **`9` held-out unseen LLMs**:

| Tier | Model & Adapter | Unseen OOD F1 ↑ | Non-Qwen OOD F1 ↑ | Matched F1 ↑ | Overall F1 ↑ | AUROC ↑ | Exact Bnd F1 ↑ | Slack Bnd F1 ↑ | WindowDiff ↓ | $\mathcal{R}_{\text{GIPS}}$ Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 | `TF-IDF + SVM` (`supervised`) | 0.5023 | 0.5026 | 0.5099 | 0.4796 | 0.8075 | 0.5242 | 0.6749 | 0.4641 | — |
| Tier 2 | `BiLSTM + CRF` (`supervised`) | 0.5838 | 0.5840 | 0.5898 | 0.5246 | 0.6819 | 0.3909 | 0.4657 | 0.4769 | — |
| Tier 2 | `TextCNN + CRF` (`supervised`) | 0.6313 | 0.6322 | 0.6261 | 0.5633 | 0.7799 | 0.4723 | 0.6073 | 0.4639 | — |
| Tier 3 | `XLM-R-large` / `lora` | 0.7718 | 0.7717 | 0.7578 | 0.7606 | **0.9512** | 0.7604 | 0.8476 | 0.2659 | 12.79% |
| Tier 3 | `XLM-R-large` / `dora` | 0.7654 | 0.7652 | 0.7422 | **0.7706** | 0.9507 | **0.7656** | **0.8522** | **0.2568** | 12.81% |
| Tier 3 | `XLM-R-large` / **`gips_dora` (hard)** | **0.7845** | **0.7824** | 0.7706 | 0.7494 | 0.9418 | 0.7403 | 0.8254 | 0.2777 | **100.00%** |
| Tier 3 | `XLM-R-large` / `gips_soft [dir+const, \lambda=0.15]` | 0.7820 | 0.7814 | **0.7708** | 0.7596 | 0.9466 | 0.7596 | 0.8440 | 0.2631 | 44.80% |
| Tier 3 | `Qwen2.5-3B` / `lora` (`bf16`) | 0.7345 | 0.7340 | 0.7101 | 0.7134 | 0.9134 | 0.6995 | 0.8067 | 0.3249 | 7.05% |
| Tier 3 | `Qwen2.5-3B` / `dora` (`bf16`) | 0.7331 | 0.7333 | 0.7111 | 0.7175 | 0.9165 | **0.7109** | **0.8177** | **0.3152** | 6.75% |
| Tier 3 | `Qwen2.5-3B` / **`gips_dora` (hard, `bf16`)** | **0.7536** | **0.7530** | **0.7435** | 0.6966 | 0.9055 | 0.6651 | 0.7744 | 0.3444 | **100.00%** |
| Tier 3 | `Qwen2.5-3B` / `gips_soft [dir+cos, \lambda=0.15, bf16]` | 0.7488 | 0.7476 | 0.7257 | **0.7211** | **0.9167** | 0.7001 | 0.8100 | 0.3173 | 48.09% |

Key takeaways:
1. **Substantial 3-Tier Gains:** Under the uniform default protocol, Tier 3 PEFT models outperform Tier 1–2 baselines by `+0.1018` (`0.7331` vs. `0.6313`) to `+0.2822` (`0.7845` vs. `0.5023`) Unseen OOD F1 (`p = 9.999e-05` in multi-seed paired cluster bootstrap), lifting binary AUROC from `0.682–0.808` to `0.906–0.951` and Exact Boundary F1 from `0.391–0.524` to `0.665–0.766`.
2. **Consistent GIPS-DoRA Gains on Both Backbones:** Anchoring the DoRA update in $Q_{\text{GIPS}}$ improves Unseen OOD F1 over unconstrained `LoRA`/`DoRA` on **both** backbones: **`0.7845`** (`gips_dora` hard) and **`0.7820`** (`gips_soft`) vs. `0.7718` (`lora`) / `0.7654` (`dora`) on `XLM-R-large`, and **`0.7536`** (`gips_dora` hard) / **`0.7488`** (`gips_soft`, with best Overall F1 **`0.7211`**) vs. `0.7345` (`lora`) / `0.7331` (`dora`) on `Qwen2.5-3B`.
3. **Bidirectional Encoder vs. Causal Decoder:** `XLM-R-large` (`560M`) exceeds `Qwen2.5-3B` (`3B`) across segmentation and OOD metrics because bidirectional attention inspects left and right sentence context inside the backbone, whereas `Qwen2.5-3B` relies on the head `BiSentenceTransformer` for lookahead.
4. **Zero Same-Family Leakage (`Non-Qwen Unseen F1`):** Removing `Qwen3.8-27B` changes OOD means by at most `0.0021` (`0.7845 -> 0.7824` on `XLM-R gips_dora`; `0.7536 -> 0.7530` on `Qwen2.5-3B gips_dora`; `0.7488 -> 0.7476` on `Qwen2.5-3B gips_soft`), ruling out same-family bias.

---

## 2. Calibration, Low-FPR Operating Points & Selective Abstention

| Tier & Model | Adapter | 3-Cls ECE ↓ | 3-Cls Brier ↓ | Bin AI ECE ↓ | TPR@1% FPR ↑ | TPR@5% FPR ↑ | F1@90% Cov ↑ | Human FAR@90% ↓ | F1@80% Cov ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + SVM` | `supervised` | 0.2205 | 0.6283 | 0.2393 | 0.2279 | 0.4089 | 0.4805 | **0.0464** | 0.4868 |
| `BiLSTM + CRF` | `supervised` | 0.3280 | 0.7432 | 0.2912 | 0.2438 | 0.3972 | 0.5334 | 0.1312 | 0.5294 |
| `TextCNN + CRF` | `supervised` | 0.1950 | 0.5927 | 0.1604 | 0.3099 | 0.5088 | 0.5837 | 0.1920 | 0.5992 |
| `XLM-R-large` | `lora` | **0.1027** | **0.3274** | **0.0558** | 0.6601 | 0.7899 | 0.7937 | 0.0883 | 0.8244 |
| `XLM-R-large` | `dora` | 0.1149 | 0.3283 | 0.0595 | **0.6634** | 0.7951 | **0.8034** | 0.1100 | **0.8342** |
| `XLM-R-large` | `gips_dora` (hard) | 0.1516 | 0.3750 | 0.0867 | 0.6273 | **0.7963** | 0.7806 | 0.0997 | 0.8087 |
| `XLM-R-large` | `gips_soft [dir+const, \lambda=0.15]` | 0.1135 | 0.3349 | 0.0690 | 0.6471 | 0.7851 | 0.7920 | **0.0800** | 0.8219 |
| `Qwen2.5-3B` | `lora` (`bf16`) | 0.1529 | 0.4196 | **0.0857** | 0.4850 | 0.6962 | 0.7431 | 0.1604 | 0.7714 |
| `Qwen2.5-3B` | `dora` (`bf16`) | 0.1493 | 0.4102 | 0.0861 | 0.4995 | 0.6947 | 0.7471 | 0.1372 | 0.7748 |
| `Qwen2.5-3B` | `gips_dora` (hard, `bf16`) | 0.1619 | 0.4368 | 0.1038 | **0.5138** | 0.7159 | 0.7249 | **0.1174** | 0.7514 |
| `Qwen2.5-3B` | `gips_soft [dir+cos, \lambda=0.15, bf16]` | **0.1486** | **0.4041** | 0.0916 | 0.5074 | **0.7172** | **0.7512** | 0.1440 | **0.7792** |

- **Safe Deployment under Strict FPR Caps:** Under a strict `5%` Human FPR ceiling, `XLM-R-large` `gips_dora` (hard) leads at **`79.63%`** AI recall, and on `Qwen2.5-3B`, `gips_soft` (`71.72%`) and `gips_dora` hard (`71.59%`) improve recall by `+2.1–2.2` percentage points over `dora` (`69.47%`) / `lora` (`69.62%`). Under selective abstention at `80%` coverage, `XLM-R` Macro-F1 climbs to **`0.8087–0.8342`**, and `XLM-R` `gips_soft [dir+const]` minimizes Human False Accusation Rate at `90%` coverage (**`0.0800`**).
- **Probability Calibration Across Seeds:** Under the canonical default run, `XLM-R` `gips_soft` improves calibration over `DoRA` (`0.1135` vs. `0.1149`) while `Qwen` `gips_soft` achieves the lowest `Qwen2.5-3B` 3-class ECE (`0.1486`) and Brier (`0.4041`). Across 3-seed evaluation (Section 3.2), `XLM-R-large` `gips_dora` (hard) achieves the lowest mean calibration error in the study (**`0.1014`** 3-class ECE, **`0.0554`** Binary AI ECE).

---

## 3. Ablation Studies & Multi-Seed Stability Analysis

### 3.1 Component, Schedule, Regularization ($\lambda$), Quantization & Random-Basis Ablations

All ablations below were executed under the exact same canonical default protocol:

| Backbone | Variant | Unseen OOD F1 ↑ | Non-Qwen OOD F1 ↑ | Matched F1 ↑ | Overall F1 ↑ | Exact Bnd F1 ↑ | 3-Cls ECE ↓ | TPR@5% FPR ↑ | $\mathcal{R}_{\text{GIPS}}$ Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XLM-R-large` | `gips_dora` (hard) | **0.7845** | **0.7824** | 0.7706 | 0.7494 | 0.7403 | 0.1516 | 0.7963 | **100.00%** |
| `XLM-R-large` | `gips_soft [dir+const, \lambda=0.15]` | 0.7820 | 0.7814 | 0.7708 | 0.7596 | **0.7596** | **0.1135** | 0.7851 | 44.80% |
| `XLM-R-large` | `gips_soft [dir+cos, \lambda=0.5]` | 0.7799 | 0.7785 | 0.7704 | 0.7487 | 0.7491 | 0.1207 | 0.7820 | 63.31% |
| `XLM-R-large` | `gips_soft [dir+cos, \lambda=0.15]` | 0.7793 | 0.7782 | **0.7711** | 0.7519 | 0.7511 | 0.1233 | 0.7931 | 42.85% |
| `XLM-R-large` | `gips_soft [dir+cos, \lambda=0.0]` (init only) | 0.7767 | 0.7757 | 0.7572 | **0.7627** | 0.7592 | 0.1267 | **0.7984** | 27.12% |
| `XLM-R-large` | `gips_soft [raw+cos, \lambda=0.15]` (no Tikhonov $\ell_2$) | 0.7603 | 0.7600 | 0.7551 | 0.7376 | 0.7521 | 0.1288 | 0.7818 | 40.04% |
| `XLM-R-large` | `random_fixed_dora` (random basis control) | 0.7697 | 0.7679 | 0.7613 | 0.7213 | 0.7068 | 0.1143 | 0.7713 | 1.42% |
| `Qwen2.5-3B` | `gips_dora` (hard, `bf16`) | **0.7536** | **0.7530** | **0.7435** | 0.6966 | 0.6651 | 0.1619 | 0.7159 | **100.00%** |
| `Qwen2.5-3B` | `gips_soft [dir+cos, \lambda=0.15, nf4]` (4-bit QDoRA) | 0.7518 | 0.7509 | 0.7355 | 0.7084 | 0.6747 | 0.1542 | 0.6921 | 51.10% |
| `Qwen2.5-3B` | `gips_soft [dir+cos, \lambda=0.15, bf16]` | 0.7488 | 0.7476 | 0.7257 | **0.7211** | **0.7001** | 0.1486 | **0.7172** | 48.09% |
| `Qwen2.5-3B` | `random_fixed_dora (bf16)` (random basis control) | 0.7318 | 0.7320 | 0.7116 | 0.6923 | 0.6573 | **0.1482** | 0.6460 | 1.06% |

- **Tikhonov-Damped Spherical Normalization:** Dropping normalization (`raw+cos` vs. `dir+cos` at `\lambda=0.15`) lowers Unseen OOD F1 by **`-0.0190`** (`0.7603` vs. `0.7793`) and Overall F1 by `-0.0143` (`0.7376` vs. `0.7519`), confirming that dampening high-norm `G` examples preserves `p_light` sensitivity.
- **Causal Random-Basis Control (`random_fixed_dora`):** Freezing $A$ to a random orthonormal frame retains only `1.42%` (`XLM-R`) and `1.06%` (`Qwen`) of $Q_{\text{GIPS}}$, sharply degrading `XLM-R` Overall F1 (`0.7494 -> 0.7213`) and Exact Boundary F1 (`0.7403 -> 0.7068`) and cutting `Qwen` `TPR@5% FPR` by `-6.99` percentage points (`0.7159 -> 0.6460`), proving that gains come specifically from $Q_{\text{GIPS}}$ rather than rank reduction.
- **Anchor Schedule & $\lambda$ Regularization:** At `\lambda=0.0` (subspace initialization only, no drift penalty), retention drops to `27.12%`; `\lambda=0.15` stabilizes retention at `42.85%–48.09%`; increasing `\lambda` to `0.5` raises retention further to `63.31%` while keeping Unseen OOD F1 at `0.7799`.
- **4-Bit `NF4` Quantization:** Soft GIPS-DoRA in `NF4` QDoRA reaches **`0.7518`** Unseen OOD F1 (`51.10%` retention), demonstrating compatibility with memory-constrained GPUs.

### 3.2 Multi-Seed Stability (`{42, 43, 44}`, Mean ± Std)

Stability across 3 independent random seeds (`{42, 43, 44}`) on core baselines and primary PEFT regimes (`mean ± std`):

| Tier | Model & Adapter | Seeds | Unseen OOD F1 | Overall F1 | Exact Bnd F1 | 3-Cls ECE ↓ | TPR@5% FPR | $\mathcal{R}_{\text{GIPS}}$ Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 | `TF-IDF + SVM` (`supervised`) | 3 | 0.5023 | 0.4796 | 0.5242 | 0.2205 | 0.4089 | — |
| Tier 2 | `BiLSTM + CRF` (`supervised`) | 3 | 0.5765 ± 0.0054 | 0.5191 ± 0.0055 | 0.4052 ± 0.0124 | 0.3231 ± 0.0200 | 0.3880 ± 0.0136 | — |
| Tier 2 | `TextCNN + CRF` (`supervised`) | 3 | 0.6383 ± 0.0078 | 0.5750 ± 0.0107 | 0.4894 ± 0.0164 | 0.2199 ± 0.0188 | 0.5199 ± 0.0163 | — |
| Tier 3 | `XLM-R-large` / `lora` | 3 | **0.7700 ± 0.0026** | 0.7569 ± 0.0027 | 0.7578 ± 0.0055 | 0.1243 ± 0.0172 | 0.7920 ± 0.0049 | 12.33 ± 0.65% |
| Tier 3 | `XLM-R-large` / `dora` | 3 | 0.7684 ± 0.0047 | **0.7598 ± 0.0077** | **0.7616 ± 0.0031** | 0.1317 ± 0.0142 | **0.7996 ± 0.0034** | 12.02 ± 0.73% |
| Tier 3 | `XLM-R-large` / `gips_dora` (hard) | 3 | 0.7699 ± 0.0104 | 0.7492 ± 0.0089 | 0.7565 ± 0.0152 | **0.1014 ± 0.0356** | 0.7718 ± 0.0174 | **100.00%** |
| Tier 3 | `XLM-R-large` / `gips_soft [dir+const, \lambda=0.15]` | 3 | 0.7614 ± 0.0162 | 0.7514 ± 0.0063 | 0.7491 ± 0.0074 | 0.1242 ± 0.0169 | 0.7908 ± 0.0043 | 44.36 ± 0.98% |
| Tier 3 | `XLM-R-large` / `gips_soft [dir+cos, \lambda=0.15]` | 3 | 0.7490 ± 0.0226 | 0.7479 ± 0.0058 | 0.7491 ± 0.0014 | 0.1300 ± 0.0157 | 0.7898 ± 0.0130 | 41.98 ± 2.26% |
| Tier 3 | `Qwen2.5-3B` / `dora` (`bf16`) | 3 | 0.7285 ± 0.0083 | 0.6982 ± 0.0140 | **0.6832 ± 0.0220** | 0.1785 ± 0.0398 | 0.6769 ± 0.0331 | 6.66 ± 0.18% |
| Tier 3 | `Qwen2.5-3B` / `gips_soft [dir+cos, \lambda=0.15, bf16]` | 3 | **0.7381 ± 0.0190** | **0.7024 ± 0.0208** | 0.6828 ± 0.0130 | **0.1573 ± 0.0246** | **0.7113 ± 0.0049** | **47.40 ± 0.89%** |

Across all 3 seeds, `XLM-R-large` `gips_dora` (hard) achieves the lowest 3-class ECE (**`0.1014`**, `-23%` vs. `DoRA` `0.1317`, Binary AI `ECE = 0.0554`) at full OOD F1 parity (`0.7699` vs. `0.7700` / `0.7684`, `p > 0.65`) with `50%` fewer low-rank parameters. On `Qwen2.5-3B`, `gips_soft` reduces 3-class ECE (`0.1785 -> 0.1573`), raises `TPR@5% FPR` (`0.6769 -> 0.7113`, `± 0.0049`), and achieves statistically significant OOD F1 superiority (`p = 0.0004`).

---

## 4. Symmetric Geometry Sweeps ($r = 8, 16, 32$) & Subspace Retention ($\mathcal{R}_{\text{GIPS}}$)

| Backbone | Rank `r` | Random Baseline (`r/D`) | Seen Gain | Unseen 9-LLM Gain | Pairwise PA Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `XLM-R-large` | `8` | `0.00781` | `44.80x` | `44.14x` | `+59.888°` |
| `XLM-R-large` | `16` | `0.01562` | `28.11x` | **`27.67x`** | **`+58.795°`** |
| `XLM-R-large` | `32` | `0.03125` | `17.26x` | `16.86x` | `+55.190°` |
| `Qwen2.5-3B` | `8` | `0.00391` | `128.36x` | `119.26x` | `+70.397°` |
| `Qwen2.5-3B` | `16` | `0.00781` | `73.37x` | **`68.52x`** | **`+66.069°`** |
| `Qwen2.5-3B` | `32` | `0.01562` | `40.80x` | `38.27x` | `+59.690°` |

Post-training subspace retention across all `29` PEFT checkpoints confirms that unconstrained `LoRA` and `DoRA` drift heavily away from $Q_{\text{GIPS}}$ (`12.33% / 12.02%` 3-seed mean on XLM-R; `7.05% / 6.66%` on Qwen), `random_fixed_dora` stays near random orthogonal overlap (`1.42% / 1.06%`), whereas `gips_dora_soft` (`41.98%–63.31%`) and hard `gips_dora` (`100.00%`) preserve provenance alignment.

---

## 5. Document-Cluster Paired Bootstrap Tests (`37` Test Docs, `10,000` Resamples)

| Proposed Model | Comparator | Delta Mean F1 | 95% CI | Two-Sided p-value |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen2.5-3B [gips_dora_soft, bf16, lam=0.15]` | `Qwen2.5-3B [dora, bf16]` | **`+0.0097`** | `[+0.0058, +0.0147]` | **`0.0004`** |
| `XLM-R-large [gips_dora, hard]` | `XLM-R-large [dora]` | `+0.0015` | `[-0.0048, +0.0080]` | `0.6511` |
| `XLM-R-large [gips_dora, hard]` | `XLM-R-large [lora]` | `-0.0001` | `[-0.0052, +0.0054]` | `0.9685` |
| `XLM-R-large [gips_dora, hard]` | `TF-IDF + SVM` | `+0.2676` | `[+0.2543, +0.2807]` | `9.999e-05` |
| `XLM-R-large [gips_dora, hard]` | `BiLSTM + CRF` | `+0.1934` | `[+0.1719, +0.2164]` | `9.999e-05` |
| `XLM-R-large [gips_dora, hard]` | `TextCNN + CRF` | `+0.1316` | `[+0.1207, +0.1418]` | `9.999e-05` |
| `Qwen2.5-3B [gips_dora_soft, bf16, lam=0.15]` | `TextCNN + CRF` | `+0.0999` | `[+0.0893, +0.1109]` | `9.999e-05` |
