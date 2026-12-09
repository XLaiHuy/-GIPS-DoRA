# GIPS-DoRA

> **Generator-Invariant Provenance Subspace Guided Weight-Decomposed Low-Rank Adaptation for Sentence-Level Vietnamese AI-Text Detection & Hybrid Segmentation**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data%20License-CC%20BY--NC--SA%204.0-orange.svg)](docs/DATASETS.md)
[![Benchmark](https://img.shields.io/badge/Benchmark-372%2C545%20Sentences%20%7C%2014%20LLMs-2E8B57.svg)](docs/DATASETS.md)
[![Verified Study](https://img.shields.io/badge/Study-38%20Runs%20%7C%2010k%20Bootstrap-6A4C93.svg)](docs/RESULTS_AND_ABLATIONS.md)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset%20(10%2F10)-20BEFF.svg)](https://www.kaggle.com/datasets/huyzzz2109/gips-dora-vietnamese-hpg-benchmark)
[![Kaggle Checkpoints](https://img.shields.io/badge/Kaggle-35%20Checkpoints-20BEFF.svg)](https://www.kaggle.com/datasets/huyzzz2109/gips-dora-vietnamese-checkpoints)

This repository contains the official clean release of **GIPS-DoRA**: core implementation, automated test/audit suites, 3D CVPR-grade vector architecture figures (rendered with native `pdflatex` math), all **38-run** empirical tables (`10,000`-resample document-cluster bootstrap), SHA-256 checkpoint manifests, and Kaggle Dataset (`Usability 10/10`) packaging scripts. Large datasets and `.pt` checkpoints are hosted externally on Kaggle / GitHub Releases so Git clones stay lightweight (`< 15 MB`).

> **Vietnamese Defense & Executive Summary:** [`docs/TOM_TAT_NGHIEN_CUU_VI.md`](docs/TOM_TAT_NGHIEN_CUU_VI.md)

---

## Table of Contents

- [Overview](#overview)
- [Visual Architecture & Data Pipeline Gallery](#visual-architecture--data-pipeline-gallery)
- [Core Method & Novelty](#core-method--novelty)
- [Dataset Overview, Ethics & Kaggle Quickstart](#dataset-overview-ethics--kaggle-quickstart)
- [Headline Results (38 Runs & 29-Checkpoint Audit)](#headline-results-38-runs--29-checkpoint-audit)
- [Repository Structure](#repository-structure)
- [Installation & Evaluation](#installation--evaluation)
- [Documentation Index](#documentation-index)
- [Licensing & Citation](#licensing--citation)

---

## Overview

Real-world academic writing frequently mixes unaltered human sentences (`H`), AI-paraphrased passages (`P`: `p_light`, `p_medium`, `p_heavy`), and independently AI-generated text (`G`) inside the same document. Standard PEFT adapters (`LoRA`, `DoRA`) fine-tuned on seen training LLMs drift out of the shared provenance subspace (**`12.0%–12.3%`** subspace retention on `XLM-R-large`; **`6.7%–7.1%`** on `Qwen2.5-3B`), degrading out-of-distribution (OOD) generalization across unseen generator families and inflating calibration error.

**GIPS-DoRA** extracts an offline **2-stage Consensus Subspace** ($Q_{\text{GIPS}} \in \mathbb{R}^{d \times 16}$) directly at every adapted linear layer's input coordinate space via forward pre-hooks, and anchors DoRA weight-decomposed updates in either a **Hard** (frozen $A = Q_{\text{GIPS}}^\top$, 50% fewer low-rank parameters, lowest `ECE`) or **Soft-Anchor** (learnable $A$ with training-only orthogonal drift penalty) regime, paired with a bidirectional sentence-level `BiSentenceTransformer + LinearChainCRF` segmentation head.

<p align="center">
  <img src="figures/architecture/arch_01_overall_gips_dora.png" width="96%" alt="Figure A1: GIPS-DoRA Overall Hierarchical Provenance and Boundary Segmentation Architecture"/>
</p>

---

## Visual Architecture & Data Pipeline Gallery

| Component | Architecture / Pipeline Figure (Click to View Full Resolution) | Key Scope |
| :--- | :---: | :--- |
| **Offline 2-Stage Consensus SVD** | [<img src="figures/architecture/arch_02_gips_2stage_svd.png" width="380" alt="Figure A2: Offline Two-Stage Consensus SVD"/>](figures/architecture/arch_02_gips_2stage_svd.png) | Topic cancellation ($\Delta h$), Tikhonov-damped spherical $\ell_2$, equal-vote 5-LLM SVD $\to Q_{\text{GIPS}}$, and `27.7×–119.3×` unseen 9-LLM signal gain. |
| **GIPS-DoRA & Retention Audit** | [<img src="figures/architecture/arch_03_dora_anchoring_and_head.png" width="380" alt="Figure A3: GIPS-DoRA Weight Decomposition and Anchoring"/>](figures/architecture/arch_03_dora_anchoring_and_head.png) | DoRA magnitude/direction update, head `dora_proj` ($W_0=I$), Hard vs. Soft anchoring, and 29-checkpoint retention (`100%` vs. `6.7%–12.3%`). |
| **Corpus & Hybrid Benchmark** | [<img src="figures/architecture/arch_04_data_and_hybrid_pipeline.png" width="380" alt="Figure A4: Pre-ChatGPT Corpus and 7-Pattern Hybrid Pipeline"/>](figures/architecture/arch_04_data_and_hybrid_pipeline.png) | `507` pre-ChatGPT theses $\to$ `370 CS + 9 OOD` docs, SHA-256 doc-disjoint splits, `5` Seen vs. `9` Unseen LLMs, `53,976` 7-pattern hybrids (`372,545` sentences). |

Vector PDFs (`178 mm` double-column) and editable SVGs live in [`figures/architecture/`](figures/architecture/) alongside copy-ready LaTeX captions in [`figures/captions.md`](figures/captions.md).

---

## Core Method & Novelty

1. **Module-Input-Aligned Counterfactual Differences ([`src/training/gips_pipeline.py`](src/training/gips_pipeline.py)):** Forward pre-hooks record mean token states $h^{(m)}(x)$ at each target attention projection (`12` modules across layers `20–23` in `XLM-R-large`; `16` modules across layers `32–35` in `Qwen2.5-3B`, plus head `dora_proj` with $W_0 = I$) for paired human/counterfactual passages on identical source documents ($\Delta h = h_{\text{AI}} - h_H$), canceling topic variance.
2. **Tikhonov-Damped Spherical $\ell_2$ & 2-Stage Consensus SVD ([`src/models/gips.py`](src/models/gips.py)):** Equalizes `p_light` vs. `g_independent` magnitudes ($`\widetilde{\Delta h} = \Delta h / \sqrt{\lVert \Delta h \rVert_2^2 + \tau^2}`$), extracts equal-vote rank-`16` bases $`Q_1, \dots, Q_5`$ across 5 seen LLMs, and computes consensus SVD over $`C = \frac{1}{\sqrt{5}}[Q_1 \mid \dots \mid Q_5]`$. Across **9 unseen test LLMs**, $`Q_{\text{GIPS}}`$ captures **`27.67×`** (`XLM-R-large`) and **`68.52×`** (`Qwen2.5-3B`, up to **`119.26×`** at $r=8$) more variance than random orthonormal bases.
3. **Hard vs. Soft-Anchor GIPS-DoRA ([`src/models/dora.py`](src/models/dora.py)):**
   - **Hard GIPS-DoRA:** Freezes $A = Q_{\text{GIPS}}^\top$ (`100.00%` subspace retention, `50%` fewer low-rank parameters), reaching top Unseen OOD F1 on both backbones under the canonical protocol (**`0.7845`** on `XLM-R-large` vs. `0.7718` LoRA / `0.7654` DoRA; **`0.7536`** on `Qwen2.5-3B` vs. `0.7345` LoRA / `0.7331` DoRA) and achieving the lowest 3-seed (`{42, 43, 44}`) calibration error in the study (**3-class `ECE = 0.1014`**, Binary AI `ECE = 0.0554`).
   - **Soft-Anchor GIPS-DoRA:** Regularizes orthogonal drift $`\lambda(t)\,\lVert A(I - Q_{\text{GIPS}}Q_{\text{GIPS}}^\top) \rVert_F^2 / r`$ during training only (`0` inference overhead), yielding balanced OOD/segmentation performance (**`0.7820`** Unseen F1 on `XLM-R-large`; **`0.7488`** Unseen F1, highest **`0.7211`** Overall F1, **`0.1486`** ECE, and **`0.7172`** `TPR@5% FPR` on `Qwen2.5-3B`). Across 3-seed stability (`{42, 43, 44}`), `Qwen2.5-3B` Soft-Anchor significantly outperforms `DoRA` (**`0.7381` vs. `0.7285`**, paired cluster bootstrap **`p = 0.0004`** across 37 test documents).
4. **Hierarchical Context & CRF Head ([`src/models/detector.py`](src/models/detector.py), [`src/models/heads.py`](src/models/heads.py)):** `dora_proj` ($W_0=I$) $\to$ `SentenceAttentionPooling` $\to$ 2-layer `BiSentenceTransformer` (supplying crucial bidirectional lookahead for causal LLMs) $\to$ `Emission Linear` $\to$ `LinearChainCRF` with Viterbi decoding and exact forward-backward marginals.

Deep-dive derivations: [`docs/METHOD_AND_NOVELTY.md`](docs/METHOD_AND_NOVELTY.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Dataset Overview, Ethics & Kaggle Quickstart

| Split | Docs | Human Passages | Counterfactuals (`P+G`) | Hybrid Seqs | Total Sentences | `H` | `P` | `G` | Generator Pool |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 294 | 11,402 | 7,716 | 17,694 | **146,444** | 81,235 | 29,483 | 35,726 | **5 Seen LLMs** (`GPT-6-luna`, `Llama-3.3-70B`, `DeepSeek-V4.1-Flash`, `GLM-4-9B`, `Phi-4`) |
| **Dev** | 39 | 1,729 | 3,852 | 8,854 | **59,462** | 26,436 | 14,240 | 18,786 | **5 Seen LLMs** (model selection & early stopping) |
| **Test (OOD)** | 37 | 1,668 | 11,801 | 27,428 | **166,639** | 68,477 | 43,087 | 55,075 | **9 Unseen LLMs** (`Gemma-4`, `Qwen3.8`, `Claude-Haiku-5.5`, `Gemini-3.5-FL`, `Mistral`, `MiniMax-M3`, `Laguna-2.1`, `Kimi-K2.6`, `Nemotron-3`) |
| **Total** | **370** | **14,799** | **23,369** | **53,976** | **372,545** | **176,148** | **86,810** | **109,587** | **14 LLMs** *(+ `9` non-CS OOD docs / `624` chunks)* |

- **Data Statement & Zero-PII Governance ([`docs/DATASETS.md`](docs/DATASETS.md)):** Curated from `507` pre-ChatGPT (`2007–2022`) Vietnamese CS theses from public university repositories; covers, authors, advisors, references, and filenames are stripped completely, documents are keyed by irreversible **SHA-256 `document_id`s** and split *prior to LLM generation* (`5-gram Jaccard >= 0.80` near-duplicates isolated; length-only shortcut baseline achieves only `0.2908` F1). Distributed strictly for **non-commercial academic research** (`CC-BY-NC-SA-4.0`) with MLCommons Croissant (`croissant.jsonld`) and Gebru *Datasheet* (`DATASHEET.md`).

### Download Data & Checkpoints from Kaggle

```bash
# 1. Benchmark Dataset (pre-split train/dev/test H/P/G + Hybrids + CSV summaries + Croissant, ~180–290 MB)
kaggle datasets download -d huyzzz2109/gips-dora-vietnamese-hpg-benchmark -p data/kaggle_hpg --unzip

# 2. All 35 Trained Checkpoints Archive (~5.19 GiB)
kaggle datasets download -d huyzzz2109/gips-dora-vietnamese-checkpoints -p checkpoints/kaggle_all --unzip
```

---

## Headline Results (38 Runs & 29-Checkpoint Audit)

Main benchmark results reported under the **uniform canonical protocol** (`166,639` Test sentences across all **`9` held-out unseen LLMs**):

| Tier & Backbone | Regime | Unseen Mean F1 $\uparrow$ | Overall F1 $\uparrow$ | Exact Bnd F1 $\uparrow$ | 3-Cls ECE $\downarrow$ | TPR@5% FPR $\uparrow$ | $\mathcal{R}_{\text{GIPS}}$ Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1: `TF-IDF + SVM` | `supervised` | 0.5023 | 0.4796 | 0.5242 | 0.2205 | 0.4089 | — |
| Tier 2: `BiLSTM + CRF` | `supervised` | 0.5838 | 0.5246 | 0.3909 | 0.3280 | 0.3972 | — |
| Tier 2: `TextCNN + CRF` | `supervised` | 0.6313 | 0.5633 | 0.4723 | 0.1950 | 0.5088 | — |
| Tier 3: `XLM-R-large` | `lora` | 0.7718 | 0.7606 | 0.7604 | **0.1027** | 0.7899 | 12.79% |
| Tier 3: `XLM-R-large` | `dora` | 0.7654 | **0.7706** | **0.7656** | 0.1149 | 0.7951 | 12.81% |
| Tier 3: `XLM-R-large` | **`gips_dora` (hard)** | **0.7845** | 0.7494 | 0.7403 | 0.1516 | **0.7963** | **100.00%** |
| Tier 3: `XLM-R-large` | `gips_soft` (`dir+const`, $\lambda=0.15$) | 0.7820 | 0.7596 | 0.7596 | 0.1135 | 0.7851 | 44.80% |
| Tier 3: `Qwen2.5-3B` | `lora` (`bf16`) | 0.7345 | 0.7134 | 0.6995 | 0.1529 | 0.6962 | 7.05% |
| Tier 3: `Qwen2.5-3B` | `dora` (`bf16`) | 0.7331 | 0.7175 | **0.7109** | 0.1493 | 0.6947 | 6.75% |
| Tier 3: `Qwen2.5-3B` | **`gips_dora` (hard, `bf16`)** | **0.7536** | 0.6966 | 0.6651 | 0.1619 | 0.7159 | **100.00%** |
| Tier 3: `Qwen2.5-3B` | `gips_soft` (`dir+cos`, $\lambda=0.15$, `bf16`) | 0.7488 | **0.7211** | 0.7001 | **0.1486** | **0.7172** | 48.09% |

> *Secondary hyperparameter/quantization/random-basis ablations (`λ` sweeps, raw vs. directional, `NF4`, `random_fixed_dora`) and multi-seed stability (`{42, 43, 44}`, `mean ± std`, `10,000`-resample document-cluster bootstrap `p = 0.0004`) are detailed in [`docs/RESULTS_AND_ABLATIONS.md`](docs/RESULTS_AND_ABLATIONS.md).*

<details>
<summary><b>Empirical Result Plots (Figures 1–4: OOD Generalization, Subspace Retention, Calibration ROC, Selective Abstention)</b></summary>
<br/>
<p align="center">
  <img src="figures/results/fig1_tier_progression_and_ood.png" width="48%" alt="Figure 1: Tier Progression and 9-LLM OOD"/>
  <img src="figures/results/fig2_causal_ablation_and_subspace_retention.png" width="48%" alt="Figure 2: Causal Ablation and Subspace Retention"/>
</p>
<p align="center">
  <img src="figures/results/fig3_calibration_and_low_fpr_roc.png" width="48%" alt="Figure 3: Calibration and Low-FPR Operating Points"/>
  <img src="figures/results/fig4_selective_abstention_curve.png" width="48%" alt="Figure 4: Selective Abstention Risk-Coverage"/>
</p>
</details>

Complete per-generator breakdowns (`9` unseen LLMs), matched-support/non-Qwen controls, boundary metrics, and bootstrap tests: [`docs/RESULTS_AND_ABLATIONS.md`](docs/RESULTS_AND_ABLATIONS.md) & [`results/tables/`](results/tables/).

---

## Repository Structure

```text
GIPS-DoRA/
├── README.md                          # Project overview, visual gallery & quickstart
├── LICENSE                            # MIT License (code & figures)
├── LICENSE-DATA.md                    # CC-BY-NC-SA-4.0 notice (Kaggle data & checkpoints)
├── CITATION.cff                       # GitHub/Zotero academic citation metadata (v1.2.0)
├── requirements.txt                   # Locked core dependencies
├── pytest.ini                         # Pytest configuration
├── .github/workflows/ci.yml           # Automated CPU verification CI (diagrams + pytest)
├── configs/                           # Generation & 5-seen / 9-unseen experiment plans
├── src/                               # Core implementation (GIPS, DoRA, Detector, CRF, Baselines)
│   ├── models/                        # gips.py, dora.py, detector.py, heads.py, baselines.py
│   ├── training/                      # gips_pipeline.py (directory-aware loader, trainer), prefix_cache.py
│   ├── evaluation/                    # Metrics, boundary scoring, evaluation protocols
│   └── counterfactual/ & alignment/   # Fact-tuple skeleton extraction, quality & zero-leakage gates
├── scripts/                           # Training/eval CLIs, Kaggle & LaTeX/3D diagram builders
├── tests/                             # Unit & release integrity tests (pytest)
├── docs/                              # Paper-ready documentation suite (6 EN docs + 1 VI summary)
├── figures/
│   ├── architecture/                  # 4 CVPR 3D vector SVG + PDF + 300-DPI PNG diagrams
│   └── results/                       # 4 verified empirical result figures (PDF + PNG)
├── results/
│   ├── tables/                        # LaTeX & Markdown paper tables
│   ├── geometry/                      # Symmetric r=(8,16,32) geometry proofs
│   ├── manifests/                     # Bootstrap stats JSON, parity & SHA-256 manifests
│   └── eval_summaries/                # Compact summaries for all 38 runs
└── checkpoints/                       # Curated flagship registry + 35-checkpoint SHA-256 manifest
```

---

## Installation & Evaluation

```bash
git clone https://github.com/XLaiHuy/GIPS-DoRA.git
cd GIPS-DoRA
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run release & unit verification tests:
```bash
pytest tests/test_phase2b_closure.py tests/test_full_study_prep.py tests/test_stage3_to_5_pipeline.py tests/test_paper_release_packaging.py -v
```

Evaluate a flagship checkpoint directly on Kaggle pre-split directories (`human/`, `counterfactual/`, `hybrid/`):
```bash
python scripts/evaluate_detector.py \
  --checkpoint checkpoints/kaggle_all/xlmr-large_gips_dora_L4_s42.pt \
  --human-splits-dir data/kaggle_hpg/human \
  --counterfactual-files data/kaggle_hpg/counterfactual \
  --hybrid-files data/kaggle_hpg/hybrid \
  --split test --batch-size 64 --device auto --amp auto \
  --output-dir outputs/eval_xlmr_gips_s42
```

For full multi-seed reproduction, table aggregation, $\mathcal{R}_{\text{GIPS}}$ audits, and `pdflatex` 3D diagram regeneration, see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) and [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md).

---

## Documentation Index

| Document | Contents |
| :--- | :--- |
| [`docs/METHOD_AND_NOVELTY.md`](docs/METHOD_AND_NOVELTY.md) | Mathematical formulation, 2-stage Consensus SVD, Hard vs. Soft DoRA, Encoder/Decoder analysis |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer-by-layer `GIPSDoRADetector` spec, module counts (`12` vs. `16`), tensor shapes |
| [`docs/DATASETS.md`](docs/DATASETS.md) | Anonymized Data Statement, curation/dedup funnel, `5` Seen / `9` Unseen split stats |
| [`docs/RESULTS_AND_ABLATIONS.md`](docs/RESULTS_AND_ABLATIONS.md) | Full 38-run tables, 9-LLM OOD generalization, calibration, safety & `10k` bootstrap tests |
| [`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md) | Flagship (`6`) & full `35`-checkpoint SHA-256 registry |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | End-to-end training, evaluation, aggregation & diagram verification commands |
| [`docs/TOM_TAT_NGHIEN_CUU_VI.md`](docs/TOM_TAT_NGHIEN_CUU_VI.md) | Vietnamese executive summary & defense Q&A |

---

## Licensing & Citation

- **Source Code & Paper Figures:** Released under the [MIT License](LICENSE).
- **Benchmark Dataset & Trained Checkpoints (Kaggle):** Released strictly for **non-commercial academic research** under [`CC-BY-NC-SA-4.0`](LICENSE-DATA.md) (see [`docs/DATASETS.md`](docs/DATASETS.md)). All pre-ChatGPT thesis excerpts (`2007–2022`) are anonymized via irreversible `SHA-256` `document_id`s with zero personal metadata or raw PDFs redistributed.

Use GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)) or cite via BibTeX:

```bibtex
@software{xlaihuy_gips_dora_2026,
  author  = {XLaiHuy},
  title   = {GIPS-DoRA: Generator-Invariant Provenance Subspace Guided Weight-Decomposed Low-Rank Adaptation for Sentence-Level Vietnamese AI-Text Detection and Hybrid Segmentation},
  year    = {2026},
  url     = {https://github.com/XLaiHuy/GIPS-DoRA},
  version = {1.0.0},
  note    = {38-run benchmark over 372,545 sentences and 14 LLMs}
}
```
