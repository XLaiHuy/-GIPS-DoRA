# Methodology and Core Novelty (`GIPS-DoRA`)

This document details the mathematical formulation, algorithmic novelties, and empirical positioning of **GIPS-DoRA** (*Generator-Invariant Provenance Subspace + Weight-Decomposed Low-Rank Adaptation*) for sentence-level Vietnamese AI-text provenance segmentation (`H / P / G`).

---

## 1. Problem Formulation

Given a Vietnamese academic document sequence divided into ordered sentences $S = (s_1, s_2, \dots, s_N)$, the task is to predict a sentence-level provenance tag sequence $y = (y_1, \dots, y_N) \in \{\texttt{H}, \texttt{P}, \texttt{G}\}^N$, where:
- **`H` (Human):** Unaltered human-authored academic sentences.
- **`P` (Paraphrased / Assisted):** Human sentences rewritten by an LLM at varying intervention strengths (`p_light`, `p_medium`, `p_heavy`).
- **`G` (Generated / Independent):** Sentences independently authored by an LLM from structured semantic claims (`g_independent`).

Beyond token/sentence accuracy, a practical academic-integrity detector must generalize **out-of-distribution (OOD)** to completely **unseen generator families**, localize **exact transition boundaries** in mixed-provenance hybrid documents, maintain **calibrated confidence probabilities**, and achieve high AI recall under strict **low Human False Positive Rate (1% / 5% FPR)** operating constraints.

---

## 2. Why Standard PEFT Drifts Out-of-Distribution

When fine-tuning LoRA or DoRA freely on a finite pool of seen generators (e.g., 5 training LLMs), the low-rank input projection $A \in \mathbb{R}^{r \times d}$ can exploit generator-specific lexical/stylistic quirks or domain correlations. Post-training subspace retention audits across `29` PEFT checkpoints confirm this failure mode ([`results/tables/POST_TRAINING_SUBSPACE_RETENTION.md`](../results/tables/POST_TRAINING_SUBSPACE_RETENTION.md)):
- Unconstrained **`XLM-R-large`** LoRA / DoRA retain only **`12.33%` / `12.02%`** of update energy inside the consensus provenance subspace $Q_{\text{GIPS}}$.
- Unconstrained **`Qwen2.5-3B`** LoRA / DoRA drift even further, retaining only **`7.05%` / `6.66%`** (`92.9%–93.3%` out-of-subspace drift).

---

## 3. Core Algorithmic Contributions (`src/models/gips.py`, `src/models/dora.py`)

### 3.1 Paired Counterfactual Difference & Topic Cancellation
For each training human passage $x_H$ and its matched counterfactual rewrite/generation $x_{\text{AI}}^{(g)}$ from generator $g \in \{1, \dots, 5\}$ sharing the same source document (`source_passage_id`), we attach temporary PyTorch **forward pre-hooks** to capture mean token representations $h^{(m)}(x) \in \mathbb{R}^d$ directly at the **exact input coordinate space** of each target linear module $m$:
$$\Delta h_i^{(g,m)} = h^{(m)}\!\big(x_{\text{AI}, i}^{(g)}\big) - h^{(m)}\!\big(x_{H, i}\big)$$
Subtracting representations of paired human/AI versions on identical underlying content cancels topic and discipline variance, isolating the pure transition shift from human prose to LLM prose. *(Each intervention tier `p_light`, `p_medium`, `p_heavy`, `g_independent` is kept as an individual row rather than averaged per passage so opposing directions do not cancel.)*

### 3.2 Tikhonov-Damped Spherical L2 Normalization
Heavily rewritten or independent texts (`G`) typically produce much larger $`\lVert \Delta h \rVert_2`$ norms than light paraphrases (`p_light`). To prevent large-norm examples from dominating singular vectors, `normalize_pair_diff_rows(..., directional=True)` ([`src/models/gips.py`](../src/models/gips.py)) applies zero-safe Tikhonov-damped spherical normalization:
$$\widetilde{\Delta h} = \frac{\Delta h}{\sqrt{\|\Delta h\|_2^2 + \tau^2}}, \qquad \tau = \max\!\big(0.1 \cdot \operatorname{median}(\|\Delta h\|_2),\, 10^{-6}\big)$$
Zero rows stay `0`, tiny noisy perturbations are damped smoothly by $\tau$, and `p_light` vs. `G` directional shifts contribute equitably.

### 3.3 Two-Stage Module-Input-Aligned Consensus SVD ([Figure A2](../figures/architecture/arch_02_gips_2stage_svd.png))
Concatenating raw rows across generators would let high-volume generators or strong single-generator quirks dominate. Instead, [`compute_consensus_subspace`](../src/models/gips.py) executes two SVD stages without materializing dense $d \times d$ projectors:
1. **Stage 1 (Per-Generator Equalization):** For each seen training generator $g \in \{1, \dots, 5\}$, compute its top-$r$ right singular basis $Q_g \in \mathbb{R}^{d \times r}$ (`r = 16`). Every generator contributes an unweighted orthonormal $r$-frame.
2. **Stage 2 (Consensus Voting):** Stack the equalized generator bases into
   $$C = \frac{1}{\sqrt{G}}\big[\, Q_1 \;\big|\; Q_2 \;\big|\; \dots \;\big|\; Q_G \,\big] \in \mathbb{R}^{d \times (G r)}$$
   and extract the top-$r$ **left singular vectors** of $C$ as **$Q_{\text{GIPS}}^{(m)} \in \mathbb{R}^{d \times r}$** (mathematically identical to the leading eigenvectors of the mean projector $\frac{1}{G}\sum_{g=1}^G Q_g Q_g^T$). Directions shared across all 5 generators reinforce to high singular values; single-generator quirks are attenuated and discarded.

### 3.4 GIPS-DoRA Injection: Hard vs. Soft-Anchor Regimes ([Figure A3](../figures/architecture/arch_03_dora_anchoring_and_head.png))
Starting from DoRA weight decomposition along output rows ([`src/models/dora.py`](../src/models/dora.py)):
$$W' = m \odot \frac{W_0 + \alpha\, B A}{\|W_0 + \alpha\, B A\|_2}$$
where pretrained $W_0$ is frozen (`W_0 = I` at the detector head projection `dora_proj` to preserve backbone geometry at initialization), `GIPS-DoRA` parameterizes two regimes:
1. **Hard GIPS-DoRA (`gips_dora`):** Sets $A = \big(Q_{\text{GIPS}}^{(m)}\big)^T$ as a **frozen buffer** and updates only $B \in \mathbb{R}^{d_{\text{out}} \times r}$ and magnitude $m \in \mathbb{R}^{d_{\text{out}}}$. This enforces **100.00% subspace retention** ($\mathcal{R}_{\text{GIPS}} = 100\%$) and cuts trainable low-rank factor parameters by **50%**.
2. **Soft-Anchor GIPS-DoRA (`gips_dora_soft`):** Initializes $A^{(0)} = \big(Q_{\text{GIPS}}^{(m)}\big)^T$, leaves $A$ trainable, and adds an orthogonal drift penalty across all anchored modules ([`subspace_anchor_loss`](../src/models/dora.py)):
   $$\mathcal{L}_{\text{GIPS}}(t) = \lambda(t) \cdot \frac{1}{|M|} \sum_{m \in M} \frac{1}{r}\left\| A^{(m)}\!\left(I - Q_{\text{GIPS}}^{(m)} \big(Q_{\text{GIPS}}^{(m)}\big)^T\right) \right\|_F^2$$
   supporting either a **constant** schedule ($\lambda(t) = \lambda_0$) or a **cosine** schedule (holding $\lambda_0$ for the first `20%` of optimizer updates to steer early feature formation, then decaying smoothly to `0.1 * lambda_0` for fine-grained boundary tuning). Crucially, $\mathcal{L}_{\text{GIPS}}(t)$ acts purely during training and introduces **zero inference overhead**.

---

## 4. Empirical Positioning: Encoder vs. Causal Decoder

A central finding of the unified `38`-run benchmark is the **complementary role** of GIPS anchoring across Transformer families:
- **On Bidirectional Encoders (`FacebookAI/xlm-roberta-large`):** Bidirectional self-attention already captures left-right context natively and exhibits moderate unconstrained drift (`12.33% / 12.02%` 3-seed mean retention). Under the canonical benchmark protocol, **Hard GIPS-DoRA** leads Unseen OOD F1 at **`0.7845`** (with `gips_soft [dir+const]` at `0.7820` vs. `0.7718` LoRA / `0.7654` DoRA) and leads `TPR@5% FPR` (`0.7963`). Across 3-seed stability (`{42, 43, 44}`), Hard GIPS-DoRA preserves full OOD Macro-F1 parity (`0.7699` vs. `0.7700 / 0.7684`, bootstrap `p > 0.65`) while cutting low-rank parameters by **50%** and achieving the **lowest 3-class calibration error in the entire study (`ECE = 0.1014`, Binary AI `ECE = 0.0554`)**. Meanwhile, the random-basis control `random_fixed_dora` drops Overall F1 from `0.7494` to `0.7213` and Exact Boundary F1 from `0.7403` to `0.7068`, proving that gains stem specifically from $Q_{\text{GIPS}}$.
- **On Causal Decoders (`Qwen/Qwen2.5-3B`):** Causal masking prevents lookahead in the backbone and drives severe OOD drift (`93.3%` drift in standard DoRA). Under the canonical protocol, **Hard GIPS-DoRA (`BF16`)** and **Soft GIPS-DoRA (`BF16` / `NF4`)** reach **`0.7536`** and **`0.7488` / `0.7518`** Unseen Macro-F1 (vs. `0.7345` LoRA / `0.7331` DoRA), with Soft GIPS-DoRA (`BF16`) achieving the highest `Qwen2.5-3B` Overall F1 (`0.7211`), lowest `ECE` (`0.1486`), and highest `TPR@5% FPR` (`0.7172`). Across 3-seed stability (`{42, 43, 44}`), Soft GIPS-DoRA (`BF16`) outperforms standard DoRA across all 9 unseen LLMs (`0.7381` vs. `0.7285`, paired cluster bootstrap **$\Delta = +0.0097$, $p = 0.0004$**), while improving `ECE` (`0.1785 -> 0.1573`) and `TPR@5% FPR` (`0.6769 -> 0.7113`).

---

## 5. Subspace Retention Audit Metric ($\mathcal{R}_{\text{GIPS}}$)

For every trained PEFT checkpoint (`29` runs analyzed in [`scripts/analyze_post_training_subspace_and_plots.py`](../scripts/analyze_post_training_subspace_and_plots.py)), we measure how much of each module's low-rank update $\Delta W = B A$ remains aligned with its module-aligned $Q_{\text{GIPS}}$ basis:
$$\mathcal{R}_{\text{lowrank}}(\Delta W, Q_{\text{GIPS}}) = \frac{\|\Delta W\, Q_{\text{GIPS}}\|_F^2}{\|\Delta W\|_F^2} \times 100\%, \qquad \mathcal{R}_A(A, Q_{\text{GIPS}}) = \frac{\|A\, Q_{\text{GIPS}}\|_F^2}{\|A\|_F^2} \times 100\%$$
This audit bridges geometric subspace analysis (offline `27.7×–119.3×` energy gain over random bases on unseen LLMs) directly to post-training optimization behavior.
