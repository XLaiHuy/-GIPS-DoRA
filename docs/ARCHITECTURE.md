# Architecture Specification (`GIPSDoRADetector`)

This document provides the layer-by-layer specification of [`GIPSDoRADetector`](../src/models/detector.py), [`heads.py`](../src/models/heads.py), and PEFT injection logic in [`dora.py`](../src/models/dora.py), illustrated in [`figures/architecture/arch_01_overall_gips_dora.png`](../figures/architecture/arch_01_overall_gips_dora.png).

---

## 1. End-to-End Forward Pass (`Tier 3`)

All Tier 3 models (`XLM-R-large` and `Qwen2.5-3B` across `lora`, `dora`, `gips_dora`, `gips_dora_soft`, and `random_fixed_dora`) share the identical hierarchical pipeline:

```text
Input Tokens [B, T]
  │
  ▼
1. Pretrained Backbone (frozen layers 0..L-5; PEFT-adapted last 4 layers L-4..L-1)
  │   └─► Hidden token states [B, T, d]   (d = 1024 for XLM-R-large, d = 2048 for Qwen2.5-3B)
  ▼
2. Head Token Adapter (dora_proj: d -> d, base W_0 = Identity I)
  │   └─► Subspace-filtered token states [B, T, d]
  ▼
3. SentenceAttentionPooling (learned attention over token spans per sentence)
  │   └─► Sentence embeddings [B, N_sent, d]
  ▼
4. BiSentenceTransformer (2 TransformerEncoder layers + sinusoidal positional encoding)
  │   └─► Bidirectional cross-sentence features [B, N_sent, d]
  ▼
5. Emission Linear Head (d -> 3)
  │   └─► Tag emission logits [B, N_sent, 3] for {H=0, P=1, G=2}
  ▼
6. LinearChainCRF (learned 3x3 transition matrix T + start/end transitions)
      └─► Viterbi tag sequence [B, N_sent]  +  Exact CRF forward-backward marginals P(y_i | S)
```

---

## 2. Exact Backbone Injection Scope (`locate_target_linear_modules`)

In [`src/models/dora.py`](../src/models/dora.py#L475-L505), `adapt_backbone_layers = 4` keeps all lower layers completely frozen and wraps square self-attention projections in the **last 4 Transformer blocks**:

| Backbone | Total Layers | Hidden Dim `d` | Adapted Layers | Target Leaf Names Matched | Adapted Backbone Modules | + Head `dora_proj` | Total Anchored Modules |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `FacebookAI/xlm-roberta-large` | 24 (`0..23`) | `1024` | `20, 21, 22, 23` | `query`, `key`, `value` | `4 × 3 = 12` | `+ 1` | **`13`** |
| `Qwen/Qwen2.5-3B` | 36 (`0..35`) | `2048` | `32, 33, 34, 35` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `4 × 4 = 16` | `+ 1` | **`17`** |

> [!NOTE]
> Why `12` vs. `16` modules? In HuggingFace's RoBERTa architecture, the attention output projection is named `dense`, matching intermediate/output FFN `dense` layers, so `locate_target_linear_modules` targets explicit attention names (`query`, `key`, `value`, `q_proj`, `k_proj`, `v_proj`, `o_proj`). All PEFT comparators (`lora`, `dora`, `gips_dora`, `gips_dora_soft`, `random_fixed_dora`) adapt the exact same `12` or `16` backbone modules per backbone for strict apples-to-apples comparison.

---

## 3. Detector Head Components (`src/models/detector.py`, `src/models/heads.py`)

1. **`dora_proj` (`W_0 = I`, `d -> d`):**
   - Uses a frozen `nn.Linear(d, d)` initialized with `W_0 = I` and zero bias so that at initialization ($B = 0, m = \mathbf{1}$), pretrained representations pass through unmodified.
   - Wrapped with the configured adapter (`gips_dora`, `gips_dora_soft`, `dora`, `lora`, or `random_fixed_dora`) using the head-layer basis `Q_GIPS`. Also enables fast frozen-backbone sweeps (`adapt_backbone_layers = 0`).
2. **`SentenceAttentionPooling` (`d -> d/2 -> 1`):**
   - Computes scalar attention weights across tokens inside each sentence's character/token span (`starts`, `ends`), safely masking padding and outputting `[B, N_sent, d]`.
3. **`BiSentenceTransformer` (2 layers, `dim_feedforward = 2d`, `norm_first = True`):**
   - Adds sinusoidal sentence-position encodings and runs **bidirectional** Transformer self-attention across all sentences in the passage/document.
   - Essential for **boundary localization** (comparing sentence $i$ against both $i-1$ and $i+1$) and **vital for causal decoder backbones** like `Qwen2.5-3B`, whose backbone attention is strictly left-to-right.
4. **`emission_head` & `LinearChainCRF`:**
   - Projects each contextualized sentence vector to `3` logits (`H`, `P`, `G`) and models tag transitions (e.g., penalizing noisy single-sentence label oscillation inside multi-sentence segments).
   - During evaluation, probabilities are extracted as **exact CRF posterior marginals** (`probability_mode = "crf_marginals"` in [`scripts/evaluate_detector.py`](../scripts/evaluate_detector.py)) rather than raw softmax emissions, enabling well-calibrated ECE and selective abstention.

---

## 4. Parameter Budgets & Precision Configurations

| Configuration | Quantization | Rank `r` | Trainable Encoder Factors | Inference Adapter Overhead |
| :--- | :---: | :---: | :--- | :--- |
| `xlmr-large` (`lora` / `dora` / `gips_dora_soft`) | `none` (FP32) | `16` | `A` (`r×d`), `B` (`d×r`), (`m` for DoRA) across 12 modules | Foldable or cached at eval (`_EvalWeightCacheMixin`) |
| `xlmr-large` (`gips_dora` hard) | `none` (FP32) | `16` | **Only `B` (`d×r`) + `m`** (`A = Q_GIPS^T` frozen, **50% fewer low-rank params**) | Same + zero drift loss |
| `Qwen2.5-3B` (BF16) | `bf16` | `16` | Adapter weights kept in FP32 for AMP stability; base backbone in BF16 | Cached effective weights in no-grad eval |
| `Qwen2.5-3B` (NF4) | `nf4` | `16` | 4-bit NormalFloat frozen base dequantized cleanly via `bitsandbytes` | Minimal VRAM footprint (~5.45 MB adapter tensors) |
