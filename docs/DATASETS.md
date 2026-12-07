# Dataset Specification & Anonymized Data Statement (`GIPS-DoRA`)

This document provides the complete *Data Statement* (following Bender & Friedman, TACL 2018), construction pipeline, anti-leakage audits, statistical tables, and Kaggle packaging schema for the **Vietnamese Academic AI-Text Provenance & Hybrid Segmentation Benchmark**, illustrated in [`figures/architecture/arch_04_data_and_hybrid_pipeline.png`](../figures/architecture/arch_04_data_and_hybrid_pipeline.png).

---

## 1. Data Statement & Ethical Provenance

- **Curation Rationale:** Existing AI-text detectors predominantly focus on English document-level binary classification. Academic integrity auditing in Vietnamese requires detecting both **varying AI assistance tiers** (`H` vs. `P` vs. `G`), **sentence-level mixed boundaries**, and **generalization to unseen generator families**.
- **Source & Temporal Provenance:** Human-authored academic passages (`H`) originate from **507 Vietnamese Computer Science / IT theses and capstone reports** (`2007–2022`) obtained from publicly accessible university digital repositories. Because collection spans strictly the **pre-ChatGPT era**, human provenance holds strong temporal ground-truth assurance.
- **Anonymization & Privacy Safeguards:** During Stage-1/Stage-2 curation, cover pages, institutional templates, author/advisor names, acknowledgements, tables of contents, reference lists, figures, tables, and code blocks were stripped. Document identifiers are irreversible **SHA-256 hashes (`document_id`)**; raw source PDFs and personal identifiers are **never** distributed.
- **Copyright & Non-Commercial Scope:** Distributed strictly for **non-commercial academic research** (`CC-BY-NC-SA-4.0`) via private/gated research hosting (Kaggle Dataset bundle), containing chunked analytical excerpts rather than reconstructible full theses.

---

## 2. Construction, Filtering & Anti-Leakage Pipeline

1. **Extraction & Layout Audit (`507 → 427` PDFs):**
   - Reading-order block extraction via PyMuPDF (`per_pdf_audit.json`: `427` PDFs opened cleanly, `0` scanned/low-text PDFs, `97.9%` chunk replay pass rate).
2. **Stage-2 Quality Gate & Near-Duplicate Isolation (`data/splits_stage2_ready/stats.json`):**
   - Input `26,474` raw candidate chunks (`20,704` train / `2,880` dev / `2,890` test) across `379` kept documents (`370` CS + `9` non-CS OOD).
   - Filtered `11,051` noisy chunks (`sentence_count < 2`: `7,069`; `approx_tokens < 48`: `5,298`; `starts_lower`: `2,524`; `glued_vietnamese_syllables`: `1,130`; `trailing_ellipsis`: `699`; `broken_hyphen_space`: `151`; `weird_glyphs_or_dividers`: `54`; `acknowledgement_or_dangling_figure`: `3`).
   - Isolated 5-word shingle (`Jaccard >= 0.80`) near-duplicates across splits.
3. **Document-Disjoint Splitting Prior to Generation:**
   - Every passage (`14,799` CS chunks + `624` held-out non-CS OOD chunks) was assigned by `document_id` into **Train (`294` docs / `11,402` passages)**, **Dev (`39` docs / `1,729` passages)**, and **Test (`37` docs / `1,668` passages)** **before** any LLM generation — guaranteeing zero cross-split document leakage.
4. **Fact-Tuple Grounded Counterfactual Generation (`23,369` records):**
   - Each counterfactual passage pairs with an exact `source_passage_id` from the matching split and covers 4 provenance tiers: `p_light`, `p_medium`, `p_heavy` (mapped to `P`) and `g_independent` (mapped to `G`, grounded via structured claim-tuple extraction to avoid hallucinated topic shifts), protected by zero-surface-leakage gates.
   - **Strict Generator Split:** `5` **Seen** LLMs appear exclusively in Train/Dev (`11,568` CFs), while `9` completely **Unseen OOD** LLMs appear exclusively in Test (`11,801` CFs).
5. **Symmetric 7-Pattern Hybrid Assembly (`53,976` sequences):**
   - Combines segments from the same document into 7 primary boundary patterns (`H-P`, `P-H`, `H-G`, `G-H`, `H-P-H`, `H-G-H`, `H-P-G-H`), enforcing balanced left/right directional symmetry (with `<0.2%` trimmed `H-P-G`/`P-G` edge sequences when source sentence budget required truncation).
6. **Negative Shortcut Control Audit:**
   - A LogisticRegression classifier trained exclusively on structural length features achieves only **`0.2908`** 3-class Macro-F1 on the `166,639`-sentence Test split (near 3-class random `0.33`), confirming that detectors cannot exploit length shortcuts.

---

## 3. Unified Benchmark Statistics

### 3.1 Split-Level Corpus & Sentence Totals (`372,545` Sentences)

| Split | Docs | Human Passages | Counterfactuals (`P+G`) | Hybrid Seqs | Total Sentences | `H` Sentences | `P` Sentences | `G` Sentences | Generator Pool |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | 294 | 11,402 | 7,716 | 17,694 | **146,444** | 81,235 | 29,483 | 35,726 | 5 Seen LLMs |
| **Dev** | 39 | 1,729 | 3,852 | 8,854 | **59,462** | 26,436 | 14,240 | 18,786 | 5 Seen LLMs |
| **Test (OOD)** | 37 | 1,668 | 11,801 | 27,428 | **166,639** | 68,477 | 43,087 | 55,075 | 9 Unseen LLMs |
| **Total** | **370** | **14,799** | **23,369** | **53,976** | **372,545** | **176,148** | **86,810** | **109,587** | **14 LLMs Total** |

*(Plus `ood_non_cs/`: `9` non-CS documents / `624` chunks held out cleanly.)*

### 3.2 Per-Generator Breakdown (`5` Seen Train/Dev + `9` Unseen Test)

| Role & Split | Generator Model (`model_name`) | Train CFs | Dev CFs | Test CFs |
| :--- | :--- | :---: | :---: | :---: |
| **Seen (Train/Dev)** | `gpt-6-luna` | 1,794 | 878 | — |
| **Seen (Train/Dev)** | `deepseek-ai/DeepSeek-V4.1-Flash` | 1,691 | 801 | — |
| **Seen (Train/Dev)** | `meta-llama/Llama-3.3-70B-Instruct` | 1,581 | 754 | — |
| **Seen (Train/Dev)** | `THUDM/glm-4-9b-chat` | 1,476 | 716 | — |
| **Seen (Train/Dev)** | `microsoft/phi-4` | 1,174 | 703 | — |
| **Unseen OOD (Test)** | `Qwen/Qwen3.8-27B` | — | — | 1,428 |
| **Unseen OOD (Test)** | `anthropic/claude-haiku-5.5` | — | — | 1,387 |
| **Unseen OOD (Test)** | `google/gemma-4-31B-it` | — | — | 1,379 |
| **Unseen OOD (Test)** | `gemini-3.5-flash-lite` | — | — | 1,363 |
| **Unseen OOD (Test)** | `MiniMaxAI/MiniMax-M3` | — | — | 1,352 |
| **Unseen OOD (Test)** | `moonshotai/Kimi-K2.6` | — | — | 1,280 |
| **Unseen OOD (Test)** | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | — | — | 1,258 |
| **Unseen OOD (Test)** | `poolside/laguna-xs-2.1` | — | — | 1,251 |
| **Unseen OOD (Test)** | `mistralai/mistral-small-2603` | — | — | 1,103 |

### 3.3 Counterfactual Intervention Tiers & Hybrid Pattern Counts

- **Counterfactual Tiers (`Train / Dev / Test`):**
  - `g_independent`: `3,800 / 1,985 / 6,060`
  - `p_light`: `1,441 / 688 / 1,788`
  - `p_medium`: `1,494 / 734 / 2,146`
  - `p_heavy`: `981 / 445 / 1,807`
- **Hybrid Boundary Patterns (`Train / Dev / Test`):**
  - `H-P-H`: `3,620 / 1,737 / 5,255` | `H-G-H`: `3,738 / 1,971 / 5,977` | `H-P-G-H`: `2,802 / 1,389 / 4,537`
  - `H-P`: `1,876 / 851 / 2,763` | `P-H`: `1,839 / 919 / 2,736`
  - `H-G`: `1,915 / 991 / 3,098` | `G-H`: `1,885 / 992 / 2,982`
  - Trimmed edge sequences (`H-P-G`, `P-G`): `19 / 4 / 80` (`< 0.2%` of total).

---

## 4. Kaggle Distribution Layout

All data is staged cleanly (zero duplicate records, split into `train / dev / test`) under `release_bundles/kaggle_dataset_gips_dora/` (`~170–300 MB`), ready for `kaggle datasets create` with `isPrivate: true` and directly readable by `train_gips_dora.py`, `evaluate_detector.py`, `run_baselines.py`, and `analyze_gips_geometry.py`. See [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for exact commands.
