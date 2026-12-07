# Post-Training GIPS Subspace Retention Audit (All PEFT Checkpoints)

| Backbone & Adapter Config | Seeds | Modules/Run | $\mathcal{R}_{\text{lowrank}}(\Delta W, Q_{\text{GIPS}})$ (%) | $\mathcal{R}_{A}(A, Q_{\text{GIPS}})$ (%) | Head Retention (%) | Unseen Mean Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `xlm-roberta-large | gips_dora (none)` | 3 | 12 | **100.00%** | 100.00% | 100.00% | 0.7699 ± 0.0104 |
| `xlm-roberta-large | gips_dora_soft [dir+cos, lam=0.5] (none)` | 1 | 12 | **63.31%** | 81.22% | 51.35% | 0.7799 |
| `xlm-roberta-large | gips_dora_soft [dir+const, lam=0.15] (none)` | 3 | 12 | **44.36 ± 0.98%** | 68.00 ± 0.69% | 42.69% | 0.7614 ± 0.0162 |
| `xlm-roberta-large | gips_dora_soft [dir+cos, lam=0.15] (none)` | 3 | 12 | **41.98 ± 2.26%** | 66.13 ± 1.49% | 42.99% | 0.7490 ± 0.0226 |
| `xlm-roberta-large | gips_dora_soft [raw+cos, lam=0.15] (none)` | 1 | 12 | **40.04%** | 61.57% | 42.49% | 0.7603 |
| `xlm-roberta-large | gips_dora_soft [dir+cos, lam=0] (none)` | 1 | 12 | **27.12%** | 49.63% | 39.80% | 0.7767 |
| `xlm-roberta-large | lora (none)` | 3 | 12 | **12.33 ± 0.65%** | 8.77 ± 0.52% | 14.85% | 0.7700 ± 0.0026 |
| `xlm-roberta-large | dora (none)` | 3 | 12 | **12.02 ± 0.73%** | 8.60 ± 0.60% | 14.88% | 0.7684 ± 0.0047 |
| `xlm-roberta-large | random_fixed_dora (none)` | 1 | 12 | **1.42%** | 1.43% | 1.78% | 0.7697 |
| `Qwen2.5-3B | gips_dora (bf16)` | 1 | 16 | **100.00%** | 100.00% | 100.00% | 0.7536 |
| `Qwen2.5-3B | gips_dora_soft [dir+cos, lam=0.15] (nf4)` | 1 | 16 | **51.10%** | 70.09% | 27.81% | 0.7518 |
| `Qwen2.5-3B | gips_dora_soft [dir+cos, lam=0.15] (bf16)` | 3 | 16 | **47.40 ± 0.89%** | 68.49 ± 1.42% | 31.26% | 0.7381 ± 0.0190 |
| `Qwen2.5-3B | lora (bf16)` | 1 | 16 | **7.05%** | 4.77% | 3.67% | 0.7345 |
| `Qwen2.5-3B | dora (bf16)` | 3 | 16 | **6.66 ± 0.18%** | 4.65 ± 0.13% | 5.07% | 0.7285 ± 0.0083 |
| `Qwen2.5-3B | random_fixed_dora (bf16)` | 1 | 16 | **1.06%** | 0.82% | 1.04% | 0.7318 |
