# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 2048
- **Subspace Rank ($r$):** 8
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.003906`
- **Monte-Carlo Random Principal Angle (50 trials):** `87.018° ± 0.245°` (mean cos = `0.05199`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 17.119° | 4.146° | 52.898° | **+69.899°** | **285.37** | 0.92300 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 20.533° | 4.920° | 72.330° | **+66.485°** | **271.43** | 0.88072 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 15.818° | 3.638° | 45.921° | **+71.200°** | **290.69** | 0.93655 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 14.513° | 3.592° | 38.302° | **+72.505°** | **296.01** | 0.94947 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 12.044° | 3.762° | 32.342° | **+74.974°** | **306.09** | 0.96682 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 16.284° | 4.571° | 37.004° | **+70.734°** | **288.78** | 0.93888 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 16.534° | 4.216° | 48.508° | **+70.484°** | **287.76** | 0.93312 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 19.528° | 5.442° | 60.326° | **+67.490°** | **275.54** | 0.90124 |
| `gpt-6-luna__vs__microsoft/phi-4` | 19.159° | 5.113° | 63.330° | **+67.859°** | **277.04** | 0.90166 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 14.674° | 3.412° | 41.811° | **+72.344°** | **295.35** | 0.94840 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.5144 | 0.5017 | **128.45x** | `19.01, 10.03, 8.67, 8.00, 6.85` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.4779 | 0.4702 | **120.37x** | `19.10, 10.76, 8.68, 8.47, 7.00` |
| `gpt-6-luna` | 1794 | 0.4530 | 0.4388 | **112.33x** | `18.67, 11.74, 8.84, 8.65, 7.57` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.5621 | 0.5507 | **140.98x** | `21.59, 10.51, 9.85, 8.11, 6.26` |
| `microsoft/phi-4` | 1174 | 0.5551 | 0.5457 | **139.69x** | `19.08, 8.53, 7.33, 6.66, 5.43` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.5338 | 0.5088 | **130.24x** | `20.00, 9.72, 7.74, 6.12, 5.32` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.4842 | 0.4545 | **116.34x** | `18.45, 9.84, 8.58, 6.88, 5.66` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.5099 | 0.4879 | **124.91x** | `19.60, 9.55, 7.81, 6.96, 6.02` |
| `gemini-3.5-flash-lite` | 1363 | 0.5034 | 0.4676 | **119.71x** | `18.32, 10.08, 8.83, 6.73, 5.97` |
| `google/gemma-4-31B-it` | 1379 | 0.4898 | 0.4635 | **118.65x** | `18.95, 9.68, 8.01, 6.71, 5.78` |
| `mistralai/mistral-small-2603` | 1103 | 0.5215 | 0.4912 | **125.74x** | `17.17, 9.62, 7.62, 6.23, 4.94` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.4699 | 0.4424 | **113.24x** | `16.14, 10.29, 7.99, 6.68, 5.53` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.4434 | 0.4151 | **106.28x** | `14.83, 10.87, 7.80, 6.92, 5.32` |
| `poolside/laguna-xs-2.1` | 1251 | 0.4938 | 0.4619 | **118.24x** | `17.32, 8.75, 8.28, 6.47, 5.50` |
