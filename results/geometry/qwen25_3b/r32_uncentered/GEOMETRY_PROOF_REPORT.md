# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 2048
- **Subspace Rank ($r$):** 32
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.015625`
- **Monte-Carlo Random Principal Angle (50 trials):** `83.941° ± 0.147°` (mean cos = `0.10530`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 23.390° | 2.991° | 87.596° | **+60.552°** | **412.26** | 0.87748 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 25.341° | 3.339° | 89.330° | **+58.600°** | **398.97** | 0.85564 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 22.685° | 2.565° | 83.163° | **+61.257°** | **417.06** | 0.87482 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 23.337° | 2.564° | 82.676° | **+60.604°** | **412.62** | 0.87745 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 21.814° | 3.012° | 83.954° | **+62.127°** | **422.99** | 0.88704 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 23.910° | 2.673° | 89.999° | **+60.031°** | **408.72** | 0.86637 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 25.625° | 2.949° | 89.594° | **+58.316°** | **397.04** | 0.85545 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 25.269° | 3.153° | 89.198° | **+58.673°** | **399.47** | 0.85493 |
| `gpt-6-luna__vs__microsoft/phi-4` | 26.727° | 3.461° | 86.720° | **+57.215°** | **389.54** | 0.84206 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 24.419° | 2.256° | 89.537° | **+59.522°** | **405.25** | 0.86241 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.6558 | 0.6445 | **41.25x** | `19.01, 10.03, 8.67, 8.00, 6.85` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.6192 | 0.6084 | **38.94x** | `19.10, 10.76, 8.68, 8.47, 7.00` |
| `gpt-6-luna` | 1794 | 0.5945 | 0.5803 | **37.14x** | `18.67, 11.74, 8.84, 8.65, 7.57` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.6905 | 0.6802 | **43.53x** | `21.59, 10.51, 9.85, 8.11, 6.26` |
| `microsoft/phi-4` | 1174 | 0.6868 | 0.6741 | **43.14x** | `19.08, 8.53, 7.33, 6.66, 5.43` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.6654 | 0.6323 | **40.46x** | `20.00, 9.72, 7.74, 6.12, 5.32` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.6247 | 0.5890 | **37.69x** | `18.45, 9.84, 8.58, 6.88, 5.66` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.6440 | 0.6112 | **39.12x** | `19.60, 9.55, 7.81, 6.96, 6.02` |
| `gemini-3.5-flash-lite` | 1363 | 0.6407 | 0.6004 | **38.43x** | `18.32, 10.08, 8.83, 6.73, 5.97` |
| `google/gemma-4-31B-it` | 1379 | 0.6244 | 0.5898 | **37.75x** | `18.95, 9.68, 8.01, 6.71, 5.78` |
| `mistralai/mistral-small-2603` | 1103 | 0.6590 | 0.6178 | **39.54x** | `17.17, 9.62, 7.62, 6.23, 4.94` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.6164 | 0.5801 | **37.13x** | `16.14, 10.29, 7.99, 6.68, 5.53` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.5909 | 0.5547 | **35.50x** | `14.83, 10.87, 7.80, 6.92, 5.32` |
| `poolside/laguna-xs-2.1` | 1251 | 0.6397 | 0.6060 | **38.78x** | `17.32, 8.75, 8.28, 6.47, 5.50` |
