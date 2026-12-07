# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 2048
- **Subspace Rank ($r$):** 16
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.007812`
- **Monte-Carlo Random Principal Angle (50 trials):** `85.739° ± 0.201°` (mean cos = `0.07421`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 19.007° | 3.411° | 71.711° | **+66.732°** | **331.20** | 0.91070 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 22.389° | 3.903° | 86.350° | **+63.349°** | **314.41** | 0.87137 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 15.651° | 3.219° | 49.545° | **+70.088°** | **347.86** | 0.94218 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 18.596° | 2.945° | 70.047° | **+67.143°** | **333.24** | 0.91407 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 17.618° | 3.302° | 82.709° | **+68.121°** | **338.09** | 0.91241 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 19.880° | 3.253° | 89.987° | **+65.858°** | **326.87** | 0.89125 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 21.382° | 3.384° | 70.755° | **+64.356°** | **319.41** | 0.89231 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 21.469° | 3.814° | 77.930° | **+64.269°** | **318.98** | 0.88533 |
| `gpt-6-luna__vs__microsoft/phi-4` | 22.301° | 4.115° | 77.509° | **+63.438°** | **314.85** | 0.88135 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 18.401° | 2.717° | 61.273° | **+67.338°** | **334.21** | 0.91859 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.5871 | 0.5786 | **74.06x** | `19.01, 10.03, 8.67, 8.00, 6.85` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.5504 | 0.5402 | **69.14x** | `19.10, 10.76, 8.68, 8.47, 7.00` |
| `gpt-6-luna` | 1794 | 0.5243 | 0.5126 | **65.61x** | `18.67, 11.74, 8.84, 8.65, 7.57` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.6298 | 0.6213 | **79.53x** | `21.59, 10.51, 9.85, 8.11, 6.26` |
| `microsoft/phi-4` | 1174 | 0.6225 | 0.6134 | **78.52x** | `19.08, 8.53, 7.33, 6.66, 5.43` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.6007 | 0.5717 | **73.18x** | `20.00, 9.72, 7.74, 6.12, 5.32` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.5552 | 0.5257 | **67.28x** | `18.45, 9.84, 8.58, 6.88, 5.66` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.5781 | 0.5513 | **70.56x** | `19.60, 9.55, 7.81, 6.96, 6.02` |
| `gemini-3.5-flash-lite` | 1363 | 0.5727 | 0.5369 | **68.72x** | `18.32, 10.08, 8.83, 6.73, 5.97` |
| `google/gemma-4-31B-it` | 1379 | 0.5567 | 0.5298 | **67.82x** | `18.95, 9.68, 8.01, 6.71, 5.78` |
| `mistralai/mistral-small-2603` | 1103 | 0.5921 | 0.5565 | **71.23x** | `17.17, 9.62, 7.62, 6.23, 4.94` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.5428 | 0.5150 | **65.92x** | `16.14, 10.29, 7.99, 6.68, 5.53` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.5164 | 0.4895 | **62.66x** | `14.83, 10.87, 7.80, 6.92, 5.32` |
| `poolside/laguna-xs-2.1` | 1251 | 0.5679 | 0.5417 | **69.34x** | `17.32, 8.75, 8.28, 6.47, 5.50` |
