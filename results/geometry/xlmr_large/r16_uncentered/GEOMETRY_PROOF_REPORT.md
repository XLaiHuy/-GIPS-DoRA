# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 1024
- **Subspace Rank ($r$):** 16
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.015625`
- **Monte-Carlo Random Principal Angle (50 trials):** `83.946° ± 0.265°` (mean cos = `0.10520`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 24.266° | 4.564° | 74.462° | **+59.680°** | **225.50** | 0.86969 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 26.693° | 4.652° | 75.036° | **+57.254°** | **216.33** | 0.84491 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 20.932° | 4.264° | 80.181° | **+63.014°** | **238.10** | 0.89680 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 26.247° | 4.465° | 87.069° | **+57.699°** | **218.01** | 0.83321 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 22.212° | 3.980° | 60.181° | **+61.735°** | **233.26** | 0.89379 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 23.196° | 4.325° | 75.776° | **+60.751°** | **229.54** | 0.87918 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 26.471° | 4.485° | 87.113° | **+57.475°** | **217.17** | 0.84523 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 28.610° | 4.679° | 85.164° | **+55.336°** | **209.09** | 0.81704 |
| `gpt-6-luna__vs__microsoft/phi-4` | 27.182° | 5.340° | 85.129° | **+56.764°** | **214.48** | 0.84144 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 25.707° | 4.438° | 83.374° | **+58.240°** | **220.06** | 0.83829 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.4464 | 0.4333 | **27.73x** | `15.41, 9.05, 7.61, 6.16, 5.39` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.4273 | 0.4138 | **26.48x** | `15.18, 10.72, 7.62, 6.70, 5.69` |
| `gpt-6-luna` | 1794 | 0.4203 | 0.3999 | **25.59x** | `16.23, 10.18, 7.88, 7.05, 5.92` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.4745 | 0.4607 | **29.49x** | `17.03, 9.88, 7.24, 6.70, 5.81` |
| `microsoft/phi-4` | 1174 | 0.5111 | 0.4884 | **31.26x** | `16.10, 8.63, 6.50, 5.81, 4.89` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.5067 | 0.4697 | **30.06x** | `17.86, 8.87, 6.29, 5.96, 5.35` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.4579 | 0.4194 | **26.84x** | `16.55, 9.06, 6.40, 6.07, 5.08` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.4746 | 0.4425 | **28.32x** | `16.93, 8.66, 6.73, 5.87, 5.30` |
| `gemini-3.5-flash-lite` | 1363 | 0.4741 | 0.4284 | **27.42x** | `16.57, 9.05, 6.17, 5.86, 5.28` |
| `google/gemma-4-31B-it` | 1379 | 0.4614 | 0.4232 | **27.08x** | `16.85, 8.76, 6.16, 5.54, 4.97` |
| `mistralai/mistral-small-2603` | 1103 | 0.5265 | 0.4831 | **30.92x** | `17.24, 7.46, 5.55, 5.35, 4.81` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.4478 | 0.4124 | **26.39x** | `14.39, 9.15, 6.49, 5.80, 5.13` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.4314 | 0.3936 | **25.19x** | `13.60, 8.96, 6.91, 5.92, 5.02` |
| `poolside/laguna-xs-2.1` | 1251 | 0.4495 | 0.4187 | **26.79x** | `13.92, 9.27, 6.57, 5.98, 4.97` |
