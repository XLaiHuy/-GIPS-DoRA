# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 1024
- **Subspace Rank ($r$):** 32
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.031250`
- **Monte-Carlo Random Principal Angle (50 trials):** `81.358° ± 0.207°` (mean cos = `0.14954`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 25.558° | 3.908° | 77.818° | **+55.800°** | **269.56** | 0.86211 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 27.456° | 4.055° | 81.376° | **+53.903°** | **260.39** | 0.83931 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 23.793° | 3.769° | 83.100° | **+57.565°** | **278.09** | 0.87369 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 26.413° | 3.985° | 89.386° | **+54.945°** | **265.43** | 0.85010 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 23.815° | 3.497° | 85.847° | **+57.543°** | **277.98** | 0.87402 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 24.405° | 3.682° | 87.971° | **+56.954°** | **275.13** | 0.86999 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 27.369° | 3.848° | 80.184° | **+53.989°** | **260.81** | 0.84717 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 27.948° | 3.975° | 85.881° | **+53.410°** | **258.01** | 0.83258 |
| `gpt-6-luna__vs__microsoft/phi-4` | 28.819° | 4.524° | 84.675° | **+52.539°** | **253.81** | 0.82785 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 26.105° | 3.676° | 83.046° | **+55.253°** | **266.91** | 0.85357 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.5512 | 0.5338 | **17.08x** | `15.41, 9.05, 7.61, 6.16, 5.39` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.5336 | 0.5157 | **16.50x** | `15.18, 10.72, 7.62, 6.70, 5.69` |
| `gpt-6-luna` | 1794 | 0.5308 | 0.5072 | **16.23x** | `16.23, 10.18, 7.88, 7.05, 5.92` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.5736 | 0.5575 | **17.84x** | `17.03, 9.88, 7.24, 6.70, 5.81` |
| `microsoft/phi-4` | 1174 | 0.6056 | 0.5832 | **18.66x** | `16.10, 8.63, 6.50, 5.81, 4.89` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.6022 | 0.5593 | **17.90x** | `17.86, 8.87, 6.29, 5.96, 5.35` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.5635 | 0.5169 | **16.54x** | `16.55, 9.06, 6.40, 6.07, 5.08` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.5770 | 0.5341 | **17.09x** | `16.93, 8.66, 6.73, 5.87, 5.30` |
| `gemini-3.5-flash-lite` | 1363 | 0.5798 | 0.5268 | **16.86x** | `16.57, 9.05, 6.17, 5.86, 5.28` |
| `google/gemma-4-31B-it` | 1379 | 0.5672 | 0.5209 | **16.67x** | `16.85, 8.76, 6.16, 5.54, 4.97` |
| `mistralai/mistral-small-2603` | 1103 | 0.6229 | 0.5717 | **18.29x** | `17.24, 7.46, 5.55, 5.35, 4.81` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.5535 | 0.5077 | **16.25x** | `14.39, 9.15, 6.49, 5.80, 5.13` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.5406 | 0.4930 | **15.77x** | `13.60, 8.96, 6.91, 5.92, 5.02` |
| `poolside/laguna-xs-2.1` | 1251 | 0.5554 | 0.5129 | **16.41x** | `13.92, 9.27, 6.57, 5.98, 4.97` |
