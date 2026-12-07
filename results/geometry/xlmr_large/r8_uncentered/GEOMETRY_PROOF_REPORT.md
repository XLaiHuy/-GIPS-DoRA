# GIPS-DoRA Subspace Geometry Proof Report

- **Hidden Dimension ($D$):** 1024
- **Subspace Rank ($r$):** 8
- **Centered PairDiff:** `False`
- **Random Energy Baseline ($r / D$):** `0.007812`
- **Monte-Carlo Random Principal Angle (50 trials):** `85.725° ± 0.343°` (mean cos = `0.07444`)

## 1. Pairwise Principal Angles (Seen Generators vs Random Baseline)

| Generator Pair | Mean Angle | Min Angle | Max Angle | Angle Reduction vs Random | Z-score vs Random | Mean Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `THUDM/glm-4-9b-chat__vs__deepseek-ai/DeepSeek-V4.1-Flash` | 25.799° | 4.895° | 72.022° | **+59.927°** | **174.55** | 0.84092 |
| `THUDM/glm-4-9b-chat__vs__gpt-6-luna` | 26.767° | 5.132° | 79.303° | **+58.958°** | **171.73** | 0.82577 |
| `THUDM/glm-4-9b-chat__vs__meta-llama/Llama-3.3-70B-Instruct` | 24.525° | 4.651° | 83.693° | **+61.200°** | **178.26** | 0.84235 |
| `THUDM/glm-4-9b-chat__vs__microsoft/phi-4` | 24.789° | 4.842° | 82.519° | **+60.937°** | **177.49** | 0.84026 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__gpt-6-luna` | 15.298° | 4.864° | 28.617° | **+70.427°** | **205.14** | 0.95544 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__meta-llama/Llama-3.3-70B-Instruct` | 28.702° | 5.002° | 84.932° | **+57.023°** | **166.09** | 0.78726 |
| `deepseek-ai/DeepSeek-V4.1-Flash__vs__microsoft/phi-4` | 27.504° | 4.864° | 71.634° | **+58.222°** | **169.58** | 0.82261 |
| `gpt-6-luna__vs__meta-llama/Llama-3.3-70B-Instruct` | 31.295° | 5.267° | 89.342° | **+54.430°** | **158.54** | 0.76015 |
| `gpt-6-luna__vs__microsoft/phi-4` | 29.265° | 6.264° | 75.382° | **+56.460°** | **164.45** | 0.80181 |
| `meta-llama/Llama-3.3-70B-Instruct__vs__microsoft/phi-4` | 24.426° | 4.888° | 69.995° | **+61.299°** | **178.55** | 0.85689 |

## 2. Seen Generators Subspace & Consensus Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `THUDM/glm-4-9b-chat` | 1476 | 0.3593 | 0.3447 | **44.12x** | `15.41, 9.05, 7.61, 6.16, 5.39` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 1691 | 0.3416 | 0.3223 | **41.26x** | `15.18, 10.72, 7.62, 6.70, 5.69` |
| `gpt-6-luna` | 1794 | 0.3383 | 0.3149 | **40.31x** | `16.23, 10.18, 7.88, 7.05, 5.92` |
| `meta-llama/Llama-3.3-70B-Instruct` | 1581 | 0.3892 | 0.3601 | **46.09x** | `17.03, 9.88, 7.24, 6.70, 5.81` |
| `microsoft/phi-4` | 1174 | 0.4300 | 0.4081 | **52.23x** | `16.10, 8.63, 6.50, 5.81, 4.89` |

## 3. Unseen Generators Zero-Shot Projection Capture

| Generator Model | Pairs | Top-r Explained Var | Consensus Energy Ratio | Gain over Random ($r/D$) | Top-5 Singular Values |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MiniMaxAI/MiniMax-M3` | 1352 | 0.4291 | 0.3783 | **48.42x** | `17.86, 8.87, 6.29, 5.96, 5.35` |
| `Qwen/Qwen3.8-27B` | 1428 | 0.3757 | 0.3332 | **42.65x** | `16.55, 9.06, 6.40, 6.07, 5.08` |
| `anthropic/claude-haiku-5.5` | 1387 | 0.3921 | 0.3559 | **45.55x** | `16.93, 8.66, 6.73, 5.87, 5.30` |
| `gemini-3.5-flash-lite` | 1363 | 0.3904 | 0.3342 | **42.77x** | `16.57, 9.05, 6.17, 5.86, 5.28` |
| `google/gemma-4-31B-it` | 1379 | 0.3801 | 0.3367 | **43.10x** | `16.85, 8.76, 6.16, 5.54, 4.97` |
| `mistralai/mistral-small-2603` | 1103 | 0.4463 | 0.3966 | **50.76x** | `17.24, 7.46, 5.55, 5.35, 4.81` |
| `moonshotai/Kimi-K2.6` | 1280 | 0.3633 | 0.3213 | **41.12x** | `14.39, 9.15, 6.49, 5.80, 5.13` |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | 1258 | 0.3474 | 0.3085 | **39.49x** | `13.60, 8.96, 6.91, 5.92, 5.02` |
| `poolside/laguna-xs-2.1` | 1251 | 0.3656 | 0.3387 | **43.35x** | `13.92, 9.27, 6.57, 5.98, 4.97` |
