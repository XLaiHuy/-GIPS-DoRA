# Publication-Ready Figure Captions (`GIPS-DoRA`)

Below are ready-to-use LaTeX captions matching the exact file paths under `figures/` (`178 mm` double-column vector PDFs, editable SVGs, and `300 DPI` PNG previews).

---

## Architecture & Benchmark Pipeline Figures (`figures/architecture/`)

### Figure A1 (`figures/architecture/arch_01_overall_gips_dora.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/architecture/arch_01_overall_gips_dora.pdf}
  \caption{\textbf{Overview of the GIPS-DoRA Hierarchical Provenance and Boundary Segmentation Pipeline.}
  Given a mixed Vietnamese academic document $(s_1, \dots, s_6)$, early backbone layers ($0 \dots L{-}5$) stay frozen while the final four Transformer blocks ($L{-}4 \dots L{-}1$) adapt attention projections (\texttt{query}/\texttt{key}/\texttt{value} on \textsc{XLM-R-large}, 12 modules; \texttt{q/k/v/o\_proj} on \textsc{Qwen2.5-3B}, 16 modules) using the frozen offline 2-stage consensus basis $Q_{\text{GIPS}}$ ($r=16$). Token states traverse a hierarchical detector head (\texttt{dora\_proj} with frozen identity base $W_0 = I$, sentence attention pooling into $e_1 \dots e_N$, a 2-layer bidirectional \textsc{Bi-Sentence Transformer} supplying lookahead context for causal LLMs, and an emission linear + \textsc{Linear-Chain CRF} layer with Viterbi decoding) to localize sentence-level \texttt{H/P/G} provenance tags and exact transition boundaries while supporting OOD, ECE calibration, and low-FPR abstention evaluation. Training-only objectives (\textbf{b} CRF NLL, \textbf{c} orthogonal subspace drift loss) add zero inference overhead.}
  \label{fig:overall_arch}
\end{figure*}
```

### Figure A2 (`figures/architecture/arch_02_gips_2stage_svd.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/architecture/arch_02_gips_2stage_svd.pdf}
  \caption{\textbf{Offline Two-Stage Module-Input-Aligned Consensus SVD and Unseen OOD Subspace Geometry.}
  (\textbf{Top}) Forward pre-hooks capture paired mean representations $(h_H, h_{\text{AI}})$ at every target linear module input space to form topic-canceled difference vectors $\Delta h = h_{\text{AI}} - h_H$, followed by Tikhonov-damped spherical L2 normalization to balance light paraphrases against independent AI prose. Stage-1 truncated SVD produces equal-vote orthonormal bases $Q_1, \dots, Q_5 \in \mathbb{R}^{d \times 16}$ across the 5 seen training LLMs, and Stage-2 consensus SVD over $C = \frac{1}{\sqrt{5}}[Q_1 \mid \dots \mid Q_5]$ isolates the shared basis $Q_{\text{GIPS}}$ while attenuating generator-specific quirks. (\textbf{Bottom}) Evaluated on 9 completely held-out unseen LLMs, $Q_{\text{GIPS}}$ ($r=16$) reduces pairwise principal angles by $+58.80^\circ$ (\textsc{XLM-R-large}) and $+66.07^\circ$ (\textsc{Qwen2.5-3B}) while capturing $27.7\times$ and $68.5\times$ (up to $119.3\times$ at $r=8$) higher variance than random orthonormal bases.}
  \label{fig:gips_2stage_svd}
\end{figure*}
```

### Figure A3 (`figures/architecture/arch_03_dora_anchoring_and_head.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/architecture/arch_03_dora_anchoring_and_head.pdf}
  \caption{\textbf{GIPS-DoRA Weight Decomposition, Hard vs.\ Soft Anchoring, and Post-Training Retention Audit.}
  (\textbf{a}) Each adapted projection decomposes updated weights into row-normalized direction and learnable magnitude $W' = m \odot (W_0 + BA)/\|W_0 + BA\|_2$ across backbone layers (`12`/`16` modules) and the head token adapter \texttt{dora\_proj} (frozen identity $W_0 = I$). (\textbf{b}) \emph{Hard} GIPS-DoRA freezes $A = Q_{\text{GIPS}}^T$ (50\% fewer low-rank parameters, lowest 3-class ECE $0.1014$), whereas \emph{Soft-Anchor} GIPS-DoRA initializes $A(0) = Q_{\text{GIPS}}^T$ and regularizes orthogonal drift under a constant or cosine $\lambda(t)$ schedule, yielding significant OOD Macro-F1 gains on \textsc{Qwen2.5-3B} ($+0.0097$, $p = 0.0004$). (\textbf{c}) Across 29 audited PEFT checkpoints, unconstrained LoRA/DoRA drift out of $Q_{\text{GIPS}}$ ($6.7\%$--$12.3\%$ retention) while GIPS anchoring enforces $44.4\%$--$100.0\%$ retention.}
  \label{fig:dora_anchoring_head}
\end{figure*}
```

### Figure A4 (`figures/architecture/arch_04_data_and_hybrid_pipeline.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/architecture/arch_04_data_and_hybrid_pipeline.pdf}
  \caption{\textbf{Pre-ChatGPT Thesis Curation, Document-Disjoint Splitting, and 7-Pattern Hybrid Benchmark.}
  From 507 pre-ChatGPT Vietnamese Computer Science theses (2007--2022), PyMuPDF layout stripping (427 clean PDFs) and Stage-2 quality/near-duplicate filtering yield 370 CS documents (14,799 passages) plus 9 held-out non-CS OOD documents (624 chunks). Documents are split by SHA-256 \texttt{document\_id} \emph{before AI generation} into Train/Dev/Test (294 / 39 / 37 documents). Four provenance tiers (\texttt{p\_light}, \texttt{p\_medium}, \texttt{p\_heavy}, \texttt{g\_independent}) are generated across 5 \emph{Seen} LLMs for Train/Dev (7,716 / 3,852 CFs) and 9 \emph{Unseen} OOD LLMs for Test (11,801 CFs), then assembled into 53,976 symmetric 7-pattern hybrid sequences totaling 372,545 labeled sentences (length-only shortcut F1 = 0.2908).}
  \label{fig:data_pipeline}
\end{figure*}
```

---

## Empirical Results Figures (`figures/results/`)

### Figure R1 (`figures/results/fig1_tier_progression_and_ood.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/results/fig1_tier_progression_and_ood.pdf}
  \caption{\textbf{Three-Tier Model Progression and 9-LLM Out-of-Distribution Generalization (38-Run Campaign).}
  Transformer PEFT architectures (\textsc{XLM-R-large} and \textsc{Qwen2.5-3B}) outperform classical (\textsc{TF-IDF+SVM}) and deep sequence baselines (\textsc{BiLSTM+CRF}, \textsc{TextCNN+CRF}) by $+10.0$ to $+26.8$ Macro-F1 points ($p = 9.999\times 10^{-5}$). Across all 9 unseen LLMs, \textsc{GIPS-Soft} (BF16, 3 seeds) achieves a statistically significant improvement over standard \textsc{DoRA} on \textsc{Qwen2.5-3B} ($\Delta = +0.0097$, 95\% CI $[+0.0058, +0.0147]$, $p = 0.0004$), while \textsc{Hard GIPS-DoRA} on \textsc{XLM-R-large} preserves OOD parity ($0.7699$ vs.\ $0.7684$) with 50\% fewer low-rank parameters.}
  \label{fig:tier_ood}
\end{figure*}
```

### Figure R2 (`figures/results/fig2_causal_ablation_and_subspace_retention.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/results/fig2_causal_ablation_and_subspace_retention.pdf}
  \caption{\textbf{Causal Ablations and Post-Training GIPS Subspace Retention ($\mathcal{R}_{\text{GIPS}}$ across 29 PEFT Checkpoints).}
  Unconstrained \textsc{LoRA} and \textsc{DoRA} lose nearly all alignment with $Q_{\text{GIPS}}$ during fine-tuning ($\mathcal{R}_{\text{GIPS}} = 12.0\%$--$12.3\%$ on \textsc{XLM-R-large}; $6.7\%$--$7.1\%$ on \textsc{Qwen2.5-3B}), whereas random fixed orthogonal adapters retain only $1.1\%$--$1.4\%$ and degrade boundary/overall F1. Hard and soft GIPS anchoring enforce $100\%$ and $42\%$--$63\%$ retention respectively, explaining both geometric alignment ($27.7\times$--$68.5\times$ random at $r=16$) and OOD robustness.}
  \label{fig:subspace_retention}
\end{figure*}
```

### Figure R3 (`figures/results/fig3_calibration_and_low_fpr_roc.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/results/fig3_calibration_and_low_fpr_roc.pdf}
  \caption{\textbf{Probability Calibration and Low-False-Positive-Rate (1\% / 5\% FPR) Safety Operating Points.}
  Reliability curves and 15-bin Expected Calibration Error (ECE) show that \textsc{XLM-R-large Hard GIPS-DoRA} attains the lowest calibration error across the entire study ($\text{ECE} = 0.1014$, binary AI $\text{ECE} = 0.0554$). Under strict academic-integrity false-accusation caps ($1\%$ and $5\%$ Human FPR), GIPS anchoring improves \textsc{Qwen2.5-3B} AI recall from $0.4765/0.6769$ (\textsc{DoRA}) to $0.5012/0.7113$ (\textsc{GIPS-Soft}) and $0.5138/0.7159$ (\textsc{GIPS-Hard}).}
  \label{fig:calibration_low_fpr}
\end{figure*}
```

### Figure R4 (`figures/results/fig4_selective_abstention_curve.pdf`)
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/results/fig4_selective_abstention_curve.pdf}
  \caption{\textbf{Selective Abstention Risk--Coverage Trade-off on the 166,639-Sentence Test Set.}
  Abstaining on the lowest-confidence predictions ($100\% \to 70\%$ coverage) monotonically increases Macro-F1 while suppressing human false-accusation rates across both \textsc{XLM-R-large} and \textsc{Qwen2.5-3B}, demonstrating safe human-in-the-loop deployment behavior.}
  \label{fig:selective_abstention}
\end{figure*}
```
