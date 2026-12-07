# Paper Figures (`GIPS-DoRA`)

All publication-ready vector graphics (`.svg`, normalized `178 mm` double-column `.pdf`, and `300 DPI` `.png` previews) are organized into two directories:

| Directory | Files | Description | Source Script |
| :--- | :--- | :--- | :--- |
| `figures/architecture/` | `arch_01_overall_gips_dora.{svg,pdf,png}`<br>`arch_02_gips_2stage_svd.{svg,pdf,png}`<br>`arch_03_dora_anchoring_and_head.{svg,pdf,png}`<br>`arch_04_data_and_hybrid_pipeline.{svg,pdf,png}` | Double-column (`178 mm`) 3D isometric CVPR-style vector architecture, 2-stage consensus SVD, DoRA anchoring/retention, and data pipeline diagrams | [`scripts/build_paper_diagrams.py`](../scripts/build_paper_diagrams.py) |
| `figures/results/` | `fig1_tier_progression_and_ood.{pdf,png}`<br>`fig2_causal_ablation_and_subspace_retention.{pdf,png}`<br>`fig3_calibration_and_low_fpr_roc.{pdf,png}`<br>`fig4_selective_abstention_curve.{pdf,png}` | Empirical results across all 38 runs, 29 PEFT checkpoints, calibration, and selective abstention | [`scripts/analyze_post_training_subspace_and_plots.py`](../scripts/analyze_post_training_subspace_and_plots.py) |

See [`figures/captions.md`](captions.md) for copy-ready LaTeX captions.

## Regenerate & Verify Architecture Diagrams
```bash
python scripts/build_paper_diagrams.py --verify
```
Verifies rich 3D vector primitives (`> 120` paths), `0` raster images, `100%` embedded fonts, strict `178.0 mm` page bounds, required technical terms, and `<= 0.3 pt^2` pairwise text-span overlap via PyMuPDF (`fitz`).
