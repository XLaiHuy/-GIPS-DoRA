#!/usr/bin/env python3
"""Build and verify 4 CVPR-grade 3D isometric architecture & pipeline diagrams.

Typography & Visual Standard:
  - Headings & labels: Helvetica Neue (CVPR/NeurIPS modern academic styling)
  - Mathematical formulas, fractions, norms & subscripts/superscripts:
    compiled via local `pdflatex` (amsmath, amssymb, bm) and embedded as pure
    vector glyph outlines (0 raster images, 100% embedded fonts, <= 0.3 pt^2 overlap).
  - Outputs: editable SVG (.svg), 178.0 mm double-column vector PDF (.pdf),
    and 300-DPI PNG preview (.png) inside figures/architecture/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cvpr_primitives import (  # noqa: E402
    PALETTE,
    adapter_bowtie_icon,
    badge_pill,
    flame_icon,
    iso_prism,
    iso_stack,
    mini_matrix_grid,
    op_circle,
    orth_path,
    prob_heatbar_row,
    rect_box,
    snowflake_icon,
    stopgrad_icon,
    subspace_plane_3d,
    svg_defs,
    tensor_cube,
    text_label,
    trapezoid_prism,
    vertical_layer_group_3d,
)
from latex_math_svg import LatexMathRenderer  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
ARCH_DIR = REPO_ROOT / "figures" / "architecture"
RESULTS_FIG_DIR = REPO_ROOT / "figures" / "results"
SOURCE_RESULTS_FIG_DIR = REPO_ROOT / "outputs" / "full_study_gcp" / "figures"

PAGE_WIDTH_MM = 178.0
PT_PER_MM = 72.0 / 25.4

class _LazyMath:
    """Defer pdflatex discovery until diagram generation actually renders LaTeX."""

    def __init__(self) -> None:
        self._instance: LatexMathRenderer | None = None

    def _get(self) -> LatexMathRenderer:
        if self._instance is None:
            self._instance = LatexMathRenderer()
        return self._instance

    def __getattr__(self, name: str):
        return getattr(self._get(), name)


MATH = _LazyMath()

ALL_LATEX_EXPRS = [
    # Diagram 1 (arch_01)
    r"s_1", r"s_2", r"s_3", r"s_4", r"s_5", r"s_6",
    r"0 \dots L{-}5", r"L{-}4 \dots L{-}3", r"L{-}2 \dots L{-}1",
    r"h_H", r"h_{\mathrm{AI}}",
    r"r = 16", r"Q_{\mathrm{GIPS}}", r"\mathbb{R}^{d \times 16}\;\text{OOD Basis}",
    r"A \to Q_{\mathrm{GIPS}}^\top",
    r"W_0 = I + BA", r"\mathrm{Dim}\;d",
    r"\alpha_k \to \mathbf{e}_i",
    r"\mathbf{e}_1", r"\mathbf{e}_2", r"\mathbf{e}_N",
    r"\mathbb{R}^d \to 3\;\text{logits}", r"T_{ij}\;\text{transitions}",
    r"\mathbf{y}^* \in \{\mathrm{H},\mathrm{P},\mathrm{G}\}^N", r"\text{Logits} + T_{ij}",
    r"\mathcal{L}_{\mathrm{CRF}} = -\log P(\mathbf{y}^* \mid \mathbf{e})",
    r"A", r"\lambda(t)",
    r"\mathcal{L}_{\mathrm{GIPS}}(t) = \dfrac{\lambda(t)}{r}\,\big\|A(I - Q_{\mathrm{GIPS}} Q_{\mathrm{GIPS}}^\top)\big\|_F^2",
    r"A = Q_{\mathrm{GIPS}}^\top",
    r"Q_{\mathrm{GIPS}} \in \mathbb{R}^{d \times 16}\!:\;\text{SVD Basis}\quad|\quad W_0, B, A, \mathbf{m}\!:\;\text{DoRA Factors}",
    r"\mathbf{e}_i\!:\;\text{Sentence Vec}\quad|\quad T_{ij}\!:\;\text{CRF Matrix}\quad|\quad s_1 \dots s_6\!:\;\text{Spans}",
    # Diagram 2 (arch_02)
    r"h_H\;\text{(Pre-hook)}", r"h_{\mathrm{AI}}\;\text{(Same topic)}",
    r"\Delta h = h_{\mathrm{AI}} - h_H",
    r"\widetilde{\Delta h} = \dfrac{\Delta h}{\sqrt{\|\Delta h\|_2^2 + \tau^2}}",
    r"\tau = \max(0.1\,\mathrm{med}\|\Delta h\|_2,\,10^{-6})",
    r"\mathrm{SVD}\;(r{=}16)",
    r"Q_1 \in \mathbb{R}^{d \times 16}", r"Q_2 \in \mathbb{R}^{d \times 16}",
    r"Q_3 \in \mathbb{R}^{d \times 16}", r"Q_4 \in \mathbb{R}^{d \times 16}",
    r"Q_5 \in \mathbb{R}^{d \times 16}",
    r"\mathbf{C} \in \mathbb{R}^{d \times 80}",
    r"\mathbf{C} = \dfrac{1}{\sqrt{5}}\big[Q_1 \mid \dots \mid Q_5\big]",
    r"\mathrm{Top}\text{-}16",
    r"\mathrm{span}(Q_{\mathrm{GIPS}})",
    r"D = 1024", r"r{=}16:\;\Delta\theta = +58.80^\circ",
    r"D = 2048", r"r{=}16:\;\Delta\theta = +66.07^\circ",
    r"r = 8", r"r = 16", r"r = 32",
    r"44.1\times", r"119.3\times", r"27.7\times", r"68.5\times", r"16.9\times", r"38.3\times",
    r"14\times\text{--}119\times\;\text{signal density}",
    # Diagram 3 (arch_03)
    r"\mathbf{x}", r"\mathbb{R}^d",
    r"W_0 \in \mathbb{R}^{d \times d}", r"W_0 = I\;\text{(Head dora\_proj)}",
    r"A \in \mathbb{R}^{16 \times d}", r"d \to 16",
    r"B \in \mathbb{R}^{d \times 16}", r"16 \to d",
    r"Q_{\mathrm{GIPS}}^\top",
    r"\dfrac{1}{\|\cdot\|_2}",
    r"\mathbf{m}", r"\mathbb{R}^{d \times 1}",
    r"W'\mathbf{x}",
    r"W' = \mathbf{m} \odot \dfrac{W_0 + BA}{\|W_0 + BA\|_2}",
    r"A = Q_{\mathrm{GIPS}}^\top\;\text{(Frozen)}", r"B,\mathbf{m}",
    r"\mathrm{ECE} = 0.1014",
    r"A^{(0)} = Q_{\mathrm{GIPS}}^\top",
    r"+0.0097\;(p = 0.0004)",
    r"\lambda = 0.5", r"\lambda = 0.15",
    r"\mathcal{R}_{\mathrm{GIPS}}\;\text{Audit (29 Checkpoints)}",
    # Diagram 4 (arch_04)
    r"\text{Drop } {<}48\;\text{tok}\;\cdot\;\mathrm{Jaccard} \ge 0.80",
    r"p_{\mathrm{light}} / p_{\mathrm{med}} / p_{\mathrm{heavy}}\;\mathrm{(P)} \;+\; g_{\mathrm{indep}}\;\mathrm{(G)}",
    r"\mathrm{F}_1 = 0.2908",
]


def _ensure_latex_batch() -> None:
    MATH.compile_batch(ALL_LATEX_EXPRS)


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise RuntimeError("Neither Google Chrome nor Microsoft Edge was found for headless SVG->PDF rendering.")


def _bi_arrow_glyph(cx: float, cy: float, w: float = 48.0, color: str = PALETTE["ss_edge"]) -> str:
    hw = w * 0.5
    return (
        orth_path([(cx - hw, cy - 6.0), (cx + hw, cy - 6.0)], color_key="ss", stroke=color, width=1.8, arrow=True)
        + orth_path([(cx + hw, cy + 6.0), (cx - hw, cy + 6.0)], color_key="ss", stroke=color, width=1.8, arrow=True)
    )


def _svg_open(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {w} {h}" width="100%" height="100%">'
    )


# ---------------------------------------------------------------------------
# DIAGRAM 1: OVERALL GIPS-DoRA ARCHITECTURE (178.0 x 104.0 mm -> 1600 x 935)
# ---------------------------------------------------------------------------

def _render_arch_01_svg() -> Tuple[str, float]:
    _ensure_latex_batch()
    W, H = 1600, 935
    height_mm = 104.0
    layers: Dict[str, List[str]] = {"zones": [], "wires": [], "nodes": [], "labels": []}

    def add(layer: str, s: str) -> None:
        if s:
            layers[layer].append(s)

    add("zones", f'<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg"]}"/>')

    # --- COLUMN 0: MIXED DOCUMENT INPUT ---
    add("zones", rect_box(16, 16, 128, 326, fill=PALETTE["panel_bg"], stroke=PALETTE["rule"], stroke_width=1.4, rx=8))
    add("labels", text_label(80, 40, "Mixed Doc", size=15.5, weight="700", color=PALETTE["ink"]))
    add("labels", text_label(80, 59, "Sentence Spans", size=12.5, color=PALETTE["muted"]))
    for idx in range(6):
        sy = 74.0 + idx * 41.0
        add("nodes", tensor_cube(61.0, sy, size=31.0, depth=6.0, front="#EEF2F6", top="#F8FAFC", side="#CBD5E1", edge="#64748B"))
        add("labels", MATH.place(rf"s_{idx + 1}", 76.5, sy + 16.5, scale=1.7, color=PALETTE["ink"]))
    add("wires", orth_path([(144, 178), (180, 178)], color_key="ink", width=1.9, arrow=True))

    # --- ZONE 1A: FROZEN BACKBONE + GIPS-DoRA ---
    add("zones", rect_box(164, 16, 466, 326, fill=PALETTE["vis_panel"], stroke=PALETTE["vis_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(182, 42, "1. Backbone (XLM-R / Qwen2.5-3B)", size=16.5, weight="700", color=PALETTE["vis_dark"], anchor="start"))
    add("nodes", snowflake_icon(604, 37, r=8.5, color=PALETTE["vis_edge"]))

    add(
        "nodes",
        iso_stack(
            182,
            92,
            88,
            106,
            count=3,
            step_x=7.0,
            step_y=-6.0,
            dx=6.0,
            dy=5.0,
            front=PALETTE["vis_fill"],
            top=PALETTE["vis_top"],
            side=PALETTE["vis_side"],
            edge=PALETTE["vis_edge"],
        ),
    )
    add("labels", MATH.place(r"0 \dots L{-}5", 226.0, 134.0, scale=1.6, color=PALETTE["vis_dark"]))
    add("labels", text_label(226, 164, "Frozen", size=12.5, color=PALETTE["muted"]))
    add("wires", orth_path([(286, 145), (314, 145)], color_key="ink", width=1.8, arrow=True))

    add(
        "nodes",
        vertical_layer_group_3d(
            x=316,
            y=74,
            w=96,
            h=106,
            group_title="",
            bar_label="Layer",
            fill=PALETTE["vis_fill"],
            bar_fill=PALETTE["vis_bar"],
            bar_top=PALETTE["vis_top"],
            bar_side=PALETTE["vis_side"],
            edge=PALETTE["vis_edge"],
            dark_text=PALETTE["vis_dark"],
            adapter_label="GIPS-DoRA",
            mixer_x=438,
            mixer_y=127,
        ),
    )
    add("labels", MATH.place(r"L{-}4 \dots L{-}3", 364.0, 88.0, scale=1.45, color=PALETTE["vis_dark"]))
    add("wires", orth_path([(450, 127), (468, 127)], color_key="ink", width=1.8, arrow=True))
    add(
        "nodes",
        vertical_layer_group_3d(
            x=470,
            y=74,
            w=96,
            h=106,
            group_title="",
            bar_label="Layer",
            fill=PALETTE["vis_fill"],
            bar_fill=PALETTE["vis_bar"],
            bar_top=PALETTE["vis_top"],
            bar_side=PALETTE["vis_side"],
            edge=PALETTE["vis_edge"],
            dark_text=PALETTE["vis_dark"],
            adapter_label="GIPS-DoRA",
            mixer_x=594,
            mixer_y=127,
        ),
    )
    add("labels", MATH.place(r"L{-}2 \dots L{-}1", 518.0, 88.0, scale=1.45, color=PALETTE["vis_dark"]))
    add("labels", text_label(440, 258, "Last 4 layers: 12 (XLM-R) / 16 (Qwen) modules", size=13.0, color=PALETTE["vis_dark"]))
    add("wires", orth_path([(606, 127), (674, 127)], color_key="ink", width=2.0, arrow=True, halo=True))

    # --- ZONE 1B: OFFLINE 2-STAGE GIPS PRIOR (MID-LEFT) ---
    add("zones", rect_box(16, 366, 614, 214, fill=PALETTE["txt_panel"], stroke=PALETTE["txt_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(34, 392, "2. Offline 2-Stage GIPS Prior (Frozen)", size=16.5, weight="700", color=PALETTE["txt_dark"], anchor="start"))
    add("nodes", snowflake_icon(604, 387, r=8.5, color=PALETTE["txt_edge"]))

    add("nodes", tensor_cube(38, 434, size=34, depth=6.5, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"]))
    add("labels", MATH.place(r"h_H", 55.0, 452.0, scale=1.65, color=PALETTE["h_dark"]))
    add("nodes", tensor_cube(38, 504, size=34, depth=6.5, front=PALETTE["g_fill"], top=PALETTE["g_top"], side=PALETTE["g_side"], edge=PALETTE["g_edge"]))
    add("labels", MATH.place(r"h_{\mathrm{AI}}", 55.0, 522.0, scale=1.55, color=PALETTE["g_dark"]))
    add("nodes", op_circle(120, 486, "\u2212", r=13.0, fill=PALETTE["txt_fill"], stroke=PALETTE["txt_edge"], text_color=PALETTE["txt_dark"], font_size=18.0))
    add("wires", orth_path([(78, 451), (120, 451), (120, 473)], color_key="txt", width=1.6, arrow=True))
    add("wires", orth_path([(78, 521), (120, 521), (120, 499)], color_key="txt", width=1.6, arrow=True))

    add(
        "nodes",
        iso_stack(
            162,
            458,
            106,
            66,
            count=3,
            step_x=6.5,
            step_y=-5.5,
            dx=6.0,
            dy=4.5,
            front=PALETTE["txt_fill"],
            top=PALETTE["txt_top"],
            side=PALETTE["txt_side"],
            edge=PALETTE["txt_edge"],
            front_title="5 Seen LLMs",
            front_sub="Damped Norm",
            title_color=PALETTE["txt_dark"],
            title_size=13.5,
            sub_size=12.0,
        ),
    )
    add("wires", orth_path([(133, 486), (160, 486)], color_key="txt", width=1.6, arrow=True))

    add("nodes", trapezoid_prism(312, 486, 104, 72, 40, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"]))
    add("labels", text_label(364, 480, "2-Stage SVD", size=13.0, weight="700", color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"r = 16", 364.0, 502.0, scale=1.45, color=PALETTE["muted"]))
    add("wires", orth_path([(286, 486), (310, 486)], color_key="txt", width=1.6, arrow=True))

    add("nodes", iso_prism(456, 444, 134, 84, dx=8.0, dy=6.5, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"], rx=4.0))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}}", 523.0, 474.0, scale=2.0, color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^{d \times 16}\;\text{OOD Basis}", 523.0, 506.0, scale=1.4, color=PALETTE["fus_dark"]))
    add("wires", orth_path([(423, 486), (454, 486)], color_key="txt", width=1.8, arrow=True))

    # Routing bus from Q_GIPS -> Backbone GIPS-DoRA pills & Head dora_proj
    add("wires", orth_path([(523, 437), (523, 294), (364, 294), (364, 224)], color_key="txt", width=1.8, arrow=True, halo=True))
    add("wires", orth_path([(518, 294), (518, 224)], color_key="txt", width=1.8, arrow=True, halo=True))
    add("wires", orth_path([(598, 486), (634, 486), (634, 224), (722, 224), (722, 198)], color_key="txt", width=1.8, arrow=True, halo=True))
    add("labels", text_label(392, 318, "Anchor:", size=12.5, weight="700", color=PALETTE["txt_dark"], anchor="end"))
    add("labels", MATH.place(r"A \to Q_{\mathrm{GIPS}}^\top", 398.0, 314.0, scale=1.45, color=PALETTE["txt_dark"], anchor="start"))

    # --- ZONE 2: CENTER DASHED PANEL (a) — HIERARCHICAL HEAD ---
    add("zones", rect_box(656, 16, 526, 564, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.8, rx=9, dashed=True, dash_array="7,4"))
    add("nodes", badge_pill(682, 40, "(a)", r=12.5, fill=PALETTE["fus_edge"]))
    add("labels", text_label(704, 45, "Hierarchical Provenance & Boundary Head", size=16.5, weight="700", color=PALETTE["fus_dark"], anchor="start"))

    add("nodes", iso_prism(676, 84, 106, 86, dx=7.0, dy=5.5, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"]))
    add("labels", text_label(729, 114, "dora_proj", size=14.5, weight="700", color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"W_0 = I + BA", 729.0, 144.0, scale=1.45, color=PALETTE["fus_dark"]))
    add("nodes", flame_icon(692, 184, scale=0.72))
    add("nodes", adapter_bowtie_icon(714, 184, w=12.0, h=11.0))
    add("labels", MATH.place(r"\mathrm{Dim}\;d", 752.0, 185.0, scale=1.45, color=PALETTE["fus_dark"]))

    add("wires", orth_path([(789, 127), (836, 127)], color_key="ink", width=1.9, arrow=True))

    add("nodes", iso_prism(838, 78, 154, 98, dx=7.0, dy=5.5, front=PALETTE["ss_fill"], top=PALETTE["ss_top"], side=PALETTE["ss_side"], edge=PALETTE["ss_edge"]))
    add("labels", text_label(915, 114, "Sent. Attn Pool", size=14.5, weight="700", color=PALETTE["ss_dark"]))
    add("labels", MATH.place(r"\alpha_k \to \mathbf{e}_i", 915.0, 148.0, scale=1.55, color=PALETTE["ss_dark"]))
    add("nodes", flame_icon(915, 192, scale=0.72))

    add("wires", orth_path([(999, 127), (1032, 127)], color_key="ss", width=1.8, arrow=True))
    for idx_expr, ex in ((r"\mathbf{e}_1", 1036), (r"\mathbf{e}_2", 1078), (r"\mathbf{e}_N", 1126)):
        add("nodes", tensor_cube(ex, 110, size=31, depth=6.0, front=PALETTE["ss_fill"], top=PALETTE["ss_top"], side=PALETTE["ss_side"], edge=PALETTE["ss_edge"]))
        add("labels", MATH.place(idx_expr, ex + 15.5, 126.5, scale=1.65, color=PALETTE["ss_dark"]))
    add("labels", text_label(1117, 130, "...", size=15.0, weight="700", color=PALETTE["ss_dark"]))
    add("labels", text_label(1098, 168, "Sentence Vectors", size=12.5, color=PALETTE["ss_dark"]))

    add("wires", orth_path([(1098, 178), (1098, 250), (796, 250), (796, 286)], color_key="ss", width=1.9, arrow=True, halo=True))

    add(
        "nodes",
        iso_stack(
            694,
            296,
            196,
            148,
            count=2,
            step_x=9.0,
            step_y=-8.0,
            dx=7.0,
            dy=5.5,
            front=PALETTE["ss_fill"],
            top=PALETTE["ss_top"],
            side=PALETTE["ss_side"],
            edge=PALETTE["ss_edge"],
        ),
    )
    add("labels", text_label(792, 326, "Bi-Sentence", size=15.5, weight="700", color=PALETTE["ss_dark"]))
    add("labels", text_label(792, 348, "Transformer (2L)", size=15.0, weight="700", color=PALETTE["ss_dark"]))
    add("nodes", _bi_arrow_glyph(792, 382, w=48.0, color=PALETTE["ss_edge"]))
    add("labels", text_label(792, 412, "Pos + Bidirectional", size=12.5, color=PALETTE["ss_dark"]))
    add("labels", text_label(792, 430, "Fixes Causal LLM Blindness", size=12.0, weight="700", color=PALETTE["ss_dark"]))
    add("nodes", flame_icon(792, 462, scale=0.75))

    add("wires", orth_path([(906, 370), (944, 370)], color_key="ink", width=1.9, arrow=True))

    add("nodes", iso_prism(946, 288, 210, 166, dx=8.0, dy=6.0, front=PALETTE["vis_fill"], top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"], rx=4.0))
    add("labels", text_label(1051, 314, "Linear + CRF Head", size=15.0, weight="700", color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^d \to 3\;\text{logits}", 1051.0, 336.0, scale=1.45, color=PALETTE["vis_dark"]))
    add("nodes", mini_matrix_grid(970, 356, cell=16.0, gap=2.5))
    add("labels", MATH.place(r"T_{ij}\;\text{transitions}", 996.0, 429.0, scale=1.35, color=PALETTE["vis_dark"]))
    add("nodes", rect_box(1046, 358, 96, 48, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.3, rx=5))
    add("labels", text_label(1094, 379, "Viterbi", size=13.5, weight="700", color=PALETTE["vis_dark"]))
    add("labels", text_label(1094, 396, "Path Decode", size=11.5, color=PALETTE["muted"]))
    add("nodes", flame_icon(1051, 474, scale=0.75))

    add("wires", orth_path([(1164, 370), (1214, 370)], color_key="ink", width=2.1, arrow=True, halo=True))

    # --- ZONE 3: OUTPUTS & SAFETY EVALUATION ---
    add("zones", rect_box(1208, 16, 376, 366, fill=PALETTE["h_top"], stroke=PALETTE["h_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(1396, 42, "3. Hybrid Segmentation (SEG)", size=16.5, weight="700", color=PALETTE["h_dark"]))

    cube_specs = [
        ("H", PALETTE["h_fill"], PALETTE["h_top"], PALETTE["h_side"], PALETTE["h_edge"], 1230),
        ("H", PALETTE["h_fill"], PALETTE["h_top"], PALETTE["h_side"], PALETTE["h_edge"], 1284),
        ("P", PALETTE["p_fill"], PALETTE["p_top"], PALETTE["p_side"], PALETTE["p_edge"], 1344),
        ("P", PALETTE["p_fill"], PALETTE["p_top"], PALETTE["p_side"], PALETTE["p_edge"], 1398),
        ("G", PALETTE["g_fill"], PALETTE["g_top"], PALETTE["g_side"], PALETTE["g_edge"], 1458),
        ("G", PALETTE["g_fill"], PALETTE["g_top"], PALETTE["g_side"], PALETTE["g_edge"], 1512),
    ]
    for lbl, c_f, c_t, c_s, c_e, cx in cube_specs:
        add("nodes", tensor_cube(cx, 78, size=38, depth=6.5, front=c_f, top=c_t, side=c_s, edge=c_e, plain_label=lbl, font_size=15.0))
    for bx in (1335, 1449):
        add("wires", f'<line x1="{bx}" y1="64" x2="{bx}" y2="128" stroke="{PALETTE["trn_edge"]}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    add("labels", text_label(1335, 145, "Bnd 1", size=12.0, weight="700", color=PALETTE["trn_edge"]))
    add("labels", text_label(1449, 145, "Bnd 2", size=12.0, weight="700", color=PALETTE["trn_edge"]))

    add("zones", rect_box(1224, 166, 344, 152, fill="#FFFFFF", stroke=PALETTE["rule"], stroke_width=1.3, rx=6))
    add("labels", text_label(1396, 188, "Sentence Class Probability Heatbar", size=13.5, weight="700", color=PALETTE["ink"]))
    add("nodes", prob_heatbar_row(1240, 206, "H", [0.94, 0.90, 0.08, 0.06, 0.04, 0.05], PALETTE["h_fill"], PALETTE["h_edge"], (46, 139, 87), cell_w=41.0, cell_h=18.0, gap=6.0))
    add("nodes", prob_heatbar_row(1240, 234, "P", [0.04, 0.07, 0.86, 0.88, 0.10, 0.09], PALETTE["p_fill"], PALETTE["p_edge"], (212, 130, 22), cell_w=41.0, cell_h=18.0, gap=6.0))
    add("nodes", prob_heatbar_row(1240, 262, "G", [0.02, 0.03, 0.06, 0.06, 0.86, 0.86], PALETTE["g_fill"], PALETTE["g_edge"], (200, 90, 50), cell_w=41.0, cell_h=18.0, gap=6.0))
    for i_idx in range(6):
        add("labels", MATH.place(rf"s_{i_idx + 1}", 1288.0 + i_idx * 47.0, 300.0, scale=1.45, color=PALETTE["muted"]))
    add("labels", text_label(1396, 352, "Exact & Slack Boundary Localization + Span Metrics", size=13.0, weight="700", color=PALETTE["h_dark"]))

    add("zones", rect_box(1208, 400, 376, 180, fill=PALETTE["vis_panel"], stroke=PALETTE["vis_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(1396, 426, "OOD & Calibration Audit", size=16.0, weight="700", color=PALETTE["vis_dark"]))
    audit_cards = [
        ("9 Unseen OOD LLMs", "Macro-F1, AUROC, WinDiff", 442),
        ("Probability Reliability", "15-bin ECE & Brier Score", 488),
        ("Low-FPR Abstention", "TPR @ 1%/5% FPR & Cov.", 534),
    ]
    for title_c, sub_c, cy_c in audit_cards:
        add("nodes", rect_box(1226, cy_c, 340, 36, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.15, rx=5))
        add("labels", text_label(1238, cy_c + 23, title_c, size=13.0, weight="700", color=PALETTE["vis_dark"], anchor="start"))
        add("labels", text_label(1556, cy_c + 23, sub_c, size=12.0, color=PALETTE["muted"], anchor="end"))

    # --- BOTTOM ROW: (b) CRF LOSS, (c) SOFT ANCHOR, & LEGEND BOX ---
    add("zones", rect_box(16, 616, 352, 302, fill=PALETTE["trn_panel"], stroke=PALETTE["trn_edge"], stroke_width=1.7, rx=9, dashed=True, dash_array="6,4"))
    add("nodes", badge_pill(42, 642, "(b)", r=12.5, fill=PALETTE["trn_edge"]))
    add("labels", text_label(64, 647, "CRF Sequence Loss", size=16.0, weight="700", color=PALETTE["trn_dark"], anchor="start"))
    add("labels", text_label(192, 676, "Training-Only Objective", size=13.0, weight="700", color=PALETTE["trn_edge"]))

    add("nodes", iso_prism(42, 704, 134, 66, dx=6.0, dy=4.5, front="#FFFFFF", top=PALETTE["trn_fill"], side=PALETTE["trn_side"], edge=PALETTE["trn_edge"]))
    add("labels", text_label(109, 728, "Gold Sequence", size=13.0, weight="700", color=PALETTE["trn_dark"]))
    add("labels", MATH.place(r"\mathbf{y}^* \in \{\mathrm{H},\mathrm{P},\mathrm{G}\}^N", 109.0, 750.0, scale=1.32, color=PALETTE["muted"]))

    add("nodes", iso_prism(208, 704, 134, 66, dx=6.0, dy=4.5, front="#FFFFFF", top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"]))
    add("labels", MATH.place(r"\text{Logits} + T_{ij}", 275.0, 726.0, scale=1.48, color=PALETTE["vis_dark"]))
    add("labels", text_label(275, 752, "Length-Bucketed", size=12.0, color=PALETTE["muted"]))

    add("nodes", rect_box(42, 798, 300, 96, fill="#FFFFFF", stroke=PALETTE["trn_edge"], stroke_width=1.35, rx=6))
    add("labels", MATH.place(r"\mathcal{L}_{\mathrm{CRF}} = -\log P(\mathbf{y}^* \mid \mathbf{e})", 192.0, 834.0, scale=1.82, color=PALETTE["trn_dark"]))
    add("labels", text_label(192, 874, "Zero inference overhead", size=12.5, color=PALETTE["muted"]))

    add("wires", orth_path([(192, 616), (192, 598), (1051, 598), (1051, 492)], color_key="trn", width=1.8, dashed=True, arrow=True, halo=True))

    # (c) Subspace Anchoring
    add("zones", rect_box(386, 616, 592, 302, fill=PALETTE["trn_panel"], stroke=PALETTE["trn_edge"], stroke_width=1.7, rx=9, dashed=True, dash_array="6,4"))
    add("nodes", badge_pill(412, 642, "(c)", r=12.5, fill=PALETTE["trn_edge"]))
    add("labels", text_label(434, 647, "Subspace Anchoring (Soft vs. Hard)", size=16.0, weight="700", color=PALETTE["trn_dark"], anchor="start"))

    add("nodes", iso_prism(412, 694, 132, 66, dx=6.0, dy=4.5, front="#FFFFFF", top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"]))
    add("labels", text_label(460, 718, "Active", size=13.5, weight="700", color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"A", 495.0, 715.0, scale=1.65, color=PALETTE["fus_dark"]))
    add("labels", text_label(478, 744, "Backbone + Head", size=12.0, color=PALETTE["muted"]))

    add("nodes", iso_prism(412, 796, 132, 66, dx=6.0, dy=4.5, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"]))
    add("labels", text_label(446, 820, "Frozen", size=13.0, weight="700", color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}}", 494.0, 819.0, scale=1.55, color=PALETTE["txt_dark"]))
    add("labels", text_label(478, 846, "Detached Prior", size=12.0, color=PALETTE["muted"]))
    add("nodes", stopgrad_icon(536, 800, size=16.0))
    add("nodes", op_circle(602, 778, "\u0394", r=14.0, fill=PALETTE["trn_fill"], stroke=PALETTE["trn_edge"], text_color=PALETTE["trn_dark"], font_size=17.0, sub="\u22a5"))
    add("wires", orth_path([(550, 727), (602, 727), (602, 764)], color_key="trn", width=1.6, dashed=True, arrow=True))
    add("wires", orth_path([(550, 829), (602, 829), (602, 792)], color_key="trn", width=1.6, dashed=True, arrow=True))

    add("nodes", rect_box(642, 680, 316, 122, fill="#FFFFFF", stroke=PALETTE["trn_edge"], stroke_width=1.4, rx=6))
    add("labels", text_label(800, 704, "Soft Mode Orthogonal Drift Loss", size=13.5, weight="700", color=PALETTE["trn_dark"]))
    add("labels", MATH.place(r"\mathcal{L}_{\mathrm{GIPS}}(t) = \dfrac{\lambda(t)}{r}\,\big\|A(I - Q_{\mathrm{GIPS}} Q_{\mathrm{GIPS}}^\top)\big\|_F^2", 800.0, 742.0, scale=1.56, color=PALETTE["trn_dark"]))
    add("labels", text_label(854, 784, "Const or Cosine schedule", size=12.0, color=PALETTE["muted"], anchor="end"))
    add("labels", MATH.place(r"\lambda(t)", 862.0, 781.0, scale=1.45, color=PALETTE["muted"], anchor="start"))
    add("wires", orth_path([(616, 778), (640, 778)], color_key="trn", width=1.6, dashed=True, arrow=True))

    add("nodes", rect_box(642, 816, 316, 76, fill=PALETTE["vis_fill"], stroke=PALETTE["vis_edge"], stroke_width=1.4, rx=6))
    add("labels", text_label(748, 842, "Hard Mode: Freeze", size=13.5, weight="700", color=PALETTE["vis_dark"], anchor="end"))
    add("labels", MATH.place(r"A = Q_{\mathrm{GIPS}}^\top", 756.0, 839.0, scale=1.55, color=PALETTE["vis_dark"], anchor="start"))
    add("labels", text_label(800, 872, "Zero anchor penalty · 100% retention", size=12.5, color=PALETTE["vis_dark"]))

    add("wires", orth_path([(478, 616), (478, 592), (646, 592), (646, 200), (674, 200)], color_key="trn", width=1.8, dashed=True, arrow=True, halo=True))
    add("wires", orth_path([(646, 280), (534, 280), (534, 224)], color_key="trn", width=1.7, dashed=True, arrow=True, halo=True))

    # --- SYMBOL & NOTATION LEGEND BOX (BOTTOM-RIGHT) ---
    add("zones", rect_box(996, 616, 588, 302, fill=PALETTE["panel_bg"], stroke=PALETTE["muted"], stroke_width=1.5, rx=9, dashed=True, dash_array="5,3"))
    add("labels", text_label(1018, 646, "Symbols & Notation", size=16.0, weight="700", color=PALETTE["ink"], anchor="start"))

    add("nodes", flame_icon(1028, 684, scale=0.85))
    add("labels", text_label(1046, 689, "Learnable", size=13.5, color=PALETTE["ink"], anchor="start"))
    add("nodes", snowflake_icon(1152, 684, r=8.0, color=PALETTE["vis_edge"]))
    add("labels", text_label(1168, 689, "Frozen", size=13.5, color=PALETTE["ink"], anchor="start"))
    add("nodes", stopgrad_icon(1254, 684, size=14.0))
    add("labels", text_label(1270, 689, "Stop-gradient", size=13.5, color=PALETTE["ink"], anchor="start"))
    add("wires", orth_path([(1384, 684), (1430, 684)], color_key="trn", width=1.8, dashed=True, arrow=True))
    add("labels", text_label(1440, 689, "Training-only flow", size=13.5, color=PALETTE["trn_dark"], anchor="start"))

    add("nodes", op_circle(1028, 728, "\u2295", r=10.5, fill=PALETTE["vis_fill"], stroke=PALETTE["vis_edge"], text_color=PALETTE["vis_dark"], font_size=13.5))
    add("labels", text_label(1046, 733, "Residual / DoRA combine", size=13.5, color=PALETTE["ink"], anchor="start"))
    add("nodes", op_circle(1238, 728, "\u2212", r=10.5, fill=PALETTE["txt_fill"], stroke=PALETTE["txt_edge"], text_color=PALETTE["txt_dark"], font_size=14.0))
    add("labels", text_label(1256, 733, "Topic cancellation", size=13.5, color=PALETTE["ink"], anchor="start"))
    add("nodes", op_circle(1414, 728, "\u0394", r=10.5, fill=PALETTE["trn_fill"], stroke=PALETTE["trn_edge"], text_color=PALETTE["trn_dark"], font_size=13.5, sub="\u22a5"))
    add("labels", text_label(1432, 733, "Subspace drift", size=13.5, color=PALETTE["ink"], anchor="start"))

    add("nodes", tensor_cube(1018, 766, size=24, depth=5.0, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"], plain_label="H", font_size=12.5))
    add("labels", text_label(1054, 783, "Human", size=13.5, weight="700", color=PALETTE["h_dark"], anchor="start"))
    add("nodes", tensor_cube(1164, 766, size=24, depth=5.0, front=PALETTE["p_fill"], top=PALETTE["p_top"], side=PALETTE["p_side"], edge=PALETTE["p_edge"], plain_label="P", font_size=12.5))
    add("labels", text_label(1200, 783, "AI Paraphrased", size=13.5, weight="700", color=PALETTE["p_dark"], anchor="start"))
    add("nodes", tensor_cube(1354, 766, size=24, depth=5.0, front=PALETTE["g_fill"], top=PALETTE["g_top"], side=PALETTE["g_side"], edge=PALETTE["g_edge"], plain_label="G", font_size=12.5))
    add("labels", text_label(1390, 783, "AI Independent", size=13.5, weight="700", color=PALETTE["g_dark"], anchor="start"))

    add("nodes", rect_box(1016, 814, 548, 86, fill="#FFFFFF", stroke=PALETTE["rule"], stroke_width=1.2, rx=6))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}} \in \mathbb{R}^{d \times 16}\!:\;\text{SVD Basis}\quad|\quad W_0, B, A, \mathbf{m}\!:\;\text{DoRA Factors}", 1290.0, 840.0, scale=1.42, color=PALETTE["ink"]))
    add("labels", MATH.place(r"\mathbf{e}_i\!:\;\text{Sentence Vec}\quad|\quad T_{ij}\!:\;\text{CRF Matrix}\quad|\quad s_1 \dots s_6\!:\;\text{Spans}", 1290.0, 874.0, scale=1.42, color=PALETTE["ink"]))

    svg = (
        _svg_open(W, H)
        + svg_defs()
        + "".join(layers["zones"])
        + "".join(layers["wires"])
        + "".join(layers["nodes"])
        + "".join(layers["labels"])
        + "</svg>"
    )
    return svg, height_mm


# ---------------------------------------------------------------------------
# DIAGRAM 2: 2-STAGE CONSENSUS SVD & 3D SUBSPACE GEOMETRY (178 x 98 mm -> 1600 x 880)
# ---------------------------------------------------------------------------

def _render_arch_02_svg() -> Tuple[str, float]:
    _ensure_latex_batch()
    W, H = 1600, 880
    height_mm = 98.0
    layers: Dict[str, List[str]] = {"zones": [], "wires": [], "nodes": [], "labels": []}

    def add(layer: str, s: str) -> None:
        if s:
            layers[layer].append(s)

    add("zones", f'<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg"]}"/>')

    # --- TOP PANEL: TWO-STAGE MODULE-ALIGNED CONSENSUS SVD ---
    add("zones", rect_box(16, 16, 1568, 444, fill=PALETTE["txt_panel"], stroke=PALETTE["txt_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(34, 42, "Offline Two-Stage Module-Input-Aligned Consensus SVD", size=17.0, weight="700", color=PALETTE["txt_dark"], anchor="start"))
    add("labels", text_label(1564, 42, "Per Target Linear Module · Forward Pre-Hooks", size=13.5, color=PALETTE["txt_dark"], anchor="end"))

    # Stage 0
    add("zones", rect_box(34, 62, 336, 378, fill="#FFFFFF", stroke=PALETTE["txt_edge"], stroke_width=1.35, rx=8))
    add("labels", text_label(202, 86, "Stage 0: Topic Cancellation & Norm", size=14.5, weight="700", color=PALETTE["txt_dark"]))
    add("nodes", iso_prism(52, 114, 108, 66, dx=6, dy=5, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"]))
    add("labels", text_label(106, 138, "Human", size=13.5, weight="700", color=PALETTE["h_dark"]))
    add("labels", MATH.place(r"h_H\;\text{(Pre-hook)}", 106.0, 160.0, scale=1.35, color=PALETTE["muted"]))

    add("nodes", iso_prism(52, 210, 108, 66, dx=6, dy=5, front=PALETTE["g_fill"], top=PALETTE["g_top"], side=PALETTE["g_side"], edge=PALETTE["g_edge"]))
    add("labels", text_label(106, 234, "AI (P / G)", size=13.5, weight="700", color=PALETTE["g_dark"]))
    add("labels", MATH.place(r"h_{\mathrm{AI}}\;\text{(Same topic)}", 106.0, 256.0, scale=1.32, color=PALETTE["muted"]))

    add("nodes", op_circle(204, 194, "\u2212", r=14.0, fill=PALETTE["txt_fill"], stroke=PALETTE["txt_edge"], text_color=PALETTE["txt_dark"], font_size=18.0))
    add("wires", orth_path([(166, 147), (204, 147), (204, 180)], color_key="txt", width=1.6, arrow=True))
    add("wires", orth_path([(166, 243), (204, 243), (204, 208)], color_key="txt", width=1.6, arrow=True))

    add("nodes", iso_prism(242, 160, 110, 68, dx=6, dy=5, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"]))
    add("labels", MATH.place(r"\Delta h = h_{\mathrm{AI}} - h_H", 297.0, 184.0, scale=1.35, color=PALETTE["txt_dark"]))
    add("labels", text_label(297, 212, "Topic-free", size=12.0, color=PALETTE["muted"]))
    add("wires", orth_path([(218, 194), (240, 194)], color_key="txt", width=1.6, arrow=True))

    add("nodes", iso_prism(52, 304, 296, 114, dx=7, dy=5, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"], rx=5.0))
    add("labels", text_label(200, 326, "Tikhonov Damped Spherical L2", size=13.5, weight="700", color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"\widetilde{\Delta h} = \dfrac{\Delta h}{\sqrt{\|\Delta h\|_2^2 + \tau^2}}", 200.0, 366.0, scale=1.55, color=PALETTE["ink"]))
    add("labels", MATH.place(r"\tau = \max(0.1\,\mathrm{med}\|\Delta h\|_2,\,10^{-6})", 200.0, 402.0, scale=1.22, color=PALETTE["muted"]))
    add("wires", orth_path([(297, 228), (297, 282), (200, 282), (200, 299)], color_key="txt", width=1.6, arrow=True))

    # Stage 1
    add("zones", rect_box(392, 62, 744, 378, fill="#FFFFFF", stroke=PALETTE["txt_edge"], stroke_width=1.35, rx=8))
    add("labels", text_label(764, 86, "Stage 1: Per-Generator SVD (5 Seen LLMs — Equal Vote Weight)", size=14.5, weight="700", color=PALETTE["txt_dark"]))

    gen_rows = [
        ("GPT-6-luna", r"Q_1 \in \mathbb{R}^{d \times 16}"),
        ("Llama-3.3-70B", r"Q_2 \in \mathbb{R}^{d \times 16}"),
        ("DeepSeek-V4.1", r"Q_3 \in \mathbb{R}^{d \times 16}"),
        ("GLM-4-9B", r"Q_4 \in \mathbb{R}^{d \times 16}"),
        ("Phi-4", r"Q_5 \in \mathbb{R}^{d \times 16}"),
    ]
    for g_idx, (g_name, q_expr) in enumerate(gen_rows):
        gy = 110.0 + g_idx * 64.0
        add("wires", orth_path([(348, 365), (378, 365), (378, gy + 22.0), (416, gy + 22.0)], color_key="txt", width=1.5, arrow=True))
        add("nodes", iso_prism(418, gy, 206, 44, dx=6, dy=4, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"], title=g_name, sub=None, title_color=PALETTE["txt_dark"], title_size=13.5, shadow=False))
        add("wires", orth_path([(630, gy + 22.0), (674, gy + 22.0)], color_key="txt", width=1.5, arrow=True))
        add("nodes", trapezoid_prism(676, gy + 22.0, 134, 42, 24, dx=5, dy=4, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"]))
        add("labels", MATH.place(r"\mathrm{SVD}\;(r{=}16)", 743.0, gy + 22.0, scale=1.42, color=PALETTE["fus_dark"]))
        add("wires", orth_path([(815, gy + 22.0), (866, gy + 22.0)], color_key="fus", width=1.5, arrow=True))
        add("nodes", iso_prism(868, gy, 152, 44, dx=6, dy=4, front=PALETTE["ss_fill"], top=PALETTE["ss_top"], side=PALETTE["ss_side"], edge=PALETTE["ss_edge"], shadow=False))
        add("labels", MATH.place(q_expr, 944.0, gy + 22.0, scale=1.5, color=PALETTE["ss_dark"]))
        add("wires", orth_path([(1026, gy + 22.0), (1126, gy + 22.0), (1126, 250), (1166, 250)], color_key="ss", width=1.5, arrow=True))

    # Stage 2
    add("zones", rect_box(1156, 62, 408, 378, fill="#FFFFFF", stroke=PALETTE["fus_edge"], stroke_width=1.45, rx=8))
    add("labels", text_label(1360, 86, "Stage 2: Consensus SVD", size=14.5, weight="700", color=PALETTE["fus_dark"]))

    add(
        "nodes",
        iso_stack(
            1176,
            190,
            106,
            136,
            count=3,
            step_x=6.0,
            step_y=-6.0,
            dx=6.0,
            dy=4.5,
            front=PALETTE["ss_fill"],
            top=PALETTE["ss_top"],
            side=PALETTE["ss_side"],
            edge=PALETTE["ss_edge"],
        ),
    )
    add("labels", MATH.place(r"\mathbf{C} \in \mathbb{R}^{d \times 80}", 1229.0, 258.0, scale=1.58, color=PALETTE["ss_dark"]))
    add("labels", MATH.place(r"\mathbf{C} = \dfrac{1}{\sqrt{5}}\big[Q_1 \mid \dots \mid Q_5\big]", 1255.0, 366.0, scale=1.35, color=PALETTE["ss_dark"]))

    add("nodes", trapezoid_prism(1306, 252, 92, 114, 58, dx=6, dy=5, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"]))
    add("labels", MATH.place(r"\mathrm{Top}\text{-}16", 1352.0, 240.0, scale=1.42, color=PALETTE["fus_dark"]))
    add("labels", text_label(1352, 268, "SVD", size=13.0, weight="700", color=PALETTE["muted"]))
    add("wires", orth_path([(1296, 252), (1304, 252)], color_key="fus", width=1.6, arrow=True))

    add("nodes", iso_prism(1428, 188, 114, 128, dx=8.0, dy=6.0, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"], rx=4.5))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}}", 1485.0, 232.0, scale=2.0, color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^{d \times 16}", 1485.0, 266.0, scale=1.5, color=PALETTE["fus_dark"]))
    add("nodes", snowflake_icon(1485, 298, r=7.0, color=PALETTE["vis_edge"]))
    add("wires", orth_path([(1404, 252), (1426, 252)], color_key="fus", width=1.8, arrow=True))
    add("labels", text_label(1485, 366, "Filters model quirks", size=12.5, weight="700", color=PALETTE["fus_dark"]))

    # --- BOTTOM LEFT: 3D SUBSPACE GEOMETRY ---
    add("zones", rect_box(16, 480, 766, 384, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(34, 508, "3D Subspace Geometry (Unseen 9-LLM Alignment)", size=16.5, weight="700", color=PALETTE["fus_dark"], anchor="start"))

    add("nodes", subspace_plane_3d(cx=276, cy=698, w=320, h=140))
    add("labels", MATH.place(r"\mathrm{span}(Q_{\mathrm{GIPS}})", 416.0, 760.0, scale=1.55, color=PALETTE["fus_dark"], anchor="start"))
    add("labels", text_label(400, 648, "Shared 9-LLM AI Signal", size=13.5, weight="700", color=PALETTE["ss_dark"], anchor="start"))
    add("wires", orth_path([(396, 652), (355, 694)], color_key="ss", width=1.2, dashed=True, arrow=False))
    add("labels", text_label(284, 566, "Orthogonal Model Quirks", size=13.5, weight="700", color=PALETTE["trn_edge"], anchor="start"))
    add("labels", text_label(284, 586, "(Filtered by Consensus SVD)", size=12.5, color=PALETTE["trn_dark"], anchor="start"))

    add("nodes", rect_box(556, 540, 208, 128, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.4, rx=7))
    add("labels", text_label(660, 568, "XLM-R-large", size=14.0, weight="700", color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"D = 1024", 660.0, 592.0, scale=1.42, color=PALETTE["muted"]))
    add("labels", MATH.place(r"r{=}16:\;\Delta\theta = +58.80^\circ", 660.0, 622.0, scale=1.48, color=PALETTE["ss_dark"]))
    add("labels", text_label(660, 648, "Random baseline: 1.56%", size=12.0, color=PALETTE["muted"]))

    add("nodes", rect_box(556, 696, 208, 128, fill="#FFFFFF", stroke=PALETTE["txt_edge"], stroke_width=1.4, rx=7))
    add("labels", text_label(660, 724, "Qwen2.5-3B", size=14.0, weight="700", color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"D = 2048", 660.0, 748.0, scale=1.42, color=PALETTE["muted"]))
    add("labels", MATH.place(r"r{=}16:\;\Delta\theta = +66.07^\circ", 660.0, 778.0, scale=1.48, color=PALETTE["ss_dark"]))
    add("labels", text_label(660, 804, "Random baseline: 0.78%", size=12.0, color=PALETTE["muted"]))

    # --- BOTTOM RIGHT: VERIFIED OOD VARIANCE GAIN CHART ---
    add("zones", rect_box(804, 480, 780, 384, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(822, 508, "Verified Unseen 9-LLM Variance Gain vs. Random Basis", size=16.5, weight="700", color=PALETTE["vis_dark"], anchor="start"))

    ax_x0, ax_x1 = 886.0, 1540.0
    ax_y0, ax_y1 = 560.0, 788.0
    add("wires", f'<line x1="{ax_x0}" y1="{ax_y1}" x2="{ax_x1}" y2="{ax_y1}" stroke="{PALETTE["ink"]}" stroke-width="1.6"/>')
    add("wires", f'<line x1="{ax_x0}" y1="{ax_y0}" x2="{ax_x0}" y2="{ax_y1}" stroke="{PALETTE["ink"]}" stroke-width="1.6"/>')
    for tick_v in (0, 30, 60, 90, 120):
        ty = ax_y1 - (tick_v / 130.0) * (ax_y1 - ax_y0)
        add("wires", f'<line x1="{ax_x0}" y1="{ty:.1f}" x2="{ax_x1}" y2="{ty:.1f}" stroke="{PALETTE["rule"]}" stroke-width="1.0" stroke-dasharray="4,3"/>')
        add("labels", text_label(ax_x0 - 10, ty + 4.5, f"{tick_v}x", size=12.5, color=PALETTE["muted"], anchor="end"))

    add("zones", rect_box(1134, 540, 166, 248, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.4, rx=6, dashed=True, dash_array="4,3"))
    add("labels", text_label(1217, 558, "Selected Rank", size=12.5, weight="700", color=PALETTE["fus_dark"]))

    bar_groups = [
        (r"r = 8", 44.14, r"44.1\times", 119.26, r"119.3\times", 998.0),
        (r"r = 16", 27.67, r"27.7\times", 68.52, r"68.5\times", 1217.0),
        (r"r = 32", 16.86, r"16.9\times", 38.27, r"38.3\times", 1436.0),
    ]
    bw = 46.0
    max_v = 130.0
    for r_expr, v_xlm, e_xlm, v_qwen, e_qwen, gcx in bar_groups:
        h1 = (v_xlm / max_v) * (ax_y1 - ax_y0)
        h2 = (v_qwen / max_v) * (ax_y1 - ax_y0)
        x1 = gcx - bw - 6.0
        x2 = gcx + 6.0
        add("nodes", iso_prism(x1, ax_y1 - h1, bw, h1, dx=6, dy=4.5, front=PALETTE["vis_bar"], top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"], shadow=False, rx=2))
        add("nodes", iso_prism(x2, ax_y1 - h2, bw, h2, dx=6, dy=4.5, front=PALETTE["txt_side"], top=PALETTE["txt_top"], side=PALETTE["txt_edge"], edge=PALETTE["txt_dark"], shadow=False, rx=2))
        add("labels", MATH.place(e_xlm, x1 + bw * 0.5 + 3.0, ax_y1 - h1 - 15.0, scale=1.42, color=PALETTE["vis_dark"]))
        add("labels", MATH.place(e_qwen, x2 + bw * 0.5 + 3.0, ax_y1 - h2 - 15.0, scale=1.42, color=PALETTE["txt_dark"]))
        add("labels", MATH.place(r_expr, gcx + 3.0, ax_y1 + 17.0, scale=1.55, color=PALETTE["ink"]))

    add("nodes", rect_box(886, 824, 18, 14, fill=PALETTE["vis_bar"], stroke=PALETTE["vis_edge"], stroke_width=1.2, rx=2))
    add("labels", text_label(912, 836, "XLM-R-large", size=13.0, color=PALETTE["vis_dark"], anchor="start"))
    add("nodes", rect_box(1062, 824, 18, 14, fill=PALETTE["txt_side"], stroke=PALETTE["txt_dark"], stroke_width=1.2, rx=2))
    add("labels", text_label(1088, 836, "Qwen2.5-3B", size=13.0, color=PALETTE["txt_dark"], anchor="start"))
    add("labels", MATH.place(r"14\times\text{--}119\times\;\text{signal density}", 1558.0, 832.0, scale=1.42, color=PALETTE["muted"], anchor="end"))

    svg = (
        _svg_open(W, H)
        + svg_defs()
        + "".join(layers["zones"])
        + "".join(layers["wires"])
        + "".join(layers["nodes"])
        + "".join(layers["labels"])
        + "</svg>"
    )
    return svg, height_mm


# ---------------------------------------------------------------------------
# DIAGRAM 3: GIPS-DoRA DECOMPOSITION, ANCHORING & RETENTION (178 x 100 mm -> 1600 x 900)
# ---------------------------------------------------------------------------

def _render_arch_03_svg() -> Tuple[str, float]:
    _ensure_latex_batch()
    W, H = 1600, 900
    height_mm = 100.0
    layers: Dict[str, List[str]] = {"zones": [], "wires": [], "nodes": [], "labels": []}

    def add(layer: str, s: str) -> None:
        if s:
            layers[layer].append(s)

    add("zones", f'<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg"]}"/>')

    # --- LEFT PANEL (a): GIPS-DoRA WEIGHT DECOMPOSITION ---
    add("zones", rect_box(16, 16, 792, 868, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.7, rx=9))
    add("nodes", badge_pill(42, 42, "(a)", r=12.5, fill=PALETTE["fus_edge"]))
    add("labels", text_label(64, 47, "GIPS-DoRA Weight Decomposition & Head Adapter", size=16.5, weight="700", color=PALETTE["fus_dark"], anchor="start"))

    add("nodes", iso_prism(38, 286, 72, 168, dx=8, dy=6, front=PALETTE["vis_fill"], top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"]))
    add("labels", MATH.place(r"\mathbf{x}", 74.0, 354.0, scale=2.1, color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^d", 74.0, 392.0, scale=1.55, color=PALETTE["muted"]))

    add("wires", orth_path([(118, 370), (144, 370)], color_key="ink", width=1.8, arrow=False))
    add("wires", '<circle cx="144" cy="370" r="3.5" fill="#1A1A1A"/>')
    add("wires", orth_path([(144, 370), (144, 198), (180, 198)], color_key="vis", width=1.8, arrow=True))
    add("wires", orth_path([(144, 370), (144, 476), (180, 476)], color_key="fus", width=1.8, arrow=True))

    add("nodes", iso_prism(182, 128, 268, 134, dx=8, dy=6, front=PALETTE["vis_fill"], top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"], rx=4))
    add("labels", MATH.place(r"W_0 \in \mathbb{R}^{d \times d}", 316.0, 168.0, scale=1.9, color=PALETTE["vis_dark"]))
    add("labels", text_label(316, 206, "Backbone: Pretrained Linear", size=13.0, color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"W_0 = I\;\text{(Head dora\_proj)}", 316.0, 236.0, scale=1.42, color=PALETTE["fus_dark"]))
    add("nodes", snowflake_icon(428, 150, r=7.5, color=PALETTE["vis_edge"]))

    add("nodes", trapezoid_prism(182, 476, 124, 124, 56, dx=7, dy=5, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"]))
    add("labels", MATH.place(r"A \in \mathbb{R}^{16 \times d}", 244.0, 464.0, scale=1.42, color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"d \to 16", 244.0, 492.0, scale=1.4, color=PALETTE["muted"]))

    add("wires", orth_path([(313, 476), (336, 476)], color_key="fus", width=1.8, arrow=True))
    add("nodes", trapezoid_prism(338, 476, 124, 56, 124, dx=7, dy=5, front=PALETTE["fus_fill"], top=PALETTE["fus_top"], side=PALETTE["fus_side"], edge=PALETTE["fus_edge"]))
    add("labels", MATH.place(r"B \in \mathbb{R}^{d \times 16}", 400.0, 464.0, scale=1.42, color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"16 \to d", 400.0, 492.0, scale=1.4, color=PALETTE["muted"]))
    add("nodes", flame_icon(438, 444, scale=0.72))

    add("nodes", rect_box(182, 566, 286, 60, fill="#FFFFFF", stroke=PALETTE["txt_edge"], stroke_width=1.35, rx=6))
    add("labels", text_label(284, 590, "Anchored to", size=13.5, weight="700", color=PALETTE["txt_dark"], anchor="end"))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}}^\top", 292.0, 586.0, scale=1.55, color=PALETTE["txt_dark"], anchor="start"))
    add("labels", text_label(325, 614, "Hard: frozen  |  Soft: regularized", size=12.0, color=PALETTE["muted"]))
    add("wires", orth_path([(244, 566), (244, 526)], color_key="txt", width=1.6, dashed=True, arrow=True))

    add("nodes", op_circle(500, 340, "+", r=15.0, fill="#FFFFFF", stroke=PALETTE["ink"], text_color=PALETTE["ink"], font_size=20.0))
    add("wires", orth_path([(458, 198), (500, 198), (500, 325)], color_key="vis", width=1.8, arrow=True))
    add("wires", orth_path([(469, 476), (500, 476), (500, 355)], color_key="fus", width=1.8, arrow=True))

    add("nodes", iso_prism(534, 300, 90, 80, dx=6, dy=5, front="#FFFFFF", top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"]))
    add("labels", text_label(579, 322, "Row L2", size=13.0, weight="700", color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"\dfrac{1}{\|\cdot\|_2}", 579.0, 354.0, scale=1.35, color=PALETTE["ink"]))
    add("wires", orth_path([(515, 340), (532, 340)], color_key="ink", width=1.8, arrow=True))

    add("nodes", op_circle(658, 340, "\u2299", r=15.0, fill=PALETTE["fus_fill"], stroke=PALETTE["fus_edge"], text_color=PALETTE["fus_dark"], font_size=18.0))
    add("wires", orth_path([(630, 340), (643, 340)], color_key="ink", width=1.8, arrow=True))

    add("nodes", iso_prism(632, 130, 52, 146, dx=6, dy=5, front=PALETTE["txt_fill"], top=PALETTE["txt_top"], side=PALETTE["txt_side"], edge=PALETTE["txt_edge"]))
    add("labels", MATH.place(r"\mathbf{m}", 658.0, 186.0, scale=2.0, color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^{d \times 1}", 658.0, 224.0, scale=1.32, color=PALETTE["muted"]))
    add("nodes", flame_icon(658, 114, scale=0.72))
    add("wires", orth_path([(658, 276), (658, 325)], color_key="txt", width=1.8, arrow=True))

    add("nodes", iso_prism(706, 256, 76, 168, dx=8, dy=6, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"]))
    add("labels", MATH.place(r"W'\mathbf{x}", 744.0, 324.0, scale=1.85, color=PALETTE["h_dark"]))
    add("labels", MATH.place(r"\mathbb{R}^d", 744.0, 362.0, scale=1.55, color=PALETTE["muted"]))
    add("wires", orth_path([(673, 340), (704, 340)], color_key="ink", width=1.9, arrow=True))

    # Formula & Injection Coverage Box
    add("nodes", rect_box(38, 652, 744, 210, fill="#FFFFFF", stroke=PALETTE["fus_edge"], stroke_width=1.45, rx=8))
    add("labels", text_label(410, 682, "Weight-Decomposed Direction & Magnitude Parameterization", size=14.5, weight="700", color=PALETTE["fus_dark"]))
    add("labels", MATH.place(r"W' = \mathbf{m} \odot \dfrac{W_0 + BA}{\|W_0 + BA\|_2}", 410.0, 734.0, scale=2.05, color=PALETTE["ink"]))
    add("nodes", rect_box(66, 786, 336, 58, fill=PALETTE["vis_panel"], stroke=PALETTE["vis_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(234, 810, "Backbone Last 4 Layers", size=13.5, weight="700", color=PALETTE["vis_dark"]))
    add("labels", text_label(234, 830, "12 modules (XLM-R)  |  16 modules (Qwen)", size=12.0, color=PALETTE["muted"]))
    add("nodes", rect_box(420, 786, 336, 58, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(588, 810, "Head Token Adapter (dora_proj)", size=13.5, weight="700", color=PALETTE["fus_dark"]))
    add("labels", text_label(588, 830, "Identity residual bypass preserves token space", size=12.0, color=PALETTE["muted"]))

    # --- TOP RIGHT PANEL (b): HARD VS. SOFT ANCHORING ---
    add("zones", rect_box(830, 16, 754, 412, fill="#FFFFFF", stroke=PALETTE["ss_edge"], stroke_width=1.7, rx=9))
    add("nodes", badge_pill(856, 42, "(b)", r=12.5, fill=PALETTE["ss_edge"]))
    add("labels", text_label(878, 47, "Hard vs. Soft Subspace Anchoring", size=16.5, weight="700", color=PALETTE["ss_dark"], anchor="start"))

    # Card 1: Hard
    add("zones", rect_box(850, 72, 344, 336, fill=PALETTE["vis_panel"], stroke=PALETTE["vis_edge"], stroke_width=1.5, rx=8))
    add("labels", text_label(1022, 102, "Hard GIPS-DoRA", size=15.5, weight="700", color=PALETTE["vis_dark"]))
    add("nodes", iso_prism(886, 126, 272, 68, dx=6, dy=4.5, front="#FFFFFF", top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"]))
    add("labels", MATH.place(r"A = Q_{\mathrm{GIPS}}^\top\;\text{(Frozen)}", 1022.0, 149.0, scale=1.5, color=PALETTE["vis_dark"]))
    add("labels", text_label(1006, 178, "Train only", size=12.5, color=PALETTE["muted"], anchor="end"))
    add("labels", MATH.place(r"B,\mathbf{m}", 1012.0, 174.0, scale=1.42, color=PALETTE["vis_dark"], anchor="start"))
    add("nodes", snowflake_icon(908, 160, r=7.5, color=PALETTE["vis_edge"]))
    add("nodes", flame_icon(1134, 160, scale=0.72))

    add("nodes", rect_box(876, 224, 292, 40, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(1022, 249, "50% fewer low-rank params", size=13.5, weight="700", color=PALETTE["vis_dark"]))
    add("nodes", rect_box(876, 278, 292, 40, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(1022, 303, "100.0% post-train retention", size=13.5, weight="700", color=PALETTE["vis_dark"]))
    add("nodes", rect_box(876, 332, 292, 40, fill="#FFFFFF", stroke=PALETTE["vis_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(984, 357, "Best 3-Class", size=13.5, weight="700", color=PALETTE["vis_dark"], anchor="end"))
    add("labels", MATH.place(r"\mathrm{ECE} = 0.1014", 992.0, 353.0, scale=1.48, color=PALETTE["vis_dark"], anchor="start"))

    # Card 2: Soft
    add("zones", rect_box(1214, 72, 350, 336, fill=PALETTE["ss_panel"], stroke=PALETTE["ss_edge"], stroke_width=1.5, rx=8))
    add("labels", text_label(1389, 102, "Soft-Anchor GIPS-DoRA", size=15.5, weight="700", color=PALETTE["ss_dark"]))
    add("nodes", iso_prism(1246, 126, 286, 68, dx=6, dy=4.5, front="#FFFFFF", top=PALETTE["ss_top"], side=PALETTE["ss_side"], edge=PALETTE["ss_edge"]))
    add("labels", text_label(1332, 152, "Init", size=13.5, weight="700", color=PALETTE["ss_dark"], anchor="end"))
    add("labels", MATH.place(r"A^{(0)} = Q_{\mathrm{GIPS}}^\top", 1340.0, 148.0, scale=1.52, color=PALETTE["ss_dark"], anchor="start"))
    add("labels", text_label(1389, 178, "Regularized drift penalty", size=12.5, color=PALETTE["muted"]))
    add("nodes", flame_icon(1268, 160, scale=0.72))

    add("zones", rect_box(1246, 214, 286, 102, fill="#FFFFFF", stroke=PALETTE["ss_edge"], stroke_width=1.2, rx=6))
    add("labels", text_label(1344, 237, "Schedule", size=13.0, weight="700", color=PALETTE["ss_dark"], anchor="end"))
    add("labels", MATH.place(r"\lambda(t)", 1350.0, 234.0, scale=1.4, color=PALETTE["ss_dark"], anchor="start"))
    add("labels", text_label(1379, 237, ": Const vs. Cosine", size=13.0, weight="700", color=PALETTE["ss_dark"], anchor="start"))
    add("nodes", '<line x1="1272" y1="298" x2="1508" y2="298" stroke="#64748B" stroke-width="1.5"/>')
    add("nodes", '<line x1="1272" y1="252" x2="1272" y2="298" stroke="#64748B" stroke-width="1.5"/>')
    add("nodes", f'<line x1="1272" y1="262" x2="1504" y2="262" stroke="{PALETTE["vis_edge"]}" stroke-width="2.4" stroke-dasharray="6,3"/>')
    add("nodes", f'<path d="M 1272 262 C 1350 262 1420 294 1504 294" fill="none" stroke="{PALETTE["ss_edge"]}" stroke-width="2.6"/>')
    add("labels", text_label(1445, 255, "Const", size=11.5, weight="700", color=PALETTE["vis_dark"]))
    add("labels", text_label(1465, 286, "Cosine", size=11.5, weight="700", color=PALETTE["ss_dark"]))

    add("nodes", rect_box(1246, 332, 286, 54, fill="#FFFFFF", stroke=PALETTE["ss_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(1389, 353, "Qwen2.5-3B vs. Free DoRA", size=13.0, weight="700", color=PALETTE["ss_dark"]))
    add("labels", MATH.place(r"+0.0097\;(p = 0.0004)", 1344.0, 374.0, scale=1.42, color=PALETTE["trn_edge"]))
    add("labels", text_label(1466, 377, "Unseen F1", size=12.0, weight="700", color=PALETTE["trn_edge"]))

    # --- BOTTOM RIGHT PANEL (c): POST-TRAINING RETENTION AUDIT ---
    add("zones", rect_box(830, 448, 754, 436, fill="#FFFFFF", stroke=PALETTE["trn_edge"], stroke_width=1.7, rx=9))
    add("nodes", badge_pill(856, 474, "(c)", r=12.5, fill=PALETTE["trn_edge"]))
    add("labels", text_label(878, 479, "Post-Training", size=16.5, weight="700", color=PALETTE["trn_dark"], anchor="start"))
    add("labels", MATH.place(r"\mathcal{R}_{\mathrm{GIPS}}\;\text{Audit (29 Checkpoints)}", 990.0, 474.0, scale=1.72, color=PALETTE["trn_dark"], anchor="start"))

    cx0, cx1 = 1044.0, 1528.0
    max_pct = 105.0
    for pct in (0, 25, 50, 75, 100):
        px = cx0 + (pct / max_pct) * (cx1 - cx0)
        add("wires", f'<line x1="{px:.1f}" y1="518" x2="{px:.1f}" y2="808" stroke="{PALETTE["rule"]}" stroke-width="1.1" stroke-dasharray="4,3"/>')
        add("labels", text_label(px, 828, f"{pct}%", size=12.0, color=PALETTE["muted"]))

    ret_rows = [
        ("Hard GIPS-DoRA", None, 100.00, 100.00, 528.0),
        ("Soft", r"\lambda = 0.5", 63.31, 51.10, 586.0),
        ("Soft", r"\lambda = 0.15", 44.36, 47.40, 644.0),
        ("Free LoRA / DoRA", None, 12.33, 6.66, 702.0),
        ("Random Fixed", None, 1.42, 1.06, 760.0),
    ]
    for label_r, lam_expr, val_x, val_q, ry in ret_rows:
        if lam_expr:
            add("labels", text_label(cx0 - 76.0, ry + 22.0, label_r, size=13.5, weight="700", color=PALETTE["ink"], anchor="end"))
            add("labels", MATH.place(lam_expr, cx0 - 12.0, ry + 18.0, scale=1.42, color=PALETTE["muted"], anchor="end"))
        else:
            add("labels", text_label(cx0 - 12.0, ry + 22.0, label_r, size=13.5, weight="700", color=PALETTE["ink"], anchor="end"))
        w_x = max((val_x / max_pct) * (cx1 - cx0), 4.0)
        w_q = max((val_q / max_pct) * (cx1 - cx0), 4.0)
        add("nodes", rect_box(cx0, ry, w_x, 16, fill=PALETTE["vis_bar"], stroke=PALETTE["vis_edge"], stroke_width=1.0, rx=2))
        add("nodes", rect_box(cx0, ry + 20, w_q, 16, fill=PALETTE["txt_side"], stroke=PALETTE["txt_dark"], stroke_width=1.0, rx=2))
        add("labels", text_label(cx0 + w_x + 8.0, ry + 13.0, f"{val_x:.1f}%", size=11.5, weight="700", color=PALETTE["vis_dark"], anchor="start"))
        add("labels", text_label(cx0 + w_q + 8.0, ry + 33.0, f"{val_q:.1f}%", size=11.5, weight="700", color=PALETTE["txt_dark"], anchor="start"))

    add("nodes", rect_box(854, 846, 16, 13, fill=PALETTE["vis_bar"], stroke=PALETTE["vis_edge"], stroke_width=1.0, rx=2))
    add("labels", text_label(878, 858, "XLM-R-large (12 modules)", size=12.5, color=PALETTE["vis_dark"], anchor="start"))
    add("nodes", rect_box(1062, 846, 16, 13, fill=PALETTE["txt_side"], stroke=PALETTE["txt_dark"], stroke_width=1.0, rx=2))
    add("labels", text_label(1086, 858, "Qwen2.5-3B (16 modules)", size=12.5, color=PALETTE["txt_dark"], anchor="start"))
    add("labels", text_label(1564, 858, "Unconstrained LoRA/DoRA loses 88-93%", size=12.5, weight="700", color=PALETTE["trn_edge"], anchor="end"))

    svg = (
        _svg_open(W, H)
        + svg_defs()
        + "".join(layers["zones"])
        + "".join(layers["wires"])
        + "".join(layers["nodes"])
        + "".join(layers["labels"])
        + "</svg>"
    )
    return svg, height_mm


# ---------------------------------------------------------------------------
# DIAGRAM 4: PRE-CHATGPT CORPUS & HYBRID BENCHMARK PIPELINE (178 x 98 mm -> 1600 x 880)
# ---------------------------------------------------------------------------

def _render_arch_04_svg() -> Tuple[str, float]:
    _ensure_latex_batch()
    W, H = 1600, 880
    height_mm = 98.0
    layers: Dict[str, List[str]] = {"zones": [], "wires": [], "nodes": [], "labels": []}

    def add(layer: str, s: str) -> None:
        if s:
            layers[layer].append(s)

    add("zones", f'<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg"]}"/>')

    # --- COLUMN 1: PRE-CHATGPT HUMAN CORPUS CURATION ---
    add("zones", rect_box(16, 16, 354, 686, fill=PALETTE["vis_panel"], stroke=PALETTE["vis_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(193, 44, "1. Pre-ChatGPT Corpus", size=16.5, weight="700", color=PALETTE["vis_dark"]))

    add(
        "nodes",
        iso_stack(
            62,
            88,
            246,
            92,
            count=3,
            step_x=8,
            step_y=-6,
            dx=7,
            dy=5,
            front=PALETTE["vis_fill"],
            top=PALETTE["vis_top"],
            side=PALETTE["vis_side"],
            edge=PALETTE["vis_edge"],
            front_title="507 CS Theses (PDF)",
            front_sub="2007 - 2022 · Pre-ChatGPT",
            title_color=PALETTE["vis_dark"],
            title_size=15.0,
            sub_size=12.5,
        ),
    )
    add("wires", orth_path([(193, 186), (193, 224)], color_key="vis", width=1.8, arrow=True))

    add("nodes", iso_prism(52, 228, 282, 106, dx=7, dy=5, front="#FFFFFF", top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"], title="Layout & Cover Strip", sub="PyMuPDF reading order\n427 clean PDFs (97.9%)", title_color=PALETTE["vis_dark"], title_size=14.5, sub_size=12.5))
    add("wires", orth_path([(193, 340), (193, 378)], color_key="vis", width=1.8, arrow=True))

    add("nodes", trapezoid_prism(44, 446, 298, 122, 78, dx=7, dy=5, front=PALETTE["vis_fill"], top=PALETTE["vis_top"], side=PALETTE["vis_side"], edge=PALETTE["vis_edge"]))
    add("labels", text_label(193, 434, "Quality & Dedup Gate", size=14.0, weight="700", color=PALETTE["vis_dark"]))
    add("labels", MATH.place(r"\text{Drop } {<}48\;\text{tok}\;\cdot\;\mathrm{Jaccard} \ge 0.80", 193.0, 462.0, scale=1.35, color=PALETTE["muted"]))
    add("wires", orth_path([(193, 512), (193, 558)], color_key="vis", width=1.8, arrow=True))

    add("nodes", iso_prism(52, 562, 282, 110, dx=7, dy=5, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"], title="370 CS + 9 OOD Docs", sub="14,799 CS + 624 OOD chunks", title_color=PALETTE["h_dark"], title_size=15.0, sub_size=13.0))

    add("wires", orth_path([(342, 617), (380, 617), (380, 340), (410, 340)], color_key="h", width=1.9, arrow=True, halo=True))

    # --- COLUMN 2: DOCUMENT-DISJOINT SPLITS ---
    add("zones", rect_box(390, 16, 330, 686, fill=PALETTE["ss_panel"], stroke=PALETTE["ss_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(555, 44, "2. Doc-Disjoint Splits", size=16.5, weight="700", color=PALETTE["ss_dark"]))
    add("nodes", rect_box(412, 62, 286, 34, fill="#FFFFFF", stroke=PALETTE["ss_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(555, 84, "SHA-256 doc_id (Before AI)", size=13.0, weight="700", color=PALETTE["ss_dark"]))

    split_specs = [
        ("Train Split", "294 docs | 11,402 pass", 122, PALETTE["h_fill"], PALETTE["h_top"], PALETTE["h_side"], PALETTE["h_edge"], PALETTE["h_dark"]),
        ("Dev Split", "39 docs | 1,729 pass", 262, PALETTE["ss_fill"], PALETTE["ss_top"], PALETTE["ss_side"], PALETTE["ss_edge"], PALETTE["ss_dark"]),
        ("Test Split (Held-Out)", "37 docs | 1,668 pass", 402, PALETTE["vis_fill"], PALETTE["vis_top"], PALETTE["vis_side"], PALETTE["vis_edge"], PALETTE["vis_dark"]),
        ("Non-CS OOD Reserve", "9 docs | 624 chunks", 542, PALETTE["panel_bg"], "#FFFFFF", PALETTE["rule"], PALETTE["muted"], PALETTE["ink"]),
    ]
    for s_title, s_sub, sy, sf, st, ss, se, sd in split_specs:
        add("nodes", iso_prism(412, sy, 282, 108, dx=7, dy=5, front=sf, top=st, side=ss, edge=se, title=s_title, sub=s_sub, title_color=sd, title_size=15.0, sub_size=13.0))

    add("wires", orth_path([(702, 176), (736, 176), (736, 232), (774, 232)], color_key="h", width=1.9, arrow=True, halo=True))
    add("wires", orth_path([(702, 316), (736, 316), (736, 286), (774, 286)], color_key="ss", width=1.9, arrow=True, halo=True))
    add("wires", orth_path([(702, 456), (736, 456), (736, 540), (774, 540)], color_key="trn", width=1.9, arrow=True, halo=True))

    # --- COLUMN 3: 14-LLM COUNTERFACTUALS ---
    add("zones", rect_box(750, 16, 404, 686, fill=PALETTE["txt_panel"], stroke=PALETTE["txt_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(952, 44, "3. 14-LLM Counterfactuals", size=16.5, weight="700", color=PALETTE["txt_dark"]))

    add("nodes", rect_box(770, 62, 364, 62, fill="#FFFFFF", stroke=PALETTE["txt_edge"], stroke_width=1.25, rx=6))
    add("labels", text_label(952, 84, "4 Provenance Tiers (Zero-Leakage)", size=13.5, weight="700", color=PALETTE["txt_dark"]))
    add("labels", MATH.place(r"p_{\mathrm{light}} / p_{\mathrm{med}} / p_{\mathrm{heavy}}\;\mathrm{(P)} \;+\; g_{\mathrm{indep}}\;\mathrm{(G)}", 952.0, 108.0, scale=1.38, color=PALETTE["muted"]))

    add(
        "nodes",
        iso_stack(
            776,
            162,
            344,
            188,
            count=3,
            step_x=7,
            step_y=-6,
            dx=6,
            dy=4.5,
            front=PALETTE["h_top"],
            top=PALETTE["h_top"],
            side=PALETTE["h_side"],
            edge=PALETTE["h_edge"],
        ),
    )
    add("labels", text_label(948, 194, "5 Seen LLMs (Train / Dev Only)", size=14.5, weight="700", color=PALETTE["h_dark"]))
    add("labels", text_label(948, 224, "GPT-6-luna · Llama-3.3-70B", size=13.0, color=PALETTE["ink"]))
    add("labels", text_label(948, 248, "DeepSeek-V4.1 · GLM-4-9B · Phi-4", size=13.0, color=PALETTE["ink"]))
    add("nodes", rect_box(800, 274, 296, 56, fill="#FFFFFF", stroke=PALETTE["h_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(948, 297, "Train 7,716  |  Dev 3,852 CFs", size=13.5, weight="700", color=PALETTE["h_dark"]))
    add("labels", text_label(926, 320, "Builds offline basis", size=12.0, color=PALETTE["muted"], anchor="end"))
    add("labels", MATH.place(r"Q_{\mathrm{GIPS}}", 934.0, 317.0, scale=1.42, color=PALETTE["fus_dark"], anchor="start"))

    add(
        "nodes",
        iso_stack(
            776,
            436,
            344,
            220,
            count=3,
            step_x=7,
            step_y=-6,
            dx=6,
            dy=4.5,
            front=PALETTE["trn_fill"],
            top=PALETTE["trn_top"],
            side=PALETTE["trn_side"],
            edge=PALETTE["trn_edge"],
        ),
    )
    add("labels", text_label(948, 468, "9 Unseen OOD LLMs (Test Only)", size=14.5, weight="700", color=PALETTE["trn_dark"]))
    add("labels", text_label(948, 500, "Gemma-4 · Qwen3.8 · Claude-5.5", size=13.0, color=PALETTE["ink"]))
    add("labels", text_label(948, 524, "Gemini-3.5-FL · Mistral · MiniMax-M3", size=13.0, color=PALETTE["ink"]))
    add("labels", text_label(948, 548, "Laguna-2.1 · Kimi-K2.6 · Nemotron-3", size=13.0, color=PALETTE["ink"]))
    add("nodes", rect_box(800, 576, 296, 56, fill="#FFFFFF", stroke=PALETTE["trn_edge"], stroke_width=1.2, rx=5))
    add("labels", text_label(948, 599, "Test Held-Out: 11,801 CFs", size=13.5, weight="700", color=PALETTE["trn_dark"]))
    add("labels", text_label(948, 620, "Zero train generator overlap", size=12.0, color=PALETTE["muted"]))

    add("wires", orth_path([(1140, 224), (1164, 224), (1164, 152), (1194, 152)], color_key="txt", width=1.9, arrow=True, halo=True))
    add("wires", orth_path([(1140, 520), (1164, 520), (1164, 216), (1194, 216)], color_key="trn", width=1.9, arrow=True, halo=True))

    # --- COLUMN 4: 7-PATTERN HYBRID BENCHMARK ---
    add("zones", rect_box(1176, 16, 408, 686, fill=PALETTE["fus_panel"], stroke=PALETTE["fus_edge"], stroke_width=1.7, rx=9))
    add("labels", text_label(1380, 44, "4. Hybrid Benchmark", size=16.5, weight="700", color=PALETTE["fus_dark"]))

    add("nodes", rect_box(1196, 62, 368, 224, fill="#FFFFFF", stroke=PALETTE["fus_edge"], stroke_width=1.35, rx=8))
    add("labels", text_label(1380, 88, "7 Symmetric Boundary Patterns", size=14.5, weight="700", color=PALETTE["fus_dark"]))
    patterns_grid = [
        (["H", "P"], 1226, 108),
        (["P", "H"], 1390, 108),
        (["H", "G"], 1226, 142),
        (["G", "H"], 1390, 142),
        (["H", "P", "H"], 1214, 176),
        (["H", "G", "H"], 1384, 176),
        (["H", "P", "G", "H"], 1296, 210),
    ]
    c_map = {
        "H": (PALETTE["h_fill"], PALETTE["h_top"], PALETTE["h_side"], PALETTE["h_edge"]),
        "P": (PALETTE["p_fill"], PALETTE["p_top"], PALETTE["p_side"], PALETTE["p_edge"]),
        "G": (PALETTE["g_fill"], PALETTE["g_top"], PALETTE["g_side"], PALETTE["g_edge"]),
    }
    for seq_p, px0, py0 in patterns_grid:
        for k_idx, ch in enumerate(seq_p):
            cf, ct, cs, ce = c_map[ch]
            add("nodes", tensor_cube(px0 + k_idx * 29.0, py0, size=22, depth=4.0, front=cf, top=ct, side=cs, edge=ce, plain_label=ch, font_size=11.0))
        add("labels", text_label(px0 + len(seq_p) * 29.0 + 6.0, py0 + 16.0, "-".join(seq_p), size=12.0, weight="700", color=PALETTE["ink"], anchor="start"))

    add("labels", text_label(1380, 266, "53,976 Total Hybrid Sequences", size=14.0, weight="700", color=PALETTE["fus_dark"]))

    add("nodes", rect_box(1196, 304, 368, 256, fill="#FFFFFF", stroke=PALETTE["fus_edge"], stroke_width=1.35, rx=8))
    add("labels", text_label(1380, 332, "372,545 Labeled Sentences", size=15.0, weight="700", color=PALETTE["fus_dark"]))
    split_bars = [
        ("Train", 146444, 81235, 29483, 35726, 368.0),
        ("Dev", 59462, 26436, 14240, 18786, 434.0),
        ("Test", 166639, 68477, 43087, 55075, 500.0),
    ]
    bar_x0, max_bar_w = 1214.0, 330.0
    max_sent = 166639.0
    for s_name, tot, h_c, p_c, g_c, by in split_bars:
        add("labels", text_label(bar_x0, by - 6.0, f"{s_name}: {tot:,}", size=13.0, weight="700", color=PALETTE["ink"], anchor="start"))
        total_w = (tot / max_sent) * max_bar_w
        w_h = total_w * (h_c / tot)
        w_p = total_w * (p_c / tot)
        w_g = total_w - w_h - w_p
        add("nodes", rect_box(bar_x0, by + 4.0, w_h, 22, fill=PALETTE["h_fill"], stroke=PALETTE["h_edge"], stroke_width=1.1, rx=2))
        add("nodes", rect_box(bar_x0 + w_h, by + 4.0, w_p, 22, fill=PALETTE["p_fill"], stroke=PALETTE["p_edge"], stroke_width=1.1, rx=2))
        add("nodes", rect_box(bar_x0 + w_h + w_p, by + 4.0, w_g, 22, fill=PALETTE["g_fill"], stroke=PALETTE["g_edge"], stroke_width=1.1, rx=2))

    add("nodes", rect_box(1196, 582, 368, 96, fill=PALETTE["trn_fill"], stroke=PALETTE["trn_edge"], stroke_width=1.45, rx=8))
    add("labels", text_label(1380, 616, "Anti-Shortcut Audit", size=14.5, weight="700", color=PALETTE["trn_dark"]))
    add("labels", text_label(1364, 650, "Length-only baseline", size=13.5, weight="700", color=PALETTE["trn_edge"], anchor="end"))
    add("labels", MATH.place(r"\mathrm{F}_1 = 0.2908", 1372.0, 646.0, scale=1.55, color=PALETTE["trn_edge"], anchor="start"))

    # --- BOTTOM GOVERNANCE BAR + MINI LEGEND ---
    add("zones", rect_box(16, 722, 1138, 142, fill=PALETTE["panel_bg"], stroke=PALETTE["vis_edge"], stroke_width=1.5, rx=9))
    add("labels", text_label(34, 752, "Anonymized Data Statement & Release Governance", size=15.5, weight="700", color=PALETTE["vis_dark"], anchor="start"))
    gov_cards = [
        ("1. Provenance", "Pre-ChatGPT VN CS theses (2007-2022)", 34, 344),
        ("2. Privacy & Anonymization", "Covers/PII stripped · SHA-256 doc_id · No raw PDFs", 394, 376),
        ("3. Kaggle Distribution", "23,369 CFs + 53,976 Hyb · 299.7 MB CC-BY-NC-SA-4.0", 786, 350),
    ]
    for g_tit, g_sub, gx, gw in gov_cards:
        add("nodes", rect_box(gx, 770, gw, 76, fill="#FFFFFF", stroke=PALETTE["rule"], stroke_width=1.2, rx=6))
        add("labels", text_label(gx + gw * 0.5, 798, g_tit, size=13.5, weight="700", color=PALETTE["vis_dark"]))
        add("labels", text_label(gx + gw * 0.5, 826, g_sub, size=12.0, color=PALETTE["muted"]))

    add("zones", rect_box(1176, 722, 408, 142, fill=PALETTE["panel_bg"], stroke=PALETTE["muted"], stroke_width=1.5, rx=9, dashed=True, dash_array="5,3"))
    add("labels", text_label(1196, 752, "Class Legend", size=15.0, weight="700", color=PALETTE["ink"], anchor="start"))
    add("nodes", tensor_cube(1198, 774, size=24, depth=5, front=PALETTE["h_fill"], top=PALETTE["h_top"], side=PALETTE["h_side"], edge=PALETTE["h_edge"], plain_label="H", font_size=12.5))
    add("labels", text_label(1232, 792, "Human", size=13.0, weight="700", color=PALETTE["h_dark"], anchor="start"))
    add("nodes", tensor_cube(1312, 774, size=24, depth=5, front=PALETTE["p_fill"], top=PALETTE["p_top"], side=PALETTE["p_side"], edge=PALETTE["p_edge"], plain_label="P", font_size=12.5))
    add("labels", text_label(1346, 792, "Paraphrased", size=13.0, weight="700", color=PALETTE["p_dark"], anchor="start"))
    add("nodes", tensor_cube(1456, 774, size=24, depth=5, front=PALETTE["g_fill"], top=PALETTE["g_top"], side=PALETTE["g_side"], edge=PALETTE["g_edge"], plain_label="G", font_size=12.5))
    add("labels", text_label(1490, 792, "Indep. AI", size=13.0, weight="700", color=PALETTE["g_dark"], anchor="start"))
    add("labels", text_label(1380, 838, "23,369 CFs  |  53,976 Hyb  |  14 LLMs", size=13.0, weight="700", color=PALETTE["ink"]))

    svg = (
        _svg_open(W, H)
        + svg_defs()
        + "".join(layers["zones"])
        + "".join(layers["wires"])
        + "".join(layers["nodes"])
        + "".join(layers["labels"])
        + "</svg>"
    )
    return svg, height_mm


DIAGRAMS: Dict[str, Dict[str, Any]] = {
    "arch_01_overall_gips_dora": {
        "builder": _render_arch_01_svg,
        "required_terms": ["GIPS-DoRA", "dora_proj", "Bi-Sentence", "Viterbi", "SEG", "CRF"],
    },
    "arch_02_gips_2stage_svd": {
        "builder": _render_arch_02_svg,
        "required_terms": ["Consensus SVD", "Tikhonov", "Subspace Geometry", "Variance Gain", "XLM-R-large", "Qwen2.5-3B"],
    },
    "arch_03_dora_anchoring_and_head": {
        "builder": _render_arch_03_svg,
        "required_terms": ["GIPS-DoRA", "dora_proj", "Hard GIPS-DoRA", "Soft-Anchor", "100.0%", "Best 3-Class"],
    },
    "arch_04_data_and_hybrid_pipeline": {
        "builder": _render_arch_04_svg,
        "required_terms": ["507", "370", "Seen LLMs", "Unseen OOD", "53,976", "372,545", "Length-only baseline"],
    },
}


def _wrap_html(svg: str, height_mm: float) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {PAGE_WIDTH_MM}mm {height_mm}mm; margin: 0; }}
  html, body {{
    margin: 0; padding: 0;
    width: {PAGE_WIDTH_MM}mm; height: {height_mm}mm;
    background: #FFFFFF; overflow: hidden;
  }}
  svg {{ display: block; width: {PAGE_WIDTH_MM}mm; height: {height_mm}mm; }}
</style>
</head>
<body>
{svg}
</body>
</html>
"""


def _render_pdf_and_png(browser: Path, stem: str, svg: str, height_mm: float) -> Tuple[Path, Path, Path]:
    ARCH_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ARCH_DIR / "_tmp_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    html_path = tmp_dir / f"{stem}.html"
    raw_pdf = tmp_dir / f"{stem}.raw.pdf"
    out_svg = ARCH_DIR / f"{stem}.svg"
    out_pdf = ARCH_DIR / f"{stem}.pdf"
    out_png = ARCH_DIR / f"{stem}.png"

    out_svg.write_text(svg, encoding="utf-8")
    html_path.write_text(_wrap_html(svg, height_mm), encoding="utf-8")
    url = html_path.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={raw_pdf}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not raw_pdf.is_file() or raw_pdf.stat().st_size == 0:
        cmd[1] = "--headless"
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not raw_pdf.is_file() or raw_pdf.stat().st_size == 0:
        raise RuntimeError(f"Headless browser failed to produce PDF for {stem}: {res.stderr}")

    src_doc = pymupdf.open(str(raw_pdf))
    dst_doc = pymupdf.open()
    w_pt = PAGE_WIDTH_MM * PT_PER_MM
    h_pt = height_mm * PT_PER_MM
    dst_page = dst_doc.new_page(width=w_pt, height=h_pt)
    dst_page.show_pdf_page(pymupdf.Rect(0, 0, w_pt, h_pt), src_doc, 0)
    dst_doc.save(str(out_pdf), garbage=4, deflate=True)
    dst_doc.close()
    src_doc.close()

    check_doc = pymupdf.open(str(out_pdf))
    page = check_doc[0]
    pix = page.get_pixmap(dpi=300, alpha=False)
    pix.save(str(out_png))
    check_doc.close()
    return out_svg, out_pdf, out_png


def verify_pdf(pdf_path: Path, required_terms: List[str]) -> Dict[str, Any]:
    doc = pymupdf.open(str(pdf_path))
    if len(doc) != 1:
        raise AssertionError(f"{pdf_path.name}: expected 1 page, got {len(doc)}")
    page = doc[0]
    rect = page.rect
    width_mm = rect.width / PT_PER_MM
    height_mm = rect.height / PT_PER_MM
    if abs(width_mm - PAGE_WIDTH_MM) > 0.5:
        raise AssertionError(f"{pdf_path.name}: width {width_mm:.2f} mm != {PAGE_WIDTH_MM} mm")

    drawings = page.get_drawings()
    if len(drawings) <= 120:
        raise AssertionError(f"{pdf_path.name}: expected rich 3D vector drawings > 120, got {len(drawings)}")
    images = page.get_images()
    if len(images) != 0:
        raise AssertionError(f"{pdf_path.name}: expected 0 raster images (pure vector), got {len(images)}")

    fonts = page.get_fonts()
    if not fonts:
        raise AssertionError(f"{pdf_path.name}: no vector fonts found")
    for f in fonts:
        extracted = doc.extract_font(f[0])
        if not extracted or not extracted[3]:
            raise AssertionError(f"{pdf_path.name}: unembedded font {f}")

    tdict = page.get_text("dict")
    spans: List[Tuple[str, pymupdf.Rect]] = []
    for blk in tdict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for line in blk.get("lines", []):
            for sp in line.get("spans", []):
                txt = str(sp.get("text", "")).strip()
                if not txt:
                    continue
                r = pymupdf.Rect(sp["bbox"])
                if (
                    r.x0 < rect.x0 - 1.5
                    or r.y0 < rect.y0 - 1.5
                    or r.x1 > rect.x1 + 1.5
                    or r.y1 > rect.y1 + 1.5
                ):
                    raise AssertionError(f"{pdf_path.name}: span {txt!r} bbox {r} outside page {rect}")
                spans.append((txt, r))

    max_overlap = 0.0
    overlaps: List[Tuple[str, str, float]] = []
    for i in range(len(spans)):
        t1, r1 = spans[i]
        for j in range(i + 1, len(spans)):
            t2, r2 = spans[j]
            inter = r1 & r2
            if not inter.is_empty:
                area = inter.width * inter.height
                if area > 0.3:
                    max_overlap = max(max_overlap, area)
                    overlaps.append((t1, t2, round(area, 2)))
    if overlaps:
        raise AssertionError(f"{pdf_path.name}: text span overlap(s) > 0.3 pt^2: {overlaps[:5]}")

    full_text = page.get_text("text")
    missing = [term for term in required_terms if term not in full_text]
    if missing:
        raise AssertionError(f"{pdf_path.name}: missing required terms {missing}")
    font_names = sorted({str(f[3]) for f in fonts})
    doc.close()

    return {
        "file": pdf_path.name,
        "width_mm": round(width_mm, 2),
        "height_mm": round(height_mm, 2),
        "drawings": len(drawings),
        "embedded_fonts": len(fonts),
        "font_names": font_names,
        "text_spans": len(spans),
        "max_overlap_pt2": round(max_overlap, 3),
        "status": "PASS",
    }


def _copy_results_figures() -> None:
    RESULTS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_RESULTS_FIG_DIR.is_dir():
        return
    for item in sorted(SOURCE_RESULTS_FIG_DIR.iterdir()):
        if item.is_file() and item.suffix.lower() in (".pdf", ".png"):
            shutil.copy2(item, RESULTS_FIG_DIR / item.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify 3D CVPR architecture/data diagrams.")
    parser.add_argument("--verify", action="store_true", help="Run PyMuPDF vector, font, bounds, and overlap verification.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing PDFs without rebuilding.")
    args = parser.parse_args()

    results: List[Dict[str, Any]] = []
    if not args.verify_only:
        _ensure_latex_batch()
        browser = _find_browser()
        for stem, spec in DIAGRAMS.items():
            svg, h_mm = spec["builder"]()
            svg_path, pdf_path, png_path = _render_pdf_and_png(browser, stem, svg, h_mm)
            info = verify_pdf(pdf_path, spec["required_terms"]) if args.verify else {"file": pdf_path.name, "status": "BUILT"}
            info["svg"] = svg_path.name
            info["png"] = png_path.name
            results.append(info)
        tmp_dir = ARCH_DIR / "_tmp_build"
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        _copy_results_figures()
    else:
        for stem, spec in DIAGRAMS.items():
            pdf_path = ARCH_DIR / f"{stem}.pdf"
            svg_path = ARCH_DIR / f"{stem}.svg"
            if not svg_path.is_file():
                raise AssertionError(f"Missing SVG source: {svg_path}")
            results.append(verify_pdf(pdf_path, spec["required_terms"]))

    print(json.dumps({"diagrams": results}, indent=2))


if __name__ == "__main__":
    main()
