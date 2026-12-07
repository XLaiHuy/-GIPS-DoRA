#!/usr/bin/env python3
"""Reusable pure-vector 2.5D/3D isometric SVG primitives for CVPR/ACL academic diagrams.

Modeled after the ACD-CLIP++ CVPR visual grammar: crisp vector strokes, 3D
isometric prisms/cubes/stacks, bottleneck trapezoid funnels, transformer layer
groups with adapter bypasses, vector snowflake/flame/stop-grad badges, and
compact probability heatbars — with zero raster filters so Chrome->PDF output
remains 100% vector graphics.
"""

from __future__ import annotations

from html import escape
import math
from typing import List, Optional, Sequence, Tuple

PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#1A1A1A",
    "muted": "#4A5568",
    "rule": "#CBD5E1",
    "shadow": "#DCE3EC",
    "panel_bg": "#F8FAFC",
    # Backbone / Tokens (Cobalt Blue)
    "vis_fill": "#E3F0FB",
    "vis_top": "#F2F8FE",
    "vis_side": "#9AC7EB",
    "vis_bar": "#5CAAD8",
    "vis_panel": "#F4F8FD",
    "vis_edge": "#2B7BBA",
    "vis_dark": "#154360",
    # Offline GIPS / Counterfactuals (Rich Amber Gold)
    "txt_fill": "#FEF3DC",
    "txt_top": "#FFF9EC",
    "txt_side": "#F2C777",
    "txt_panel": "#FFFBF2",
    "txt_edge": "#D98A1A",
    "txt_dark": "#7D4E00",
    # Sentence / Pooling / Soft-Anchor (Emerald Teal)
    "ss_fill": "#D9F3EC",
    "ss_top": "#EEFAF7",
    "ss_side": "#8AD2BE",
    "ss_panel": "#EFFBF7",
    "ss_edge": "#1F8A70",
    "ss_dark": "#0E4D3D",
    # DoRA Adapters / Head / Hybrid (Academic Indigo)
    "fus_fill": "#EFE8FA",
    "fus_top": "#F8F5FD",
    "fus_side": "#C4B0E3",
    "fus_panel": "#FAF8FD",
    "fus_edge": "#6A4C93",
    "fus_dark": "#3C245B",
    # Class H: Human (Forest Green)
    "h_fill": "#C9EED9",
    "h_top": "#E6F9EE",
    "h_side": "#88C9A5",
    "h_edge": "#2E8B57",
    "h_dark": "#1B5E3A",
    # Class P: AI Paraphrased (Warm Gold)
    "p_fill": "#FDE4B8",
    "p_top": "#FFF3DB",
    "p_side": "#EBB96B",
    "p_edge": "#D48216",
    "p_dark": "#7C4A03",
    # Class G: AI Independent (Warm Coral)
    "g_fill": "#FAD4C0",
    "g_top": "#FDECE2",
    "g_side": "#E59876",
    "g_edge": "#C85A32",
    "g_dark": "#7E2F14",
    # Training-Only / Drift / Unseen OOD (Crimson Brick)
    "trn_fill": "#FCEAE8",
    "trn_top": "#FFF5F4",
    "trn_side": "#E8A7A0",
    "trn_panel": "#FFF8F7",
    "trn_edge": "#B83A2D",
    "trn_dark": "#7A1F16",
}

FONT_SANS = "'Segoe UI', Arial, sans-serif"
FONT_SERIF = "'Times New Roman', Georgia, serif"


def svg_defs() -> str:
    """Return SVG <defs> containing crisp arrowheads and CVPR typography styles."""
    arrow_colors = {
        "ink": PALETTE["ink"],
        "vis": PALETTE["vis_edge"],
        "txt": PALETTE["txt_edge"],
        "ss": PALETTE["ss_edge"],
        "fus": PALETTE["fus_edge"],
        "trn": PALETTE["trn_edge"],
        "h": PALETTE["h_edge"],
        "g": PALETTE["g_edge"],
        "muted": PALETTE["muted"],
    }
    markers = [
        "<style>"
        ".hdr { font-family: 'Segoe UI', Arial, sans-serif; font-weight: 700; letter-spacing: -0.15px; }"
        ".sub { font-family: 'Segoe UI', Arial, sans-serif; font-weight: 600; }"
        ".lbl { font-family: 'Segoe UI', Arial, sans-serif; font-weight: 400; }"
        "</style>"
    ]
    for name, color in arrow_colors.items():
        markers.append(
            f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.6" refY="5" '
            f'markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">'
            f'<path d="M 0.5 1.2 L 9.4 5 L 0.5 8.8 z" fill="{color}"/>'
            f"</marker>"
        )
    return "<defs>" + "".join(markers) + "</defs>"


def rect_box(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = "#FFFFFF",
    stroke: str = PALETTE["ink"],
    stroke_width: float = 1.5,
    rx: float = 7.0,
    dashed: bool = False,
    dash_array: str = "6,4",
) -> str:
    """Render a rounded or crisp rectangle."""
    dash_attr = f' stroke-dasharray="{dash_array}"' if dashed else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{stroke_width:.2f}"{dash_attr}/>'
    )


def text_label(
    x: float,
    y: float,
    content: str,
    size: float = 16.0,
    weight: str = "400",
    color: str = PALETTE["ink"],
    anchor: str = "middle",
    family: str = FONT_SANS,
    italic: bool = False,
    rotate: Optional[float] = None,
) -> str:
    """Render single-line or vertically centered multi-line plain SVG text."""
    style = ' font-style="italic"' if italic else ""
    trans = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    lines = content.split("\n")
    if len(lines) == 1:
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size:.1f}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{style}{trans}>'
            f"{escape(content)}</text>"
        )
    line_h = size * 1.45
    start_y = y - (len(lines) - 1) * line_h * 0.5
    spans = []
    for idx, line in enumerate(lines):
        dy = "0" if idx == 0 else f"{line_h:.1f}"
        spans.append(f'<tspan x="{x:.1f}" dy="{dy}">{escape(line)}</tspan>')
    return (
        f'<text x="{x:.1f}" y="{start_y:.1f}" font-family="{family}" font-size="{size:.1f}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{style}{trans}>'
        f'{"".join(spans)}</text>'
    )


def math_text(
    x: float,
    y: float,
    parts: Sequence[Tuple[str, str]],
    size: float = 16.5,
    anchor: str = "middle",
    color: str = PALETTE["ink"],
    weight: str = "400",
) -> str:
    """Render mixed Serif math expression with explicit dx separation on scripts."""
    tspans: List[str] = []
    sub_size = f"{size * 0.68:.1f}"
    for text, kind in parts:
        esc = escape(text)
        if kind == "var":
            tspans.append(f'<tspan font-style="italic">{esc}</tspan>')
        elif kind == "txt":
            tspans.append(f'<tspan font-style="normal" dx="0.6">{esc}</tspan>')
        elif kind == "sub":
            tspans.append(
                f'<tspan baseline-shift="sub" dx="1.0" font-size="{sub_size}" font-style="normal">{esc}</tspan>'
            )
        elif kind == "isub":
            tspans.append(
                f'<tspan baseline-shift="sub" dx="1.0" font-size="{sub_size}" font-style="italic">{esc}</tspan>'
            )
        elif kind == "sup":
            tspans.append(
                f'<tspan baseline-shift="super" dx="1.0" font-size="{sub_size}" font-style="normal">{esc}</tspan>'
            )
        elif kind == "isup":
            tspans.append(
                f'<tspan baseline-shift="super" dx="1.0" font-size="{sub_size}" font-style="italic">{esc}</tspan>'
            )
        else:
            tspans.append(esc)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT_SERIF}" '
        f'font-size="{size:.1f}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{"".join(tspans)}</text>'
    )


def orth_path(
    points: Sequence[Tuple[float, float]],
    color_key: str = "ink",
    stroke: Optional[str] = None,
    width: float = 1.8,
    dashed: bool = False,
    arrow: bool = True,
    radius: float = 5.0,
    halo: bool = False,
    dash_array: str = "6,4",
) -> str:
    """Draw a rounded orthogonal path with optional white bridge halo."""
    if len(points) < 2:
        return ""
    stroke_color = stroke or PALETTE.get(f"{color_key}_edge" if color_key in ("vis", "txt", "ss", "fus", "trn", "h", "g") else color_key, PALETTE["ink"])
    d_parts = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
    for idx in range(1, len(points) - 1):
        p_prev = points[idx - 1]
        p_curr = points[idx]
        p_next = points[idx + 1]
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        len1 = math.hypot(v1x, v1y)
        len2 = math.hypot(v2x, v2y)
        if len1 < 1e-3 or len2 < 1e-3:
            continue
        r = min(radius, len1 * 0.45, len2 * 0.45)
        b_x = p_curr[0] - r * (v1x / len1)
        b_y = p_curr[1] - r * (v1y / len1)
        a_x = p_curr[0] + r * (v2x / len2)
        a_y = p_curr[1] + r * (v2y / len2)
        d_parts.append(f"L {b_x:.1f} {b_y:.1f}")
        d_parts.append(f"Q {p_curr[0]:.1f} {p_curr[1]:.1f} {a_x:.1f} {a_y:.1f}")
    d_parts.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")
    d = " ".join(d_parts)
    dash_attr = f' stroke-dasharray="{dash_array}"' if dashed else ""
    marker_attr = f' marker-end="url(#arr-{color_key})"' if arrow else ""
    out: List[str] = []
    if halo:
        out.append(
            f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="{width + 3.6:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
    out.append(
        f'<path d="{d}" fill="none" stroke="{stroke_color}" stroke-width="{width:.2f}" '
        f'stroke-linejoin="round"{dash_attr}{marker_attr}/>'
    )
    return "".join(out)


def snowflake_icon(cx: float, cy: float, r: float = 8.5, color: str = PALETTE["vis_edge"]) -> str:
    """Crisp vector snowflake icon (Frozen weights)."""
    parts: List[str] = []
    for deg in (0, 60, 120):
        rad = math.radians(deg)
        dx, dy = r * math.cos(rad), r * math.sin(rad)
        parts.append(
            f'<line x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" '
            f'stroke="{color}" stroke-width="1.7" stroke-linecap="round"/>'
        )
        for sign in (-1, 1):
            ex, ey = cx + sign * dx, cy + sign * dy
            bx, by = cx + sign * 0.56 * dx, cy + sign * 0.56 * dy
            px, py = -0.26 * dy, 0.26 * dx
            parts.append(
                f'<path d="M {bx + px:.1f} {by + py:.1f} L {ex:.1f} {ey:.1f} '
                f'L {bx - px:.1f} {by - py:.1f}" fill="none" stroke="{color}" '
                f'stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>'
            )
    return "".join(parts)


def flame_icon(cx: float, cy: float, scale: float = 1.0) -> str:
    """Crisp vector flame icon (Learnable parameters)."""
    outer = (
        f"M {cx:.1f} {cy - 9 * scale:.1f} "
        f"C {cx + 4.5 * scale:.1f} {cy - 4.5 * scale:.1f} "
        f"{cx + 7.2 * scale:.1f} {cy - 0.5 * scale:.1f} "
        f"{cx + 5.8 * scale:.1f} {cy + 4.5 * scale:.1f} "
        f"C {cx + 4.6 * scale:.1f} {cy + 8.5 * scale:.1f} "
        f"{cx - 4.6 * scale:.1f} {cy + 8.5 * scale:.1f} "
        f"{cx - 5.8 * scale:.1f} {cy + 4.5 * scale:.1f} "
        f"C {cx - 7.0 * scale:.1f} {cy - 0.2 * scale:.1f} "
        f"{cx - 3.6 * scale:.1f} {cy - 3.5 * scale:.1f} "
        f"{cx - 2.0 * scale:.1f} {cy - 6.0 * scale:.1f} "
        f"C {cx - 1.5 * scale:.1f} {cy - 3.5 * scale:.1f} "
        f"{cx - 0.5 * scale:.1f} {cy - 6.5 * scale:.1f} "
        f"{cx:.1f} {cy - 9 * scale:.1f} Z"
    )
    inner = (
        f"M {cx:.1f} {cy - 2.0 * scale:.1f} "
        f"C {cx + 2.8 * scale:.1f} {cy + 1.0 * scale:.1f} "
        f"{cx + 3.0 * scale:.1f} {cy + 5.6 * scale:.1f} "
        f"{cx:.1f} {cy + 6.4 * scale:.1f} "
        f"C {cx - 3.0 * scale:.1f} {cy + 5.6 * scale:.1f} "
        f"{cx - 2.8 * scale:.1f} {cy + 1.0 * scale:.1f} "
        f"{cx:.1f} {cy - 2.0 * scale:.1f} Z"
    )
    return (
        f'<path d="{outer}" fill="#E65100" stroke="#9A3412" stroke-width="0.95"/>'
        f'<path d="{inner}" fill="#FFD54F"/>'
    )


def stopgrad_icon(cx: float, cy: float, size: float = 15.0) -> str:
    """Vector stop-gradient badge (crimson ring with stop bar)."""
    r = size * 0.5
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{PALETTE["trn_fill"]}" '
        f'stroke="{PALETTE["trn_edge"]}" stroke-width="1.5"/>'
        f'<rect x="{cx - r * 0.42:.1f}" y="{cy - r * 0.42:.1f}" '
        f'width="{r * 0.84:.1f}" height="{r * 0.84:.1f}" rx="1.2" fill="{PALETTE["trn_edge"]}"/>'
    )


def adapter_bowtie_icon(cx: float, cy: float, w: float = 15.0, h: float = 13.0) -> str:
    """Small low-rank hourglass adapter glyph."""
    hw = w * 0.5
    nw = w * 0.24
    top_y = cy - h * 0.5
    bot_y = cy + h * 0.5
    return (
        f'<path d="M {cx - hw:.1f} {top_y:.1f} H {cx + hw:.1f} L {cx + nw:.1f} {cy - 1.1:.1f} '
        f'H {cx - nw:.1f} Z" fill="{PALETTE["fus_side"]}" stroke="{PALETTE["fus_edge"]}" stroke-width="1.15"/>'
        f'<path d="M {cx - nw:.1f} {cy + 1.1:.1f} H {cx + nw:.1f} L {cx + hw:.1f} {bot_y:.1f} '
        f'H {cx - hw:.1f} Z" fill="{PALETTE["fus_side"]}" stroke="{PALETTE["fus_edge"]}" stroke-width="1.15"/>'
    )


def badge_pill(
    cx: float,
    cy: float,
    label: str,
    r: float = 12.0,
    fill: str = PALETTE["fus_edge"],
    text_color: str = "#FFFFFF",
    size: float = 14.0,
) -> str:
    """Section badge (e.g., (a), (b), (c))."""
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"/>'
        + text_label(cx, cy + size * 0.34, label, size=size, weight="700", color=text_color)
    )


def op_circle(
    cx: float,
    cy: float,
    symbol: str,
    r: float = 13.0,
    fill: str = "#FFFFFF",
    stroke: str = PALETTE["ink"],
    text_color: str = PALETTE["ink"],
    font_size: float = 17.0,
    family: str = FONT_SERIF,
    weight: str = "700",
    sub: Optional[str] = None,
) -> str:
    """Circular math operator node."""
    circle = (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.65"/>'
    )
    if sub:
        sub_sz = font_size * 0.65
        lbl = (
            f'<text x="{cx:.1f}" y="{cy + font_size * 0.28:.1f}" font-family="{FONT_SERIF}" '
            f'font-size="{font_size:.1f}" font-weight="{weight}" fill="{text_color}" text-anchor="middle">'
            f'<tspan>{escape(symbol)}</tspan>'
            f'<tspan dx="0.8" font-size="{sub_sz:.1f}" dy="2.2">{escape(sub)}</tspan></text>'
        )
    else:
        lbl = text_label(cx, cy + font_size * 0.33, symbol, size=font_size, weight=weight, color=text_color, family=family)
    return circle + lbl


def tensor_cube(
    x: float,
    y: float,
    size: float = 26.0,
    depth: float = 6.5,
    front: str = PALETTE["h_fill"],
    top: str = PALETTE["h_top"],
    side: str = PALETTE["h_side"],
    edge: str = PALETTE["h_edge"],
    parts: Optional[Sequence[Tuple[str, str]]] = None,
    plain_label: Optional[str] = None,
    font_size: float = 13.5,
    text_color: str = PALETTE["ink"],
) -> str:
    """Isometric 3D tensor/token cube with optional math or plain label."""
    p_front = (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{size:.1f}" height="{size:.1f}" '
        f'fill="{front}" stroke="{edge}" stroke-width="1.35"/>'
    )
    p_top = (
        f'<path d="M {x:.1f} {y:.1f} l {depth:.1f} {-depth:.1f} h {size:.1f} '
        f'l {-depth:.1f} {depth:.1f} Z" fill="{top}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>'
    )
    p_side = (
        f'<path d="M {x + size:.1f} {y:.1f} l {depth:.1f} {-depth:.1f} v {size:.1f} '
        f'l {-depth:.1f} {depth:.1f} Z" fill="{side}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>'
    )
    lbl = ""
    if parts:
        lbl = math_text(x + size * 0.5, y + size * 0.68, parts, size=font_size, color=text_color, weight="700")
    elif plain_label:
        lbl = text_label(x + size * 0.5, y + size * 0.67, plain_label, size=font_size, weight="700", color=text_color)
    return p_front + p_top + p_side + lbl


def iso_prism(
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float = 9.0,
    dy: float = 7.0,
    front: str = PALETTE["vis_fill"],
    top: str = PALETTE["vis_top"],
    side: str = PALETTE["vis_side"],
    edge: str = PALETTE["vis_edge"],
    title: Optional[str] = None,
    sub: Optional[str] = None,
    title_color: str = PALETTE["vis_dark"],
    sub_color: str = PALETTE["muted"],
    title_size: float = 15.0,
    sub_size: float = 12.5,
    shadow: bool = True,
    rx: float = 2.5,
) -> str:
    """Pure-vector 3D isometric rectangular prism with top & side faces and flat drop shadow."""
    out: List[str] = []
    if shadow:
        sx, sy = 4.0, 5.0
        out.append(
            f'<polygon points="{x + sx:.1f},{y + sy:.1f} {x + dx + sx:.1f},{y - dy + sy:.1f} '
            f'{x + w + dx + sx:.1f},{y - dy + sy:.1f} {x + w + dx + sx:.1f},{y + h - dy + sy:.1f} '
            f'{x + w + sx:.1f},{y + h + sy:.1f} {x + sx:.1f},{y + h + sy:.1f}" '
            f'fill="{PALETTE["shadow"]}"/>'
        )
    # Top face
    out.append(
        f'<path d="M {x:.1f} {y:.1f} l {dx:.1f} {-dy:.1f} h {w:.1f} '
        f'l {-dx:.1f} {dy:.1f} Z" fill="{top}" stroke="{edge}" stroke-width="1.3" stroke-linejoin="round"/>'
    )
    # Right side face
    out.append(
        f'<path d="M {x + w:.1f} {y:.1f} l {dx:.1f} {-dy:.1f} v {h:.1f} '
        f'l {-dx:.1f} {dy:.1f} Z" fill="{side}" stroke="{edge}" stroke-width="1.3" stroke-linejoin="round"/>'
    )
    # Front face
    out.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
        f'fill="{front}" stroke="{edge}" stroke-width="1.5"/>'
    )
    cx = x + w * 0.5
    if title and sub:
        out.append(text_label(cx, y + h * 0.43, title, size=title_size, weight="700", color=title_color))
        out.append(text_label(cx, y + h * 0.74, sub, size=sub_size, weight="400", color=sub_color))
    elif title:
        out.append(text_label(cx, y + h * 0.56, title, size=title_size, weight="700", color=title_color))
    return "".join(out)


def iso_stack(
    x: float,
    y: float,
    w: float,
    h: float,
    count: int = 3,
    step_x: float = 7.0,
    step_y: float = -6.0,
    dx: float = 6.0,
    dy: float = 5.0,
    front: str = PALETTE["vis_fill"],
    top: str = PALETTE["vis_top"],
    side: str = PALETTE["vis_side"],
    edge: str = PALETTE["vis_edge"],
    front_title: Optional[str] = None,
    front_sub: Optional[str] = None,
    title_color: str = PALETTE["vis_dark"],
    sub_color: str = PALETTE["muted"],
    title_size: float = 14.0,
    sub_size: float = 12.0,
) -> str:
    """Draw a back-to-front stack of 3D isometric slabs (for frozen layers, PDFs, LLM ensembles)."""
    out: List[str] = []
    for i in range(count - 1, -1, -1):
        ox = x + i * step_x
        oy = y + i * step_y
        is_front = i == 0
        out.append(
            iso_prism(
                ox,
                oy,
                w,
                h,
                dx=dx,
                dy=dy,
                front=front if is_front else PALETTE["panel_bg"],
                top=top,
                side=side,
                edge=edge,
                title=front_title if is_front else None,
                sub=front_sub if is_front else None,
                title_color=title_color,
                sub_color=sub_color,
                title_size=title_size,
                sub_size=sub_size,
                shadow=(i == count - 1),
            )
        )
    return "".join(out)


def trapezoid_prism(
    x: float,
    cy: float,
    w: float,
    h_left: float,
    h_right: float,
    dx: float = 7.0,
    dy: float = 5.5,
    front: str = PALETTE["fus_fill"],
    top: str = PALETTE["fus_top"],
    side: str = PALETTE["fus_side"],
    edge: str = PALETTE["fus_edge"],
    title: Optional[str] = None,
    sub: Optional[str] = None,
    title_color: str = PALETTE["fus_dark"],
    sub_color: str = PALETTE["muted"],
    title_size: float = 14.0,
    sub_size: float = 11.5,
) -> str:
    """3D extruded trapezoid prism for bottleneck projections (d->16, 16->d) and SVD compression."""
    y_lt, y_lb = cy - h_left * 0.5, cy + h_left * 0.5
    y_rt, y_rb = cy - h_right * 0.5, cy + h_right * 0.5
    # Top angled face
    p_top = (
        f'<polygon points="{x:.1f},{y_lt:.1f} {x + dx:.1f},{y_lt - dy:.1f} '
        f'{x + w + dx:.1f},{y_rt - dy:.1f} {x + w:.1f},{y_rt:.1f}" '
        f'fill="{top}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>'
    )
    # Right side face
    p_side = (
        f'<polygon points="{x + w:.1f},{y_rt:.1f} {x + w + dx:.1f},{y_rt - dy:.1f} '
        f'{x + w + dx:.1f},{y_rb - dy:.1f} {x + w:.1f},{y_rb:.1f}" '
        f'fill="{side}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>'
    )
    # Front trapezoid
    p_front = (
        f'<polygon points="{x:.1f},{y_lt:.1f} {x + w:.1f},{y_rt:.1f} '
        f'{x + w:.1f},{y_rb:.1f} {x:.1f},{y_lb:.1f}" '
        f'fill="{front}" stroke="{edge}" stroke-width="1.45" stroke-linejoin="round"/>'
    )
    lbl = ""
    cx = x + w * 0.5
    if title and sub:
        lbl = text_label(cx, cy - 3.5, title, size=title_size, weight="700", color=title_color) + text_label(
            cx, cy + 13.5, sub, size=sub_size, weight="400", color=sub_color
        )
    elif title:
        lbl = text_label(cx, cy + 5.0, title, size=title_size, weight="700", color=title_color)
    return p_top + p_side + p_front + lbl


def vertical_layer_group_3d(
    x: float,
    y: float,
    w: float,
    h: float,
    group_title: str,
    bar_label: str,
    fill: str,
    bar_fill: str,
    bar_top: str,
    bar_side: str,
    edge: str,
    dark_text: str,
    adapter_label: str,
    mixer_x: Optional[float] = None,
    mixer_y: Optional[float] = None,
    show_bowtie: bool = True,
) -> str:
    """Draw a dashed Transformer layer group with 3D vertical layer bars + GIPS-DoRA bypass + mixer circle."""
    out: List[str] = []
    out.append(rect_box(x, y, w, h, fill=fill, stroke=edge, stroke_width=1.4, rx=6, dashed=True, dash_array="5,3"))
    if group_title:
        out.append(text_label(x + w * 0.5, y + 17.5, group_title, size=13.5, weight="700", color=dark_text))

    bar_w = 22.0
    bar_h = h - 35.0
    bar_y = y + 26.0
    bar1_x = x + w * 0.25 - bar_w * 0.5
    bar2_x = x + w * 0.72 - bar_w * 0.5
    for bx in (bar1_x, bar2_x):
        out.append(
            iso_prism(
                bx,
                bar_y,
                bar_w,
                bar_h,
                dx=4.5,
                dy=3.8,
                front=bar_fill,
                top=bar_top,
                side=bar_side,
                edge=dark_text,
                shadow=False,
                rx=2.0,
            )
        )
        out.append(
            text_label(
                bx + bar_w * 0.5 + 4.0,
                bar_y + bar_h * 0.5,
                bar_label,
                size=10.5,
                weight="700",
                color="#FFFFFF",
                rotate=-90,
            )
        )
    mid_x = x + w * 0.50
    mid_y = bar_y + bar_h * 0.5
    for dy in (-7, 0, 7):
        out.append(f'<circle cx="{mid_x:.1f}" cy="{mid_y + dy:.1f}" r="1.7" fill="{dark_text}"/>')

    # Adapter pill underneath group (3D slab style)
    ad_w = max(w + 10.0, 96.0)
    ad_h = 26.0
    ad_x = x + (w - ad_w) * 0.5
    ad_y = y + h + 16.0
    out.append(
        iso_prism(
            ad_x,
            ad_y,
            ad_w,
            ad_h,
            dx=4.5,
            dy=3.5,
            front=PALETTE["fus_fill"],
            top=PALETTE["fus_top"],
            side=PALETTE["fus_side"],
            edge=PALETTE["fus_edge"],
            shadow=False,
            rx=4.5,
        )
    )
    out.append(flame_icon(ad_x + 12.0, ad_y + 13.0, scale=0.72))
    if show_bowtie:
        out.append(adapter_bowtie_icon(ad_x + ad_w - 13.0, ad_y + 13.0, w=11.0, h=10.0))
        out.append(text_label(ad_x + ad_w * 0.5, ad_y + 17.5, adapter_label, size=12.0, weight="700", color=PALETTE["fus_dark"]))
    else:
        out.append(text_label(ad_x + ad_w * 0.5 + 7.0, ad_y + 17.5, adapter_label, size=12.0, weight="700", color=PALETTE["fus_dark"]))

    # Wires
    tap_x = x + w * 0.5
    out.append(orth_path([(tap_x, y + h), (tap_x, ad_y - 3.5)], color_key="fus", width=1.5, arrow=True, radius=3))
    if mixer_x is not None and mixer_y is not None:
        out.append(
            orth_path(
                [(ad_x + ad_w + 4.5, ad_y + ad_h * 0.5), (mixer_x, ad_y + ad_h * 0.5), (mixer_x, mixer_y + 12.5)],
                color_key="fus",
                width=1.5,
                arrow=True,
                radius=4,
            )
        )
        out.append(orth_path([(x + w, y + h * 0.52), (mixer_x - 12.5, mixer_y)], color_key="ink", width=1.7, arrow=True))
        out.append(
            op_circle(
                mixer_x,
                mixer_y,
                "\u2295",
                r=12.0,
                fill=PALETTE["vis_fill"],
                stroke=PALETTE["vis_edge"],
                text_color=PALETTE["vis_dark"],
                font_size=15.0,
            )
        )
    return "".join(out)


def subspace_plane_3d(cx: float, cy: float, w: float = 280.0, h: float = 120.0) -> str:
    """Isometric 3D subspace plane span(Q_GIPS) illustrating shared OOD alignment vs. drift."""
    p_bl = (cx - w * 0.50, cy + h * 0.25)
    p_br = (cx + w * 0.22, cy + h * 0.48)
    p_tr = (cx + w * 0.54, cy - h * 0.14)
    p_tl = (cx - w * 0.18, cy - h * 0.37)

    out: List[str] = []
    # Subtle drop plate
    out.append(
        f'<polygon points="{p_bl[0]+4:.1f},{p_bl[1]+8:.1f} {p_br[0]+4:.1f},{p_br[1]+8:.1f} '
        f'{p_tr[0]+4:.1f},{p_tr[1]+8:.1f} {p_tl[0]+4:.1f},{p_tl[1]+8:.1f}" '
        f'fill="{PALETTE["shadow"]}"/>'
    )
    # Main translucent-look surface
    out.append(
        f'<polygon points="{p_bl[0]:.1f},{p_bl[1]:.1f} {p_br[0]:.1f},{p_br[1]:.1f} '
        f'{p_tr[0]:.1f},{p_tr[1]:.1f} {p_tl[0]:.1f},{p_tl[1]:.1f}" '
        f'fill="{PALETTE["fus_fill"]}" stroke="{PALETTE["fus_edge"]}" stroke-width="1.8" stroke-linejoin="round"/>'
    )
    # Perspective gridlines on plane
    for frac in (0.25, 0.5, 0.75):
        x1 = p_bl[0] + frac * (p_br[0] - p_bl[0])
        y1 = p_bl[1] + frac * (p_br[1] - p_bl[1])
        x2 = p_tl[0] + frac * (p_tr[0] - p_tl[0])
        y2 = p_tl[1] + frac * (p_tr[1] - p_tl[1])
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{PALETTE["fus_side"]}" stroke-width="1.0" stroke-dasharray="4,3"/>')

        u1 = p_bl[0] + frac * (p_tl[0] - p_bl[0])
        v1 = p_bl[1] + frac * (p_tl[1] - p_bl[1])
        u2 = p_br[0] + frac * (p_tr[0] - p_br[0])
        v2 = p_br[1] + frac * (p_tr[1] - p_br[1])
        out.append(f'<line x1="{u1:.1f}" y1="{v1:.1f}" x2="{u2:.1f}" y2="{v2:.1f}" stroke="{PALETTE["fus_side"]}" stroke-width="1.0" stroke-dasharray="4,3"/>')

    # Origin dot in the plane
    ox, oy = cx - 22.0, cy + 16.0
    out.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4.0" fill="{PALETTE["fus_dark"]}"/>')

    # Orthonormal axes inside span(Q_GIPS)
    out.append(orth_path([(ox, oy), (ox + 108.0, oy + 26.0)], color_key="fus", width=2.2, arrow=True))
    out.append(orth_path([(ox, oy), (ox + 48.0, oy - 48.0)], color_key="fus", width=2.2, arrow=True))

    # Seen/Unseen shared provenance vector closely aligned to plane (Teal)
    out.append(orth_path([(ox, oy), (ox + 95.0, oy - 16.0)], color_key="ss", width=2.6, arrow=True))

    # Drifting / orthogonal quirk vector rising steep out of the plane (Crimson dashed)
    out.append(orth_path([(ox, oy), (ox - 24.0, oy - 96.0)], color_key="trn", width=2.4, dashed=True, arrow=True))
    # Dotted projection drop showing residual perpendicular component
    out.append(f'<line x1="{ox - 24.0:.1f}" y1="{oy - 96.0:.1f}" x2="{ox - 24.0:.1f}" y2="{oy - 6.0:.1f}" stroke="{PALETTE["trn_edge"]}" stroke-width="1.3" stroke-dasharray="3,3"/>')
    return "".join(out)


def prob_heatbar_row(
    x: float,
    y: float,
    tag: str,
    probs: Sequence[float],
    tag_fill: str,
    tag_edge: str,
    rgb: Tuple[int, int, int],
    cell_w: float = 28.0,
    cell_h: float = 16.0,
    gap: float = 4.0,
) -> str:
    """ACD-CLIP++-style probability bar strip for a single class row across sentence positions."""
    out: List[str] = []
    out.append(rect_box(x, y, 22.0, cell_h, fill=tag_fill, stroke=tag_edge, stroke_width=1.2, rx=2.5))
    out.append(text_label(x + 11.0, y + cell_h * 0.77, tag, size=11.5, weight="700", color=PALETTE["ink"]))
    start_x = x + 28.0
    for idx, val in enumerate(probs):
        r = round(255 * (1.0 - val) + rgb[0] * val)
        g = round(255 * (1.0 - val) + rgb[1] * val)
        b = round(255 * (1.0 - val) + rgb[2] * val)
        cx = start_x + idx * (cell_w + gap)
        out.append(rect_box(cx, y, cell_w, cell_h, fill=f"#{r:02x}{g:02x}{b:02x}", stroke=PALETTE["muted"], stroke_width=0.9, rx=1.5))
    return "".join(out)


def mini_matrix_grid(
    x: float,
    y: float,
    cell: float = 13.0,
    gap: float = 2.0,
) -> str:
    """Compact 3x3 transition heatmap matrix widget for Linear-Chain CRF T_{ij}."""
    weights = [
        [(46, 139, 87, 0.85), (212, 130, 22, 0.35), (200, 90, 50, 0.30)],
        [(46, 139, 87, 0.35), (212, 130, 22, 0.82), (200, 90, 50, 0.25)],
        [(46, 139, 87, 0.30), (212, 130, 22, 0.28), (200, 90, 50, 0.85)],
    ]
    out: List[str] = []
    for r in range(3):
        for c in range(3):
            rr, gg, bb, val = weights[r][c]
            cr = round(255 * (1.0 - val) + rr * val)
            cg = round(255 * (1.0 - val) + gg * val)
            cb = round(255 * (1.0 - val) + bb * val)
            cx = x + c * (cell + gap)
            cy = y + r * (cell + gap)
            out.append(rect_box(cx, cy, cell, cell, fill=f"#{cr:02x}{cg:02x}{cb:02x}", stroke=PALETTE["vis_edge"], stroke_width=0.8, rx=1.5))
    return "".join(out)
