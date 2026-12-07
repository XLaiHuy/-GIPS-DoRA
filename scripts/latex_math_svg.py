#!/usr/bin/env python3
"""Batch-compile genuine LaTeX math expressions to embeddable pure-vector SVG fragments.

Uses local pdflatex (amsmath, amssymb, bm) via standalone's `multi=myeq` mode so
all ~70 formulas across a multi-figure suite compile in a single ~1-2s TeX run,
then extracts vector glyph outlines via PyMuPDF (`get_svg_image(text_as_path=True)`)
with zero raster images and collision-free `<defs>` IDs.
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Sequence, Tuple

import pymupdf

_FALLBACK_PDFLATEX = Path(r"C:\Users\HUY\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe")


def find_pdflatex() -> Path:
    found = shutil.which("pdflatex")
    if found:
        return Path(found)
    if _FALLBACK_PDFLATEX.is_file():
        return _FALLBACK_PDFLATEX
    raise RuntimeError("pdflatex was not found in PATH or default MiKTeX directory.")


class LatexMathRenderer:
    """Batch pdflatex compiler & pure-vector SVG fragment placer."""

    def __init__(self, pdflatex_bin: Path | None = None) -> None:
        self.pdflatex_bin = pdflatex_bin or find_pdflatex()
        self._cache: Dict[str, Tuple[float, float, str]] = {}
        self._uid = 0

    def compile_batch(self, exprs: Sequence[str]) -> Dict[str, Tuple[float, float, str]]:
        """Compile any uncached math expressions in a single multi-page pdflatex run."""
        unique_missing: List[str] = []
        seen = set()
        for expr in exprs:
            if expr not in self._cache and expr not in seen:
                seen.add(expr)
                unique_missing.append(expr)

        if not unique_missing:
            return self._cache

        body_lines = [rf"\begin{{myeq}}${expr}$\end{{myeq}}" for expr in unique_missing]
        tex_src = (
            "\\documentclass[multi=myeq,border=0.6pt]{standalone}\n"
            "\\usepackage{amsmath,amssymb,bm}\n"
            "\\begin{document}\n"
            + "\n".join(body_lines)
            + "\n\\end{document}\n"
        )

        with tempfile.TemporaryDirectory(prefix="gips_latex_") as tmp:
            tmp_dir = Path(tmp)
            tex_path = tmp_dir / "eq_batch.tex"
            pdf_path = tmp_dir / "eq_batch.pdf"
            tex_path.write_text(tex_src, encoding="utf-8")

            cmd = [
                str(self.pdflatex_bin),
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tmp_dir}",
                str(tex_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if res.returncode != 0 or not pdf_path.is_file():
                log_tail = (res.stdout or "")[-1800:] + "\n" + (res.stderr or "")[-800:]
                raise RuntimeError(f"pdflatex batch failed (rc={res.returncode}):\n{log_tail}")

            doc = pymupdf.open(str(pdf_path))
            try:
                if len(doc) != len(unique_missing):
                    raise RuntimeError(
                        f"Expected {len(unique_missing)} pages from pdflatex, got {len(doc)}"
                    )
                for expr, page in zip(unique_missing, doc):
                    raw_svg = page.get_svg_image(text_as_path=True)
                    inner = re.sub(r"^<svg\b[^>]*>", "", raw_svg.strip(), count=1)
                    inner = re.sub(r"</svg>\s*$", "", inner, count=1).strip()
                    if "<image" in inner:
                        raise RuntimeError(f"Unexpected raster <image> inside compiled LaTeX SVG for: {expr}")
                    self._cache[expr] = (float(page.rect.width), float(page.rect.height), inner)
            finally:
                doc.close()

        return self._cache

    def size(self, expr: str, scale: float = 1.7) -> Tuple[float, float]:
        if expr not in self._cache:
            self.compile_batch([expr])
        w_pt, h_pt, _ = self._cache[expr]
        return w_pt * scale, h_pt * scale

    def place(
        self,
        expr: str,
        x: float,
        y: float,
        *,
        scale: float = 1.7,
        color: str = "#1A1A1A",
        anchor: str = "middle",
        valign: str = "middle",
    ) -> str:
        """Return a collision-free, recolored SVG <g> containing the vector formula."""
        if expr not in self._cache:
            self.compile_batch([expr])

        w_pt, h_pt, inner = self._cache[expr]
        self._uid += 1
        prefix = f"lm{self._uid}_"

        # Isolate every glyph definition ID so multiple formulas share one <svg> cleanly
        prefixed = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}\1"', inner)
        prefixed = re.sub(r'xlink:href="#([^"]+)"', rf'xlink:href="#{prefix}\1"', prefixed)
        prefixed = re.sub(r'(?<!:)href="#([^"]+)"', rf'href="#{prefix}\1"', prefixed)

        # Apply target color to strokes and fills emitted by PyMuPDF (#000000 / black)
        colored = re.sub(r'stroke="(?:#000000|black)"', f'stroke="{color}"', prefixed)
        colored = re.sub(r'fill="(?:#000000|black)"', f'fill="{color}"', colored)

        w_svg = w_pt * scale
        h_svg = h_pt * scale

        if anchor == "start":
            tx = x
        elif anchor == "end":
            tx = x - w_svg
        else:
            tx = x - w_svg * 0.5

        if valign == "top":
            ty = y
        elif valign == "bottom":
            ty = y - h_svg
        else:
            ty = y - h_svg * 0.5

        return (
            f'<g fill="{color}" transform="translate({tx:.2f},{ty:.2f}) scale({scale:.4f})">'
            f"{colored}</g>"
        )
