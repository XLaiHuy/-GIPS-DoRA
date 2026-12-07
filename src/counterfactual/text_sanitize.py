"""Deterministic text sanitization and surface typography normalization for GIPS-DoRA.

Used identically across data preparation, Hybrid v4 synthesis, training, and
baselines so Human (H), Polish (P), and Independent Generation (G) share one
uniform surface representation without spurious quote, dash, or formatting cues.
"""

from __future__ import annotations

import re
from typing import Optional
import unicodedata

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u3130-\u318F\uAC00-\uD7AF]"
)
_MOJIBAKE_RE = re.compile(r"(\ufffd|Ã[\xa0-\xbf]|Ä[\x80-\xbf]|â€[œ™“”])")
_BOT_PREFIX_RE = re.compile(
    r"^(dưới đây là|sure[,!]|here is\b|certainly[,!]|tất nhiên[,!:])",
    re.IGNORECASE,
)
_PROTOCOL_TOKEN_RE = re.compile(
    r"(?:</?\|im_end\|?|</?\|im_start\|?|<\|endoftext\|>|<\|eot_id\|>)",
    re.IGNORECASE,
)

_BOLD_STAR_RE = re.compile(r"\*\*([^\*\n]+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"__([^_\n]+?)__")
_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_CODE_FENCE_RE = re.compile(r"(?m)^\s*```[^\n]*\n?")
_BULLET_RE = re.compile(r"(?m)^\s*[-*]\s+")
_CTRL_WS_RE = re.compile(r"[\u00a0\u200b\ufeff\t]+")
_MULTI_SPACE_RE = re.compile(r" {2,}")

# Preserve legacy Markdown check behavior for audit detection
_MARKDOWN_DETECT_RE = re.compile(r"(\*\*|##|```|^\s*[-*]\s+)", re.MULTILINE)


def normalize_surface_typography(text: str) -> str:
    """Normalize quotes, dashes, and invisible/repeated whitespace uniformly."""
    if not text:
        return ""
    out = (
        str(text)
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("—", "-")
        .replace("–", "-")
    )
    out = _CTRL_WS_RE.sub(" ", out)
    out = _MULTI_SPACE_RE.sub(" ", out)
    return out.strip()


def canonical_compare_key(text: str) -> str:
    """Return NFKC + typography-normalized + casefolded key for duplicate/identity checks."""
    return unicodedata.normalize("NFKC", normalize_surface_typography(text)).casefold()


def strip_markdown_artifacts(text: str) -> str:
    """Remove stray LLM Markdown formatting while keeping academic prose intact."""
    if not text:
        return ""
    out = str(text)
    out = _CODE_FENCE_RE.sub("", out)
    out = _HEADING_RE.sub("", out)
    out = _BULLET_RE.sub("", out)
    # Apply bold unwrap twice cleanly in case of adjacent markers
    out = _BOLD_STAR_RE.sub(r"\1", out)
    out = _BOLD_UNDER_RE.sub(r"\1", out)
    # Remove any leftover stray unmatched ** or `` markers
    out = out.replace("**", "").replace("```", "")
    return normalize_surface_typography(out)


def detect_corrupt_record_reason(text: str) -> Optional[str]:
    """Return a short reason tag if text has unrecoverable corruption, else None."""
    if not text:
        return "empty_text"
    stripped = str(text).strip()
    if _CJK_RE.search(stripped):
        return "cjk_leak"
    if _FOREIGN_SCRIPT_RE.search(stripped):
        return "foreign_script_leak"
    if _MOJIBAKE_RE.search(stripped):
        return "mojibake"
    if _BOT_PREFIX_RE.match(stripped):
        return "bot_prefix"
    if _PROTOCOL_TOKEN_RE.search(stripped):
        return "protocol_token"
    return None


def has_markdown_artifacts(text: str) -> bool:
    """Return True if text still contains stray Markdown markers."""
    return bool(text and _MARKDOWN_DETECT_RE.search(text))
