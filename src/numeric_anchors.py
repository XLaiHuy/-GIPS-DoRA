"""Shared numeric-anchor extraction used by claim and output validation."""

import re


_NUMERIC_MENTION_RE = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:"
    r"\s*%(?!\w)|"
    r"\s*(?:ms|s|fps|kb|mb|gb|tb|ghz|mhz|khz|hz|pixels?|điểm|lần|bước|epoch|epochs|batch|percent|phần trăm)(?!\w)|"
    r"(?!\w)"
    r")",
    re.IGNORECASE,
)
_CITATION_BRACKET_RE = re.compile(r"\[\s*\d+(?:\s*[,;\-–]\s*\d+)*\s*\]")


def strip_citation_brackets(text: str) -> str:
    """Remove bracketed bibliography citations such as [9] or [3, 20, 21]."""
    return _CITATION_BRACKET_RE.sub(" ", text or "")


def extract_numeric_mentions(text: str) -> list[str]:
    """Return distinct normalized numeric anchors from a text string."""
    cleaned = strip_citation_brackets(text)
    return list(
        dict.fromkeys(
            " ".join(match.group(0).split())
            for match in _NUMERIC_MENTION_RE.finditer(cleaned)
        )
    )
