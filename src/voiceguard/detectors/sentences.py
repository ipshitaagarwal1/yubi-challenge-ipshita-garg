"""Sentence boundaries on normalised text (``. ! ? ;`` and the Devanagari danda)."""

from __future__ import annotations

import re
from bisect import bisect_right

_END = re.compile(r"[.!?;।]+(?=\s|$)")


def sentence_starts(text: str) -> list[int]:
    """Start offsets of each sentence (always begins with 0)."""
    return [0] + [m.end() for m in _END.finditer(text) if m.end() < len(text)]


def sentence_of(starts: list[int], offset: int) -> int:
    return bisect_right(starts, offset) - 1
