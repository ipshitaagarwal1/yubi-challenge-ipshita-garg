"""ASR-style noise for synthetic transcripts.

Noise is applied to *literal template text only*; slot values (numbers, amounts, names) are
inserted afterwards and never corrupted, so ground-truth labels stay true. At most one
character-level edit is applied per token, which keeps every noisy token within Damerau edit
distance 1 of the original: the fuzzy matcher is therefore expected to survive it.
"""

from __future__ import annotations

import random
import re

_SPLIT = re.compile(r"(\s+)")
# Words that must never be corrupted: spoken numbers and currency words.
_PROTECTED = frozenset(
    [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "double",
        "rs",
        "rupees",
        "rupee",
        "lakh",
        "thousand",
        "hundred",
        "crore",
        "shunya",
        "ek",
        "do",
        "teen",
        "char",
        "paanch",
        "chhe",
        "saat",
        "aath",
        "nau",
        "hazaar",
    ]
)
_HOMOPHONES = {"their": "there", "wait": "weight", "whole": "hole"}


def _protected(core: str) -> bool:
    low = core.lower()
    return (
        any(ch.isdigit() for ch in core)
        or low in _PROTECTED
        or not core.isascii()
        or (len(core) > 1 and core.isupper())
    )


def _corrupt(rng: random.Random, word: str) -> str:
    """One edit: drop, duplicate, swap adjacent, or substitute a vowel.

    Only a *matcher token* of at least 5 characters may be edited. The fuzzy matcher splits on
    hyphens and apostrophes ("AI-driven" -> "ai", "driven"), so the edit is confined to one
    sub-piece that is itself >= 5 letters; "AI" inside "AI-driven" is never touched. Otherwise
    a violation would become undetectable by construction (see docs/AI_AUDIT_NOTES.md).
    """
    parts = re.split(r"(['\u2019-])", word)
    eligible = [k for k, part in enumerate(parts) if len(part) >= 5 and part.isalpha()]
    if not eligible:
        return word
    k = rng.choice(eligible)
    parts[k] = _edit(rng, parts[k])
    return "".join(parts)


def _edit(rng: random.Random, word: str) -> str:
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(("drop", "dup", "swap", "vowel"))
    if op == "drop":
        return word[:i] + word[i + 1 :]
    if op == "dup":
        return word[:i] + word[i] + word[i:]
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    vowels = "aeiou"
    if word[i] in vowels:
        return word[:i] + rng.choice([v for v in vowels if v != word[i]]) + word[i + 1 :]
    return word[:i] + word[i + 1 :]


def asr_noise(rng: random.Random, text: str, rate: float) -> str:
    """Corrupt roughly ``rate`` of the eligible tokens of ``text``."""
    if rate <= 0:
        return text
    out: list[str] = []
    for piece in _SPLIT.split(text):
        if not piece or piece.isspace():
            out.append(piece)
            continue
        m = re.fullmatch(r"(\W*)(\w[\w'\u2019-]*)(\W*)", piece)
        if not m or _protected(m.group(2)) or rng.random() >= rate:
            out.append(piece)
            continue
        lead, core, trail = m.groups()
        low = core.lower()
        new = _HOMOPHONES[low] if low in _HOMOPHONES and rng.random() < 0.5 else _corrupt(rng, core)
        out.append(f"{lead}{new}{trail}")
    return "".join(out)
