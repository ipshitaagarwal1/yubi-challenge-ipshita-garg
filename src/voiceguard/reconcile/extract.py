"""Pull rupee amounts and dates out of normalised agent text.

Handles ``₹10,500``, ``Rs 10500``, ``10500 rupees``, ``45 thousand rupees``, ``1.5 lakh rupees``,
Indian-system words (``one lakh fifty thousand rupees``), and dates written ``3rd March``,
``3 March 2026``, ``03/03/2026`` and ``2026-03-03``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from voiceguard.detectors.matching import Token, tokenize

_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_AMOUNT = re.compile(
    rf"(?P<cur>₹|\brs\.?|\binr)?\s*(?P<num>{_NUM})"
    r"(?:\s*(?P<mult>lakhs?|lacs?|thousand|crores?|k\b))?"
    r"(?:\s*(?P<after>rupees?|\brs\b|\binr|/-))?",
)
_MULT = {
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "thousand": 1000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "k": 1000,
}
_ONES = {
    w: i
    for i, w in enumerate(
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
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: 10 * i
    for i, w in enumerate(
        ["x", "x", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    )
    if w != "x"
}
_BIG = {"thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000}
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ]
    )
}
_MONTHS |= {m[:3]: i for m, i in list(_MONTHS.items())} | {"sept": 9}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_DMY = re.compile(
    rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m>{_MONTH_RE})\b(?:\s*,?\s*(?P<y>\d{{4}}))?"
)
_DATE_MDY = re.compile(
    rf"\b(?P<m>{_MONTH_RE})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:\s*,?\s*(?P<y>\d{{4}}))?"
)
_DATE_SLASH = re.compile(r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{4})\b")
_DATE_ISO = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")


@dataclass(frozen=True)
class AmountMention:
    value: float
    start: int  # offsets in the normalised text
    end: int
    marked: bool  # carries a currency marker (₹, rs, rupees...) rather than being a bare number


@dataclass(frozen=True)
class DateMention:
    day: int
    month: int
    year: int | None
    start: int
    end: int

    def resolve(self, reference: date) -> date | None:
        """A real date; a missing year is the one that puts it nearest ``reference``."""
        years = (
            [self.year] if self.year else [reference.year - 1, reference.year, reference.year + 1]
        )
        best: date | None = None
        for y in years:
            try:
                d = date(y, self.month, self.day)
            except ValueError:
                continue
            if best is None or abs((d - reference).days) < abs((best - reference).days):
                best = d
        return best


def _words_value(words: list[str]) -> int | None:
    """Indian-system number words -> int (``one lakh fifty thousand`` = 150000)."""
    total = current = 0
    seen = False
    for w in words:
        if w == "and":
            continue
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _BIG:
            total += (current or 1) * _BIG[w]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def _is_numword(w: str) -> bool:
    return w in _ONES or w in _TENS or w == "hundred" or w in _BIG or w == "and"


def extract_amounts(text: str, tokens: list[Token] | None = None) -> list[AmountMention]:
    """Money-looking numbers. Bare numbers are returned unmarked; callers decide what to do.

    Numbers that are part of a date (``03/03/2026``, ``3 March 2026``) are not amounts.
    """
    out: list[AmountMention] = []
    dates = [(d.start, d.end) for d in extract_dates(text)]
    for m in _AMOUNT.finditer(text):
        if any(m.start("num") < y and m.end() > x for x, y in dates):
            continue
        b = m.end()
        start_num = m.start("num")
        if start_num > 0 and text[start_num - 1].isalpha() and not m.group("cur"):
            continue
        if b < len(text) and text[b].isalpha():
            continue
        try:
            value = float(m.group("num").replace(",", ""))
        except ValueError:
            continue
        if m.group("mult"):
            value *= _MULT[m.group("mult")]
        marked = bool(m.group("cur") or m.group("after") or m.group("mult"))
        out.append(AmountMention(value, m.start("cur") if m.group("cur") else start_num, b, marked))
    toks = tokens if tokens is not None else tokenize(text)
    i = 0
    while i < len(toks):
        if not _is_numword(toks[i].text) or toks[i].text == "and":
            i += 1
            continue
        j = i
        while j < len(toks) and _is_numword(toks[j].text):
            j += 1
        words = [t.text for t in toks[i:j]]
        nxt = toks[j].text if j < len(toks) else ""
        while words and words[-1] == "and":
            words.pop()
        val = _words_value(words)
        has_unit = any(w in _ONES or w in _TENS for w in words)
        prev_numeric = i > 0 and toks[i - 1].text.isdigit()
        if val is not None and has_unit and not prev_numeric and nxt in ("rupees", "rupee"):
            out.append(AmountMention(float(val), toks[i].start, toks[j].end, True))
        i = j
    out.sort(key=lambda a: a.start)
    return out


def extract_dates(text: str) -> list[DateMention]:
    out: list[DateMention] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for rx in (_DATE_ISO, _DATE_SLASH, _DATE_DMY, _DATE_MDY):
        for m in rx.finditer(text):
            a, b = m.span()
            if not free(a, b):
                continue
            g = m.groupdict()
            mon = g["m"]
            month = int(mon) if mon.isdigit() else _MONTHS[mon]
            year = int(g["y"]) if g.get("y") else None
            out.append(DateMention(int(g["d"]), month, year, a, b))
            taken.append((a, b))
    out.sort(key=lambda d: d.start)
    return out
