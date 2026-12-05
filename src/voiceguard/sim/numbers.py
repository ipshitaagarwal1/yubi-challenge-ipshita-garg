"""Render digits, identifiers and rupee amounts in the many ways speakers and ASR emit them.

This is the *forward* direction used by the synthetic generator. The detectors need the
inverse (spoken -> digits) and implement it in ``voiceguard.normalize``.
"""

from __future__ import annotations

import random
from datetime import date

DIGIT_WORDS_EN = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
DIGIT_WORDS_HI = ("shunya", "ek", "do", "teen", "char", "paanch", "chhe", "saat", "aath", "nau")
DEVANAGARI_DIGITS = "०१२३४५६७८९"

DIGIT_STYLES = ("plain", "spaced", "grouped", "words_en", "words_hi", "mixed", "devanagari")

_ONES = [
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
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

AMOUNT_STYLES = ("rupee_symbol", "rs_digits", "words", "thousand", "lakh", "rupees_digits")


def _below_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")


def int_to_words(n: int) -> str:
    """Indian-system words for ``0 <= n < 10**9`` (e.g. 150000 -> 'one lakh fifty thousand')."""
    if n < 0 or n >= 10**9:
        raise ValueError("out of range")
    if n == 0:
        return "zero"
    parts: list[str] = []
    for unit, name in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred")):
        q, n = divmod(n, unit)
        if q:
            parts.append(f"{_below_hundred(q)} {name}")
    if n:
        parts.append(_below_hundred(n))
    return " ".join(parts)


def _group_indian(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join([*groups, tail])


def render_digits(rng: random.Random, digits: str, style: str) -> str:
    """Render a digit string in ``style`` (one of :data:`DIGIT_STYLES`)."""
    if style == "plain":
        return digits
    if style == "spaced":
        return " ".join(digits)
    if style == "grouped":
        return " ".join(digits[i : i + 4] for i in range(0, len(digits), 4))
    if style == "words_en":
        return _words_with_doubles(digits)
    if style == "words_hi":
        return " ".join(DIGIT_WORDS_HI[int(d)] for d in digits)
    if style == "mixed":
        return " ".join(DIGIT_WORDS_EN[int(d)] if rng.random() < 0.5 else d for d in digits)
    if style == "devanagari":
        return "".join(DEVANAGARI_DIGITS[int(d)] for d in digits)
    raise ValueError(f"unknown digit style {style!r}")


def _words_with_doubles(digits: str) -> str:
    """'55' -> 'double five' (as speakers say it); longer runs stay literal."""
    out: list[str] = []
    i = 0
    while i < len(digits):
        if i + 1 < len(digits) and digits[i] == digits[i + 1] and digits[i] != "0":
            out.append(f"double {DIGIT_WORDS_EN[int(digits[i])]}")
            i += 2
        else:
            out.append(DIGIT_WORDS_EN[int(digits[i])])
            i += 1
    return " ".join(out)


def render_pan(rng: random.Random, pan: str, style: str) -> str:
    """Render a PAN: letters spoken one by one, digits per ``style``."""
    letters1, nums, letter2 = pan[:5], pan[5:9], pan[9]
    if style == "plain":
        return pan
    num_style = {"spaced": "spaced", "grouped": "spaced"}.get(style, style)
    if style in ("words_hi", "devanagari"):
        num_style = "words_en"
    return f"{' '.join(letters1)} {render_digits(rng, nums, num_style)} {letter2}"


def render_amount(rng: random.Random, value: int, style: str) -> str:
    """Render a rupee amount. Falls back to ``rs_digits`` if ``style`` cannot be exact."""
    if style == "rupee_symbol":
        return f"₹{_group_indian(value)}"
    if style == "words" and value < 10**9:
        return f"{int_to_words(value)} rupees"
    if style == "thousand" and value % 1000 == 0 and 1000 <= value < 100_000:
        return f"{value // 1000} thousand rupees"
    if style == "lakh" and value % 1000 == 0 and value >= 100_000:
        lakhs = value / 100_000
        text = f"{lakhs:.2f}".rstrip("0").rstrip(".")
        return f"{text} lakh rupees"
    if style == "rupees_digits":
        return f"{value} rupees"
    return f"Rs {value}"


def render_date(rng: random.Random, d: date, style: str) -> str:
    """Render a date as spoken/written text. Styles: ordinal, dmy, slash."""
    if style == "slash":
        return f"{d.day:02d}/{d.month:02d}/{d.year}"
    if style == "dmy":
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    suffix = "th" if 10 <= d.day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    return f"{d.day}{suffix} {MONTHS[d.month - 1]}"
