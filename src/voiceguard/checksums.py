"""Identifier checksum utilities: Verhoeff (Aadhaar), Luhn (cards) and PAN format.

These are used both by the PII detector (to cut false positives: a random 12-digit number
passes Verhoeff only 1 time in 10) and by the synthetic generator (to mint valid numbers).
All functions operate on plain ASCII digit strings; callers normalise first.
"""

from __future__ import annotations

import re

# Verhoeff tables (dihedral group D5 multiplication, permutation, inverse).
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
# 4th character of a PAN encodes the holder type.
_PAN_HOLDER_TYPES = frozenset("ABCFGHLJPT")


def _require_digits(value: str) -> None:
    if not value.isascii() or not value.isdigit():
        raise ValueError(f"expected ASCII digits, got {value!r}")


def verhoeff_valid(number: str) -> bool:
    """Return True if ``number`` (including its trailing check digit) passes Verhoeff."""
    if not number or not number.isascii() or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    """Return the Verhoeff check digit to append to ``payload``."""
    _require_digits(payload)
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(number: str) -> bool:
    """Return True if ``number`` passes the Luhn mod-10 check."""
    if not number or not number.isascii() or not number.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(payload: str) -> str:
    """Return the Luhn check digit to append to ``payload``."""
    _require_digits(payload)
    for candidate in "0123456789":
        if luhn_valid(payload + candidate):
            return candidate
    raise AssertionError("unreachable: exactly one Luhn digit always exists")


def is_valid_aadhaar(number: str) -> bool:
    """12 digits, first digit 2-9 (UIDAI never issues 0/1 prefixes), Verhoeff-valid."""
    return len(number) == 12 and number[0] in "23456789" and verhoeff_valid(number)


def is_valid_card(number: str) -> bool:
    """13-19 digits and Luhn-valid."""
    return 13 <= len(number) <= 19 and luhn_valid(number)


def is_valid_pan(value: str) -> bool:
    """Format ``AAAAA9999A`` with a legal holder-type letter in position 4."""
    return bool(_PAN_RE.match(value)) and value[3] in _PAN_HOLDER_TYPES
