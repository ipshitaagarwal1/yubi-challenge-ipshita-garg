"""Find full (unmasked) sensitive identifiers in what the *agent* said.

Works on normalised text, so spoken digits ("nine eight ...", "double five", Devanagari) are
already ASCII digits. Identifiers are only reported when they validate (Verhoeff for Aadhaar,
Luhn for cards, PAN structure) or are tied to a cue ("account number", "OTP"), which keeps
amounts, phone numbers and dates from being mistaken for PII.

Leaks can be split across agent turns ("1234 5678" ... "9012"): the monitor keeps the digit
groups of the last W agent turns and this module assembles windows over them.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from voiceguard.checksums import is_valid_aadhaar, is_valid_card, is_valid_pan
from voiceguard.detectors.matching import Match, Token
from voiceguard.reconcile.extract import extract_dates

# A formatted number ("1,46,500", "2.91") is an amount, never an identifier.
_DIGITS = re.compile(r"\d+(?:[,.]\d+)*")
_CURRENCY_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr|\brupees?|\+)\s*$")
_CURRENCY_AFTER = re.compile(r"^\s*(?:rupees?|rs\b|inr|lakhs?|thousand|crore|hundred|percent|%|/-)")
_MAX_DIGITS = 19
_PRIORITY = {"aadhaar": 0, "card": 1, "pan": 2, "account": 3, "otp": 4}


@dataclass(frozen=True)
class Group:
    """A maximal run of ASCII digits in one turn."""

    seq: int
    start: int  # normalised offsets within that turn's text
    end: int
    digits: str
    joined_prev: bool  # separated from the previous group by exactly one space or hyphen


@dataclass(frozen=True)
class PiiHit:
    kind: str
    digits: str
    parts: tuple[tuple[int, int, int], ...]  # (turn_seq, start, end) in normalised offsets


def digit_groups(seq: int, text: str) -> list[Group]:
    """Digit runs of ``text``, minus dates, money, formatted numbers and ``+`` phone numbers."""
    out: list[Group] = []
    prev_end = -1
    in_phone = False  # inside a run that started with "+": "+91 98765 43210" is one phone number
    dates = [(d.start, d.end) for d in extract_dates(text)]
    for m in _DIGITS.finditer(text):
        a, b = m.span()
        joined = prev_end >= 0 and a - prev_end == 1 and text[prev_end] in " -"
        plus = bool(re.search(r"\+\s*$", text[max(0, a - 3) : a]))
        in_phone = plus or (in_phone and joined)
        formatted = "," in m.group() or "." in m.group()
        glued = (a > 0 and text[a - 1].isalpha()) or (b < len(text) and text[b].isalpha())
        money = bool(_CURRENCY_BEFORE.search(text[max(0, a - 12) : a])) or bool(
            _CURRENCY_AFTER.match(text[b : b + 14])
        )
        in_date = any(x <= a and b <= y for x, y in dates)  # a day/year inside a date
        if in_phone or formatted or glued or money or in_date:
            prev_end = b if in_phone else -1
            continue
        out.append(Group(seq, a, b, m.group(), joined))
        prev_end = b
    return out


def _token_distance(tokens: list[Token], a: int, b: int, cue: Match) -> int:
    """Tokens between the digit span ``[a, b)`` and a cue match (0 if adjacent)."""
    starts = [t.start for t in tokens]
    if cue.end <= a:
        return max(0, bisect_left(starts, a) - cue.tok_end)
    return max(0, cue.tok_start - bisect_right(starts, b - 1))


def _classify(
    digits: str, types: frozenset[str], min_account: int, account_cue: bool
) -> str | None:
    n = len(digits)
    if "aadhaar" in types and n == 12 and is_valid_aadhaar(digits):
        return "aadhaar"
    if "card" in types and is_valid_card(digits):
        return "card"
    if "account" in types and account_cue and min_account <= n <= 18:
        return "account"
    if "otp" in types and 4 <= n <= 8:
        return "otp"  # still needs a cue nearby: the caller checks
    return None


def scan_digits(
    groups: list[Group],
    newest_seq: int,
    *,
    types: frozenset[str],
    min_account_digits: int,
    account_cue_in_window: bool,
    otp_cues: list[Match],
    newest_tokens: list[Token],
    own_phone10: str = "",
    otp_max_gap: int = 8,
) -> list[PiiHit]:
    """Windows of consecutive groups ending in the newest turn that look like an identifier."""
    cands: list[tuple[int, int, int, int, str, str]] = []  # (prio, -len, s, e, kind, digits)
    for s in range(len(groups)):
        total = ""
        for e in range(s, len(groups)):
            g = groups[e]
            if e > s and not g.joined_prev and g.seq == groups[e - 1].seq:
                break
            total += g.digits
            if len(total) > _MAX_DIGITS:
                break
            if g.seq != newest_seq:
                continue
            if own_phone10 and total.endswith(own_phone10) and len(total) in (10, 12):
                continue
            kind = _classify(total, types, min_account_digits, account_cue_in_window)
            if kind == "otp":
                a, b = groups[s].start, groups[e].end
                same_turn = all(x.seq == newest_seq for x in groups[s : e + 1])
                if not (
                    same_turn
                    and any(
                        _token_distance(newest_tokens, a, b, c) <= otp_max_gap for c in otp_cues
                    )
                ):
                    kind = None
            if kind:
                cands.append((_PRIORITY[kind], -len(total), s, e, kind, total))
    cands.sort()
    taken: set[int] = set()
    hits: list[PiiHit] = []
    for _, _, s, e, kind, digits in cands:
        members = set(range(s, e + 1))
        if members & taken:
            continue
        taken |= members
        hits.append(PiiHit(kind, digits, tuple((g.seq, g.start, g.end) for g in groups[s : e + 1])))
    return hits


def scan_pan(seq: int, tokens: list[Token], text: str) -> list[PiiHit]:
    """PANs written whole (``abcde1234f``) or spelled out (``a b c d e 1234 f``).

    A spelled PAN is single letters plus digit groups, never an English word and never spread
    over a sentence break: "12 March 2026. I" has the shape AAAAA9999A but is a date and a pronoun.
    """
    hits: list[PiiHit] = []
    i = 0
    while i < len(tokens):
        acc = ""
        found = False
        for j in range(i, len(tokens)):
            t = tokens[j].text
            if not (t.isascii() and t.isalnum()):
                break
            if j > i and (text[tokens[j - 1].end : tokens[j].start] not in (" ", "-")):
                break  # punctuation or a long gap between the pieces
            if j > i and t.isalpha() and len(t) > 1:
                break  # a real word cannot be part of a spelled-out PAN
            acc += t
            if len(acc) > 10:
                break
            if len(acc) == 10 and is_valid_pan(acc.upper()):
                if j > i and tokens[i].text.isalpha() and len(tokens[i].text) > 1:
                    break  # "march" + "2026" + "i": first piece must be one letter too
                hits.append(PiiHit("pan", acc, ((seq, tokens[i].start, tokens[j].end),)))
                i = j + 1
                found = True
                break
        if not found:
            i += 1
    return hits
