"""Text normalisation with an offset map back to the original transcript.

Pipeline (each step keeps ``starts``/``ends`` so evidence always points at *original* text):

1. Unicode: per grapheme cluster NFKC + casefold, drop zero-width/format characters, map any
   Unicode decimal digit (Devanagari, Arabic-Indic, ...) to ASCII, fold curly quotes/dashes.
2. Whitespace collapse and trim.
3. Strip ASR filler tokens (``uh``, ``um``, ``hmm`` ...).
4. Spoken numbers to digits: runs of >= 2 digit words become digits (``nine eight`` -> ``98``,
   ``double five`` -> ``55``, ``ek do teen`` -> ``123``, mixed ``nine 8 7 six`` -> ``9876``).

Why *runs of >= 2*: a lone ``one``, ``do`` (Hindi "two" / English verb) or ``sat`` is far more
likely to be an ordinary word than a digit. The cost is that a single spoken digit is not
converted, which never matters for the identifiers we look for (>= 4 digits).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

_QUOTES = str.maketrans(
    {
        "‘": "'", "’": "'", "ʼ": "'", "‛": "'", "´": "'",
        "“": '"', "”": '"',
        "–": "-", "—": "-", "−": "-",
    }
)  # fmt: skip

_FILLER = re.compile(r"(?<![\w'])(?:uh+|um+|erm?|hm+|mm+|mhm|ah+|eh)(?![\w'])")
_WORD_CHARS = r"\w\u0900-\u0963\u0966-\u0DFF"  # Indic letters/signs, not the danda (U+0964-5)
_TOKEN = re.compile(rf"[{_WORD_CHARS}]+(?:'[{_WORD_CHARS}]+)*")
_SENTENCE_END = re.compile(r"[.!?;।]")  # includes the Devanagari danda

DIGIT_WORDS: dict[str, str] = {
    # English
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Romanised Hindi
    "shunya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4", "chaar": "4",
    "paanch": "5", "panch": "5", "paach": "5", "chhe": "6", "chhah": "6", "cheh": "6",
    "saat": "7", "sat": "7", "aath": "8", "aat": "8", "nau": "9", "nav": "9",
    # Devanagari
    "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5",
    "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9",
}  # fmt: skip
MULTIPLIERS = {"double": 2, "dabal": 2, "triple": 3, "tripal": 3}


@dataclass(frozen=True)
class Normalized:
    """Normalised text plus, for every normalised character, its span in ``original``."""

    original: str
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def orig_span(self, i: int, j: int) -> tuple[int, int]:
        """Original ``[start, end)`` covering normalised ``text[i:j]`` (``i < j``)."""
        if not 0 <= i < j <= len(self.text):
            raise ValueError(f"bad span ({i}, {j}) for text of length {len(self.text)}")
        return self.starts[i], self.ends[j - 1]


@dataclass
class _Buf:
    chars: list[str]
    st: list[int]
    en: list[int]

    def text(self) -> str:
        return "".join(self.chars)

    def rebuild(self, edits: list[tuple[int, int, str]]) -> _Buf:
        """Apply non-overlapping ``(i, j, replacement)`` edits; replacements inherit the span of
        the whole replaced region so evidence stays inside the original text."""
        chars: list[str] = []
        st: list[int] = []
        en: list[int] = []
        pos = 0
        for i, j, rep in edits:
            chars += self.chars[pos:i]
            st += self.st[pos:i]
            en += self.en[pos:i]
            if rep:
                region = (self.st[i], self.en[j - 1])
                chars += list(rep)
                st += [region[0]] * len(rep)
                en += [region[1]] * len(rep)
            pos = j
        chars += self.chars[pos:]
        st += self.st[pos:]
        en += self.en[pos:]
        return _Buf(chars, st, en)


def _fold(original: str) -> _Buf:
    if original.isascii():
        low = original.lower()
        n = len(low)
        return _Buf(list(low), list(range(n)), list(range(1, n + 1)))
    chars: list[str] = []
    st: list[int] = []
    en: list[int] = []
    n = len(original)
    i = 0
    while i < n:
        if unicodedata.category(original[i]) == "Cf":  # zero-width space/joiner, BOM, soft hyphen
            i += 1
            continue
        j = i + 1
        while j < n and unicodedata.category(original[j])[0] == "M":
            j += 1
        out = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", original[i:j]).casefold())
        out = out.translate(_QUOTES)
        for c in out:
            if unicodedata.category(c) == "Cf":
                continue
            if c.isdecimal() and not c.isascii():
                c = str(unicodedata.decimal(c))
            elif c.isspace():
                c = " "
            chars.append(c)
            st.append(i)
            en.append(j)
        i = j
    return _Buf(chars, st, en)


def _collapse_space(buf: _Buf) -> _Buf:
    chars: list[str] = []
    st: list[int] = []
    en: list[int] = []
    for c, s, e in zip(buf.chars, buf.st, buf.en, strict=True):
        if c.isspace():
            if chars and chars[-1] == " ":
                en[-1] = e
            else:
                chars.append(" ")
                st.append(s)
                en.append(e)
        else:
            chars.append(c)
            st.append(s)
            en.append(e)
    if chars and chars[-1] == " ":
        chars.pop()
        st.pop()
        en.pop()
    if chars and chars[0] == " ":
        chars.pop(0)
        st.pop(0)
        en.pop(0)
    return _Buf(chars, st, en)


def _strip_fillers(buf: _Buf) -> _Buf:
    edits = [(m.start(), m.end(), "") for m in _FILLER.finditer(buf.text())]
    return _collapse_space(buf.rebuild(edits)) if edits else buf


def _classify(
    tokens: list[tuple[int, int, str]], k: int, text: str
) -> tuple[str, bool, int] | None:
    """Return ``(digits, is_word, tokens_consumed)`` if token ``k`` is digit-like, else None."""
    _, e, tok = tokens[k]
    if tok.isascii() and tok.isdigit():
        return tok, False, 1
    if tok in DIGIT_WORDS:
        return DIGIT_WORDS[tok], True, 1
    if tok in MULTIPLIERS and k + 1 < len(tokens):
        ns, _, ntok = tokens[k + 1]
        nxt = DIGIT_WORDS.get(ntok)
        if nxt is None and ntok.isascii() and ntok.isdigit() and len(ntok) == 1:
            nxt = ntok
        if nxt is not None and text[e:ns].strip(" ,") == "":
            return nxt * MULTIPLIERS[tok], True, 2
    return None


def _spoken_numbers(buf: _Buf) -> _Buf:
    text = buf.text()
    tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
    edits: list[tuple[int, int, str]] = []
    run: list[tuple[int, int, str]] = []  # (start, end, digits)
    has_word = False

    def flush() -> None:
        nonlocal run, has_word
        if run and has_word and sum(len(d) for _, _, d in run) >= 2:
            edits.append((run[0][0], run[-1][1], "".join(d for _, _, d in run)))
        run, has_word = [], False

    k = 0
    while k < len(tokens):
        hit = _classify(tokens, k, text)
        if hit is None:
            flush()
            k += 1
            continue
        digits, is_word, consumed = hit
        start, end = tokens[k][0], tokens[k + consumed - 1][1]
        # Only whitespace/comma/hyphen may sit between members of one spoken number.
        if run and text[run[-1][1] : start].strip(" ,-") != "":
            flush()
        run.append((start, end, digits))
        has_word = has_word or is_word
        nxt_start = tokens[k + consumed][0] if k + consumed < len(tokens) else len(text)
        if _SENTENCE_END.search(text[end:nxt_start]):
            flush()
        k += consumed
    flush()
    return buf.rebuild(edits) if edits else buf


@lru_cache(maxsize=8192)
def normalize(original: str) -> Normalized:
    """Normalise ``original`` (see module docstring). Cached: transcripts repeat a lot."""
    buf = _collapse_space(_fold(original))
    buf = _strip_fillers(buf)
    buf = _spoken_numbers(buf)
    return Normalized(original, buf.text(), tuple(buf.st), tuple(buf.en))


def normalize_phrase(phrase: str) -> str:
    """Normalise a configured phrase the same way as transcripts (text only)."""
    return normalize(phrase).text
