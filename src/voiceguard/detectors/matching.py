"""Fuzzy phrase matching over normalised text.

Exact token-sequence match first; then each text token that is not a lexicon word may be
mapped to a lexicon word within ``fuzzy_max_edit_distance`` (OSA: substitution, insertion,
deletion, adjacent swap) *if* both are long enough and the text token is not an excluded real
word. Mapping is per token, so a multi-word phrase still needs every word to line up - fuzzy
matching never fires on a lone typo of a common word inside a long phrase unless the whole
phrase is there.

The lookup uses a symmetric-delete index (SymSpell idea): two words within distance d share a
deletion variant of <= d deletions, so candidate generation is O(len) instead of O(|lexicon|).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice, product

from voiceguard.config.schema import MatchingConfig
from voiceguard.normalize import normalize_phrase

# Indic letters and vowel signs, but not the danda/double danda (U+0964-0965): punctuation.
_WC = r"\w\u0900-\u0963\u0966-\u0DFF"
_TOKEN = re.compile(rf"[{_WC}]+(?:'[{_WC}]+)*")
_CACHE_LIMIT = 50_000


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Tokens of *normalised* text with their ``[start, end)`` offsets."""
    return [Token(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


@dataclass(frozen=True)
class Match:
    label: str
    phrase: str
    start: int  # offsets into the normalised text
    end: int
    tok_start: int  # token index range [tok_start, tok_end)
    tok_end: int
    fuzzy: bool


def osa_distance(a: str, b: str, limit: int = 3) -> int:
    """Optimal-string-alignment distance, early-exiting above ``limit`` (returns limit + 1)."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        best = cur[0]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            best = min(best, v)
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _deletes(word: str, d: int) -> set[str]:
    out = {word}
    frontier = {word}
    for _ in range(d):
        nxt = {w[:i] + w[i + 1 :] for w in frontier for i in range(len(w))}
        out |= nxt
        frontier = nxt
    return out


class PhraseMatcher:
    """Compile ``{label: [phrases]}`` once; ``find`` is then cheap per transcript."""

    def __init__(
        self,
        phrases: Mapping[str, Sequence[str]] | Sequence[str],
        matching: MatchingConfig,
        *,
        default_label: str = "match",
    ) -> None:
        groups = {default_label: list(phrases)} if not isinstance(phrases, Mapping) else phrases
        self._max_d = matching.fuzzy_max_edit_distance
        self._min_len = matching.min_fuzzy_token_length
        self._excluded = frozenset(normalize_phrase(w) for w in matching.fuzzy_exclusions)
        self._index: dict[tuple[str, ...], tuple[str, str]] = {}
        doc_freq: Counter[str] = Counter()
        self.max_len = 1
        for label, plist in groups.items():
            for phrase in plist:
                toks = tuple(t.text for t in tokenize(normalize_phrase(phrase)))
                if not toks:
                    continue
                self._index.setdefault(toks, (label, phrase))
                self.max_len = max(self.max_len, len(toks))
                doc_freq.update(set(toks))
        vocab = {
            t
            for toks in self._index
            for t in toks
            if len(t) >= self._min_len and t.isascii() and t.isalpha()
        }
        self._vocab = frozenset(vocab)
        self._del_index: dict[str, set[str]] = {}
        if self._max_d > 0:
            for w in vocab:
                for dv in _deletes(w, self._max_d):
                    self._del_index.setdefault(dv, set()).add(w)
        # Words rare across the lexicon identify a phrase on their own, so a garbled
        # (low-confidence) turn containing one probably held the trigger: review, not violation.
        # Only words ASR could plausibly corrupt count: >= min length letters, or Indic words.
        self.rare_tokens = frozenset(
            t
            for t, n in doc_freq.items()
            if n <= 3
            and (
                (t.isascii() and t.isalpha() and len(t) >= self._min_len)
                or (not t.isascii() and len(t) >= 4)
            )
        )
        self._canon_cache: dict[str, tuple[str, ...]] = {}

    def _canon(self, token: str) -> tuple[str, ...]:
        """Every lexicon word ``token`` could be a typo of (all at the minimum distance).

        More than one is possible: "recored" is one edit from both "record" and "recorded", and
        only the surrounding phrase says which was meant, so the caller tries each.
        """
        if token in self._canon_cache:
            return self._canon_cache[token]
        found: tuple[str, ...] = ()
        if (
            self._del_index
            and len(token) >= self._min_len - self._max_d  # an edit can shorten a word by one
            and token.isascii()
            and token.isalpha()
            and token not in self._vocab
            and token not in self._excluded
        ):
            cands: set[str] = set()
            for dv in _deletes(token, self._max_d):
                cands |= self._del_index.get(dv, set())
            scored = sorted(
                (osa_distance(token, c, self._max_d), c)
                for c in cands
                if abs(len(c) - len(token)) <= self._max_d
            )
            if scored and scored[0][0] <= self._max_d:
                found = tuple(c for d, c in scored if d == scored[0][0])
        if len(self._canon_cache) >= _CACHE_LIMIT:
            self._canon_cache.clear()
        self._canon_cache[token] = found
        return found

    def find(self, text: str, tokens: list[Token] | None = None) -> list[Match]:
        """All phrase occurrences in normalised ``text``, ordered by (start, longest first)."""
        toks = tokens if tokens is not None else tokenize(text)
        alts: list[tuple[tuple[str, bool], ...]] = []
        for t in toks:
            c = self._canon(t.text)
            alts.append(tuple((w, True) for w in c) if c else ((t.text, False),))
        out: list[Match] = []
        n = len(alts)
        for i in range(n):
            for length in range(1, min(self.max_len, n - i) + 1):
                for combo in islice(product(*alts[i : i + length]), 8):
                    hit = self._index.get(tuple(w for w, _ in combo))
                    if hit is not None:
                        out.append(
                            Match(
                                hit[0],
                                hit[1],
                                toks[i].start,
                                toks[i + length - 1].end,
                                i,
                                i + length,
                                any(f for _, f in combo),
                            )
                        )
                        break
        out.sort(key=lambda m: (m.start, -(m.end - m.start)))
        return out

    def first(self, text: str) -> Match | None:
        m = self.find(text)
        return m[0] if m else None

    def rare_hits(self, text: str, tokens: list[Token] | None = None) -> list[Token]:
        """Tokens of ``text`` (exact or one typo away) that are rare trigger words."""
        toks = tokens if tokens is not None else tokenize(text)
        return [
            t
            for t in toks
            if t.text in self.rare_tokens or any(c in self.rare_tokens for c in self._canon(t.text))
        ]


def any_phrase(phrases: Iterable[str], text: str) -> bool:
    """Plain exact check used by tests and tiny helpers."""
    toks = " ".join(t.text for t in tokenize(text))
    return any(" ".join(t.text for t in tokenize(normalize_phrase(p))) in toks for p in phrases)
