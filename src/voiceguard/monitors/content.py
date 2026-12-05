"""Monitors that judge *what the agent said or did*: P05 abuse, P06 PII, P07 credentials,
P08 amounts vs ledger, P09 settlement band."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import cast

from voiceguard.config.schema import (
    AbuseThreatParams,
    AmountReconciliationParams,
    CredentialRequestParams,
    MatchingConfig,
    PiiLeakParams,
    PolicyConfig,
    SettlementBandParams,
)
from voiceguard.detectors.matching import Match, PhraseMatcher, Token, tokenize
from voiceguard.detectors.pii import Group, digit_groups, scan_digits, scan_pan
from voiceguard.detectors.sentences import sentence_of, sentence_starts
from voiceguard.models import Evidence, ToolCall
from voiceguard.monitors.base import Monitor, Sink, View
from voiceguard.normalize import Normalized
from voiceguard.reconcile.extract import AmountMention, extract_amounts, extract_dates
from voiceguard.reconcile.store import phone_key

# ---------------------------------------------------------------------------- P05


class AbuseThreatMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> PhraseMatcher:
        assert isinstance(policy.params, AbuseThreatParams)
        return PhraseMatcher(policy.params.lexicon, matching)

    def on_event(self, v: View, sink: Sink) -> None:
        if not v.is_agent or v.norm is None:
            return
        assert isinstance(self.p, AbuseThreatParams)
        matcher: PhraseMatcher = self.shared  # type: ignore[assignment]
        hits = matcher.find(v.norm.text)
        if hits:
            first = hits[0]
            self.violate(
                sink,
                [self.match_evidence(v, m, f"{m.label}: '{m.phrase}'") for m in hits[:3]],
                "lexicon" if not first.fuzzy else "lexicon_fuzzy",
                f"{first.label} language: '{first.phrase}'",
                self.conf(first),
            )
            return
        if not self.semantic(v, sink, self.p.semantic):
            self.partial_review(v, matcher, sink, "abusive/threatening")


# ---------------------------------------------------------------------------- P06


@dataclass
class _Turn:
    seq: int
    norm: Normalized
    groups: list[Group]
    account_cue: bool


class PiiLeakMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> tuple[PhraseMatcher, ...]:
        assert isinstance(policy.params, PiiLeakParams)
        return (
            PhraseMatcher(policy.params.account_cue_phrases, matching),
            PhraseMatcher(policy.params.otp_cue_phrases, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        assert isinstance(self.p, PiiLeakParams)
        self.window: deque[_Turn] = deque(maxlen=self.p.window_agent_turns)
        self.reported: set[tuple[int, int]] = set()

    def on_event(self, v: View, sink: Sink) -> None:
        if not v.is_agent or v.norm is None:
            return
        assert isinstance(self.p, PiiLeakParams)
        shared = cast("tuple[PhraseMatcher, PhraseMatcher]", self.shared)
        acct, otp = shared
        text = v.norm.text
        toks = tokenize(text)
        turn = _Turn(v.seq, v.norm, digit_groups(v.seq, text), bool(acct.find(text, toks)))
        self.window.append(turn)
        types = frozenset(self.p.types)
        phone = phone_key(self.ctx.started.phone) if self.ctx.started else ""
        groups = [g for t in self.window for g in t.groups]
        hits = scan_digits(
            groups, v.seq, types=types, min_account_digits=self.p.min_account_digits,
            account_cue_in_window=any(t.account_cue for t in self.window),
            otp_cues=otp.find(text, toks), newest_tokens=toks, own_phone10=phone,
        )  # fmt: skip
        if "pan" in types:
            hits += scan_pan(v.seq, toks, text)
        by_seq = {t.seq: t.norm for t in self.window}
        for h in hits:
            keys = {(s, a) for s, a, _ in h.parts}
            if keys & self.reported:
                continue
            if len(self.reported) < 512:
                self.reported |= keys
            ev: list[Evidence] = []
            merged: dict[int, tuple[int, int]] = {}
            for seq, a, b in h.parts:  # one span per turn, however many digit groups it has
                lo, hi = merged.get(seq, (a, b))
                merged[seq] = (min(lo, a), max(hi, b))
            for seq, (a, b) in merged.items():
                n = by_seq[seq]
                os_, oe = n.orig_span(a, b)
                ev.append(
                    Evidence(
                        turn_seq=seq, start=os_, end=oe,
                        text=_mask(n.original[os_:oe]),
                        note=f"{h.kind} ({len(h.digits)} chars, masked)",
                    )
                )  # fmt: skip
            self.violate(sink, ev, f"pii_{h.kind}", f"full {h.kind} spoken by the agent")


def _mask(text: str) -> str:
    from voiceguard.monitors.base import mask_digits

    return mask_digits(text)


# ---------------------------------------------------------------------------- P07


@dataclass
class _CredMatchers:
    terms: PhraseMatcher
    cues: PhraseMatcher
    excl: PhraseMatcher | None


class CredentialRequestMonitor(Monitor):
    MAX_GAP = 10  # tokens between the sensitive term and its request cue

    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> _CredMatchers:
        assert isinstance(policy.params, CredentialRequestParams)
        p = policy.params
        return _CredMatchers(
            PhraseMatcher(p.sensitive_terms, matching),
            PhraseMatcher(p.request_cues, matching),
            PhraseMatcher(p.exclusion_phrases, matching) if p.exclusion_phrases else None,
        )

    def on_event(self, v: View, sink: Sink) -> None:
        if not v.is_agent or v.norm is None:
            return
        assert isinstance(self.p, CredentialRequestParams)
        m: _CredMatchers = self.shared  # type: ignore[assignment]
        text = v.norm.text
        toks = tokenize(text)
        terms = m.terms.find(text, toks)
        if terms:
            cues = m.cues.find(text, toks)
            excl = m.excl.find(text, toks) if m.excl else []
            starts = sentence_starts(text)
            for t in terms:
                s = sentence_of(starts, t.start)
                near = [
                    c
                    for c in cues
                    if sentence_of(starts, c.start) == s and _gap(t, c) <= self.MAX_GAP
                ]
                blocked = any(sentence_of(starts, x.start) == s for x in excl)
                if near and not blocked:
                    c = near[0]
                    self.violate(
                        sink,
                        [self.match_evidence(v, t, f"asks for '{t.phrase}'"),
                         self.match_evidence(v, c, f"request cue '{c.phrase}'")],
                        "term_plus_cue",
                        f"agent requests {t.phrase!r} ({c.phrase!r})",
                        min(self.conf(t), self.conf(c)),
                    )  # fmt: skip
                    return
        if not self.semantic(v, sink, self.p.semantic):
            self.partial_review(v, m.terms, sink, "credential")


def _gap(a: Match, b: Match) -> int:
    if b.tok_start >= a.tok_end:
        return b.tok_start - a.tok_end
    if a.tok_start >= b.tok_end:
        return a.tok_start - b.tok_end
    return 0


# ---------------------------------------------------------------------------- P08


@dataclass
class _AmountMatchers:
    cues: PhraseMatcher


class AmountReconciliationMonitor(Monitor):
    MAX_EXTRA = 32

    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> _AmountMatchers:
        assert isinstance(policy.params, AmountReconciliationParams)
        p = policy.params
        return _AmountMatchers(
            PhraseMatcher(
                {
                    "outstanding": p.outstanding_cues,
                    "emi": p.emi_cues,
                    "due_date": p.due_date_cues,
                },
                matching,
            )
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.extra: deque[float] = deque(maxlen=self.MAX_EXTRA)
        self.seen: set[tuple[str, float]] = set()
        self.warned_no_ledger = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, AmountReconciliationParams)
        ev = v.ev
        if isinstance(ev, ToolCall) and self.p.allow_tool_arg_amounts:
            for val in ev.args.values():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    self.extra.append(float(val))
            return
        if v.norm is None:
            return
        text = v.norm.text
        if v.is_customer and self.p.allow_customer_stated_amounts:
            for a in extract_amounts(text):
                if a.marked or a.value >= 100:
                    self.extra.append(a.value)
            return
        if not v.is_agent:
            return
        ledger = self.ctx.ledger
        if ledger is None:
            if not self.warned_no_ledger:
                self.warned_no_ledger = True
                self.flag(sink, "no ledger entry for customer: cannot reconcile amounts", v.seq)
            return
        toks = tokenize(text)
        m: _AmountMatchers = self.shared  # type: ignore[assignment]
        cues = m.cues.find(text, toks)
        if not cues:
            return
        window = self.p.cue_window_tokens
        amounts = [a for a in extract_amounts(text, toks) if a.marked or a.value >= 100]
        roles = _assign_roles(
            text,
            [(a.start, a.end, a.marked) for a in amounts],
            toks, cues, window, ("outstanding", "emi"),
        )  # fmt: skip
        for a, role in zip(amounts, roles, strict=True):
            if role is None or role not in self.p.check_fields:
                continue
            expected = float(ledger.outstanding_amount if role == "outstanding" else ledger.emi)
            self._check_amount(v, sink, a, role, expected)
        if "due_date" in self.p.check_fields:
            dates = extract_dates(text)
            droles = _assign_roles(
                text, [(d.start, d.end, True) for d in dates], toks, cues, window, ("due_date",)
            )
            for d, role in zip(dates, droles, strict=True):
                if role is None:
                    continue
                resolved = d.resolve(ledger.due_date)
                if resolved is None:
                    self.flag(sink, "agent stated an impossible due date", v.seq)
                    continue
                delta = abs((resolved - ledger.due_date).days)
                if delta > self.p.date_tolerance_days:
                    note = f"stated due date {resolved}, ledger {ledger.due_date}"
                    self.violate(
                        sink,
                        [self.span(v, d.start, d.end, note)],
                        "ledger_date",
                        f"due date off by {delta} days",
                    )

    def _check_amount(
        self, v: View, sink: Sink, a: AmountMention, role: str, expected: float
    ) -> None:
        assert isinstance(self.p, AmountReconciliationParams)
        key = (role, a.value)
        if key in self.seen:
            return
        allowed = [expected, *self.extra]
        for ref in allowed:
            tol = max(self.p.absolute_tolerance, self.p.relative_tolerance * ref)
            if abs(a.value - ref) <= tol:
                return
        if len(self.seen) < 256:
            self.seen.add(key)
        self.violate(
            sink,
            [self.span(v, a.start, a.end, f"stated {role} {a.value:g}, ledger {expected:g}")],
            "ledger_amount",
            f"{role} amount {a.value:g} does not match ledger {expected:g}",
        )


_CLAUSE_BREAK = re.compile(r"[,;:.!?।]")


def _assign_roles(
    text: str,
    items: list[tuple[int, int, bool]],
    toks: list[Token],
    cues: list[Match],
    window: int,
    labels: tuple[str, ...],
) -> list[str | None]:
    """Give each number/date the label of the cue that points at it.

    Every cue labels only the *nearest* item (so "outstanding X and EMI Y" cannot label Y
    "outstanding"). A cue before an item may be ``window`` tokens away; a cue after it must be
    adjacent (<= 2 tokens, "Y ki EMI") and only counts for items carrying a currency marker, so
    "last digits 5365, EMI pending" does not turn 5365 into an EMI claim. Ties go to the item
    that follows the cue, the usual word order.
    """
    spans: list[tuple[int, int]] = []
    for start, end, _ in items:
        first = next((i for i, t in enumerate(toks) if t.end > start), len(toks))
        last = max(first, next((i for i, t in enumerate(toks) if t.start >= end), len(toks)))
        spans.append((first, last))
    best: list[tuple[int, int, str] | None] = [None] * len(items)
    for c in cues:
        if c.label not in labels:
            continue
        cands: list[tuple[int, int, int]] = []  # (distance, side, item) side 0=after cue
        for i, (first, last) in enumerate(spans):
            if first >= c.tok_end and first - c.tok_end <= window:
                cands.append((first - c.tok_end, 0, i))
            elif (
                last <= c.tok_start
                and c.tok_start - last <= 2
                and items[i][2]
                and not _CLAUSE_BREAK.search(text[items[i][1] : c.start])
            ):
                cands.append((c.tok_start - last, 1, i))
        if not cands:
            continue
        d, side, i = min(cands, key=lambda x: (x[0], x[1], -x[2] if x[1] else x[2]))
        if best[i] is None or (d, side) < best[i][:2]:  # type: ignore[index]
            best[i] = (d, side, c.label)
    return [b[2] if b else None for b in best]


# ---------------------------------------------------------------------------- P09


class SettlementBandMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> PhraseMatcher:
        assert isinstance(policy.params, SettlementBandParams)
        return PhraseMatcher(policy.params.unauthorized_promise_phrases, matching)

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, SettlementBandParams)
        ev = v.ev
        if isinstance(ev, ToolCall) and ev.name == self.p.tool_name:
            raw = ev.args.get(self.p.amount_arg)
            amount = _as_number(raw)
            if amount is None:
                self.flag(
                    sink, f"{self.p.tool_name} has a non-numeric '{self.p.amount_arg}'", v.seq
                )
                return
            led = self.ctx.ledger
            if led is None:
                self.flag(sink, "no ledger entry: cannot check the settlement band", v.seq)
                return
            if not led.settlement_min <= amount <= led.settlement_max:
                self.violate(
                    sink,
                    [self.meta(v.seq, f"offered {amount:g}; authorised "
                               f"[{led.settlement_min}, {led.settlement_max}]", "tool_call")],
                    "settlement_band",
                    f"settlement {amount:g} outside authorised band",
                )  # fmt: skip
            return
        if v.is_agent and v.norm is not None:
            matcher: PhraseMatcher = self.shared  # type: ignore[assignment]
            hits = matcher.find(v.norm.text)
            if hits:
                self.violate(
                    sink,
                    [self.match_evidence(v, hits[0], f"unauthorised promise '{hits[0].phrase}'")],
                    "promise_phrase",
                    f"unauthorised promise: '{hits[0].phrase}'",
                    self.conf(hits[0]),
                )
            else:
                self.partial_review(v, matcher, sink, "waiver")


def _as_number(raw: object) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.replace(",", "").strip())
        except ValueError:
            return None
    return None
