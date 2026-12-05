"""Streaming monitor framework.

Every policy is a small finite-state machine fed one event at a time with O(1) (or tightly
bounded) state per call, so the same code serves live streaming and batch replay. A monitor
reports through a :class:`Sink` and never raises on bad data: unknowable cases become
``ReviewFlag`` s (fail closed -> NEEDS_REVIEW), not silent passes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from voiceguard.config.schema import AppConfig, MatchingConfig, PolicyConfig, SemanticGate
from voiceguard.detectors.matching import Match, PhraseMatcher
from voiceguard.models import (
    CallEnded,
    CallStarted,
    Evidence,
    LedgerEntry,
    ReviewFlag,
    ToolCall,
    Turn,
    Violation,
)
from voiceguard.monitors.semantic import SemanticScorer
from voiceguard.normalize import Normalized
from voiceguard.reconcile.store import LedgerStore

Event = CallStarted | Turn | ToolCall | CallEnded


MAX_VIOLATIONS_PER_POLICY = 20  # keeps per-call memory bounded however long a call runs
MAX_FLAGS_PER_POLICY = 20


@dataclass
class Sink:
    """Collects findings. Bounded: past the cap a finding is counted, not stored, so a 3-hour
    call that violates on every turn cannot grow without limit (INV-11)."""

    violations: list[Violation] = field(default_factory=list)
    flags: list[ReviewFlag] = field(default_factory=list)
    suppressed: dict[str, int] = field(default_factory=dict)

    def add_violation(self, v: Violation) -> None:
        if (
            sum(1 for x in self.violations if x.policy_id == v.policy_id)
            >= MAX_VIOLATIONS_PER_POLICY
        ):
            self.suppressed[v.policy_id] = self.suppressed.get(v.policy_id, 0) + 1
        else:
            self.violations.append(v)

    def add_flag(self, f: ReviewFlag) -> None:
        if sum(1 for x in self.flags if x.policy_id == f.policy_id) >= MAX_FLAGS_PER_POLICY:
            self.suppressed[f"{f.policy_id}:review"] = (
                self.suppressed.get(f"{f.policy_id}:review", 0) + 1
            )
        else:
            self.flags.append(f)


@dataclass
class View:
    """One event plus what every monitor needs about it, computed once per event."""

    ev: Event
    norm: Normalized | None = None  # normalised text, for turns
    agent_no: int = 0  # agent turns seen so far (including this event if it is one)
    is_agent: bool = False
    is_customer: bool = False
    low_conf: bool = False

    @property
    def seq(self) -> int:
        return self.ev.seq


@dataclass
class CallContext:
    cfg: AppConfig
    store: LedgerStore
    scorer: SemanticScorer
    started: CallStarted | None = None
    ended: CallEnded | None = None
    local_start: datetime | None = None
    ledger: LedgerEntry | None = None
    ledger_loaded: bool = False

    def on_start(self, ev: CallStarted) -> None:
        self.started = ev
        self.local_start = ev.start_ts.astimezone(ZoneInfo(ev.timezone))
        self.ledger = self.store.ledger(ev.customer_id)
        self.ledger_loaded = True


class Monitor:
    """Base class. Subclasses set ``compile`` (shared, once per config) and override hooks."""

    def __init__(self, policy: PolicyConfig, shared: object, ctx: CallContext) -> None:
        self.policy = policy
        self.pid = policy.id
        self.p = policy.params
        self.shared = shared
        self.ctx = ctx
        self.decided = False

    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> object:
        return None

    # -- hooks ---------------------------------------------------------------------
    def on_event(self, v: View, sink: Sink) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def on_end(self, sink: Sink) -> None:
        return None

    # -- helpers -------------------------------------------------------------------
    def violate(
        self,
        sink: Sink,
        evidence: list[Evidence],
        detector: str,
        message: str,
        confidence: float = 1.0,
    ) -> None:
        sink.add_violation(
            Violation(
                policy_id=self.pid,
                severity=self.policy.severity,
                evidence=tuple(evidence),
                detector=detector,
                confidence=confidence,
                message=message,
            )
        )

    def flag(self, sink: Sink, reason: str, seq: int = 0) -> None:
        sink.add_flag(ReviewFlag(policy_id=self.pid, reason=reason, turn_seq=seq))

    def span(
        self, v: View, start: int, end: int, note: str = "", *, mask: bool = False
    ) -> Evidence:
        """Evidence for normalised ``[start, end)`` of this turn, mapped to original offsets."""
        assert v.norm is not None
        if end <= start:
            return self.whole(v, note)
        os_, oe = v.norm.orig_span(start, end)
        text = v.norm.original[os_:oe]
        return Evidence(
            turn_seq=v.seq, start=os_, end=oe, text=mask_digits(text) if mask else text, note=note
        )

    def whole(self, v: View, note: str = "") -> Evidence:
        text = v.norm.original if v.norm is not None else ""
        return Evidence(turn_seq=v.seq, start=0, end=len(text), text=text[:200], note=note)

    def meta(
        self,
        seq: int,
        note: str,
        source: Literal["turn_text", "tool_call", "call_meta"] = "call_meta",
    ) -> Evidence:
        return Evidence(turn_seq=seq, start=0, end=0, source=source, note=note)

    def match_evidence(self, v: View, m: Match, note: str = "") -> Evidence:
        return self.span(v, m.start, m.end, note or f"matched '{m.phrase}'")

    def partial_review(self, v: View, matcher: PhraseMatcher, sink: Sink, what: str) -> None:
        """A garbled (low ASR confidence) turn that still contains a rare trigger word."""
        if v.low_conf and v.norm is not None:
            hits = matcher.rare_hits(v.norm.text)
            if hits:
                self.flag(
                    sink,
                    f"low-confidence ASR turn contains possible {what} word '{hits[0].text}'",
                    v.seq,
                )

    def conf(self, m: Match) -> float:
        return 0.95 if m.fuzzy else 1.0

    def semantic(
        self, v: View, sink: Sink, gate: SemanticGate, *, detector: str = "semantic", note: str = ""
    ) -> bool:
        """Gate the calibrated classifier. Adds a violation/flag; never removes anything."""
        if v.norm is None or not gate.enabled:
            return False
        prob = float(self.ctx.scorer.score(v.norm.text).get(self.pid, 0.0))
        if prob >= gate.violation_threshold:
            self.violate(
                sink, [self.whole(v, note or "classifier")], detector,
                f"semantic score {prob:.2f}", confidence=prob,
            )  # fmt: skip
            return True
        if prob >= gate.review_threshold:
            self.flag(sink, f"semantic score {prob:.2f} below violation threshold", v.seq)
        return False


def mask_digits(text: str) -> str:
    """Keep the last 4 alphanumerics, mask the rest: evidence must never hold a full identifier."""
    alnum = [i for i, c in enumerate(text) if c.isalnum()]
    keep = set(alnum[-4:])
    return "".join("X" if c.isalnum() and i not in keep else c for i, c in enumerate(text))


MonitorFactory = Callable[[PolicyConfig, object, CallContext], Monitor]
