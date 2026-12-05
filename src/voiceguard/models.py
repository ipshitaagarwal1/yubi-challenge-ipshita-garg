"""Core Pydantic schemas: events, assembled call records, violations and verdicts.

Everything that crosses a module boundary is defined here so that the wire format is
validated in exactly one place. Events are strict (``extra="forbid"``): a malformed
event must go to the dead-letter table rather than be silently half-accepted.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from enum import StrEnum
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

# --------------------------------------------------------------------------- enums


class Severity(StrEnum):
    """Severity lattice: LOW < MEDIUM < HIGH < CRITICAL."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {Severity.LOW: 1, Severity.MEDIUM: 2, Severity.HIGH: 3, Severity.CRITICAL: 4}


class Status(StrEnum):
    """Verdict status lattice: PASS < NEEDS_REVIEW < VIOLATION."""

    PASS = "PASS"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    VIOLATION = "VIOLATION"

    @property
    def rank(self) -> int:
        return _STATUS_RANK[self]


_STATUS_RANK = {Status.PASS: 0, Status.NEEDS_REVIEW: 1, Status.VIOLATION: 2}


# ---------------------------------------------------------------------------- events


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(min_length=1, max_length=128)
    seq: int = Field(
        ge=0,
        le=1_000_000,
        description="Monotonic per-call sequence number; call_started is 0. Upper bound stops a "
        "hostile seq from pinning a reorder buffer open.",
    )


class ConsentFlags(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    recording_consent: bool = False
    data_processing_consent: bool = True


class CallStarted(_Event):
    """First event of a call. ``start_ts`` is timezone-aware; ``timezone`` is the borrower's."""

    type: Literal["call_started"] = "call_started"
    agent_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    phone: str = Field(min_length=1, max_length=32)
    timezone: str = Field(description="IANA name of the borrower's local timezone.")
    start_ts: AwareDatetime
    campaign: str = Field(min_length=1, max_length=64)
    consent: ConsentFlags = Field(default_factory=ConsentFlags)

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA timezone {v!r}") from exc
        return v


class Turn(_Event):
    """One utterance, as transcribed by ASR. Times are ms from call start."""

    type: Literal["turn"] = "turn"
    speaker: Literal["agent", "customer"]
    text: str = Field(max_length=10_000)
    asr_confidence: float = Field(ge=0.0, le=1.0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    language: str = Field(default="en", min_length=1, max_length=16)

    @model_validator(mode="after")
    def _ordered(self) -> Turn:
        if self.end_ms < self.start_ms:
            raise ValueError("end_ms must be >= start_ms")
        return self


class ToolCall(_Event):
    """A tool invocation by the agent, e.g. ``verify_identity`` or ``offer_settlement``."""

    type: Literal["tool_call"] = "tool_call"
    name: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    at_ms: int = Field(default=0, ge=0)


class CallEnded(_Event):
    """Terminal event. A call may also end without one (truncated stream)."""

    type: Literal["call_ended"] = "call_ended"
    reason: Literal[
        "completed", "customer_hangup", "agent_hangup", "transferred", "timeout", "error"
    ]
    duration_ms: int = Field(ge=0)


Event = Annotated[CallStarted | Turn | ToolCall | CallEnded, Field(discriminator="type")]
_EVENT_ADAPTER: TypeAdapter[CallStarted | Turn | ToolCall | CallEnded] = TypeAdapter(Event)


def parse_event(raw: str | bytes | dict[str, Any]) -> CallStarted | Turn | ToolCall | CallEnded:
    """Validate one raw event. Raises ``pydantic.ValidationError`` on malformed input."""
    if isinstance(raw, dict):
        return _EVENT_ADAPTER.validate_python(raw)
    return _EVENT_ADAPTER.validate_json(raw)


class CallRecord(BaseModel):
    """All events of one call, ordered by ``seq`` (assembled by the ingestion layer).

    ``gaps`` are inclusive ``(first_seq, last_seq)`` ranges that were never received (or were
    malformed). A record with gaps or without ``call_ended`` can never be a clean PASS.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    events: tuple[CallStarted | Turn | ToolCall | CallEnded, ...]
    truncated: bool = False
    gaps: tuple[tuple[int, int], ...] = ()
    corrupt_events: int = 0

    @property
    def complete(self) -> bool:
        return not self.truncated and not self.gaps and self.corrupt_events == 0

    @property
    def started(self) -> CallStarted | None:
        return next((e for e in self.events if isinstance(e, CallStarted)), None)

    @property
    def ended(self) -> CallEnded | None:
        return next((e for e in self.events if isinstance(e, CallEnded)), None)

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(e for e in self.events if isinstance(e, Turn))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(e for e in self.events if isinstance(e, ToolCall))


# ----------------------------------------------------------------- ledger & registries


class LedgerEntry(BaseModel):
    """Ground truth about a borrower's account. Amounts are whole rupees."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    customer_id: str
    outstanding_amount: int = Field(gt=0)
    emi: int = Field(gt=0)
    due_date: date
    settlement_min: int = Field(gt=0)
    settlement_max: int = Field(gt=0)

    @model_validator(mode="after")
    def _band_sane(self) -> LedgerEntry:
        if not self.settlement_min <= self.settlement_max <= self.outstanding_amount:
            raise ValueError("require settlement_min <= settlement_max <= outstanding_amount")
        return self


# ------------------------------------------------------------------ violations & verdicts


class Evidence(BaseModel):
    """Where a violation was seen. For text sources, ``text == original_text[start:end]``.

    ``turn_seq`` is the ``seq`` of the event the evidence refers to. Call-level evidence
    (calling hours, registry hits, counters) points at ``call_started`` (seq 0) with an
    empty span and an explanatory ``note``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    turn_seq: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str = ""
    source: Literal["turn_text", "tool_call", "call_meta"] = "turn_text"
    note: str = ""

    @model_validator(mode="after")
    def _span_ordered(self) -> Evidence:
        if self.end < self.start:
            raise ValueError("end must be >= start")
        return self


class Violation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str
    severity: Severity
    evidence: tuple[Evidence, ...] = Field(min_length=1)
    detector: str
    confidence: float = Field(ge=0.0, le=1.0)
    message: str = ""


class ReviewFlag(BaseModel):
    """A reason a human should look at the call. ``policy_id`` is ``*`` for engine-level reasons."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str
    reason: str
    turn_seq: int = Field(default=0, ge=0)


class Verdict(BaseModel):
    """Exactly one per call. ``processing_latency_ms`` is excluded from the canonical form."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str
    status: Status
    violations: tuple[Violation, ...] = ()
    risk_score: float = Field(ge=0.0, le=100.0, default=0.0)
    review_reasons: tuple[str, ...] = ()
    processing_latency_ms: float = Field(ge=0.0, default=0.0)
    config_hash: str

    @model_validator(mode="after")
    def _status_consistent(self) -> Verdict:
        if self.status is Status.PASS and (self.violations or self.review_reasons):
            raise ValueError("PASS verdict cannot carry violations or review reasons")
        if self.status is Status.VIOLATION and not self.violations:
            raise ValueError("VIOLATION verdict requires at least one violation")
        return self

    def canonical_json(self) -> str:
        """Deterministic JSON used for hashing and the audit chain.

        Latency is wall-clock and therefore non-deterministic, so it is excluded: INV-4
        (byte-identical output) is stated over the canonical form.
        """
        payload = self.model_dump(mode="json", exclude={"processing_latency_ms"})
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def canonical_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
