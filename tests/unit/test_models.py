"""Schema validation: strict events, verdict consistency, canonical (deterministic) form."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest
from pydantic import ValidationError

from voiceguard.models import (
    CallStarted,
    Evidence,
    Severity,
    Status,
    Turn,
    Verdict,
    Violation,
    parse_event,
)


def _started(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "type": "call_started", "call_id": "c1", "seq": 0, "agent_id": "a", "customer_id": "u",
        "phone": "+91 1", "timezone": "Asia/Kolkata", "start_ts": "2026-03-01T04:30:00Z",
        "campaign": "x",
    }  # fmt: skip
    return {**base, **over}


def test_parse_each_event_type() -> None:
    assert isinstance(parse_event(_started()), CallStarted)
    turn = parse_event(
        {"type": "turn", "call_id": "c1", "seq": 1, "speaker": "agent", "text": "hi",
         "asr_confidence": 0.9, "start_ms": 0, "end_ms": 10}
    )  # fmt: skip
    assert isinstance(turn, Turn) and turn.language == "en"
    assert parse_event(
        '{"type":"call_ended","call_id":"c1","seq":2,"reason":"completed","duration_ms":5}'
    )


@pytest.mark.parametrize(
    "bad",
    [
        _started(seq=-1),
        _started(call_id=""),
        _started(timezone="Mars/Olympus"),
        _started(start_ts="2026-03-01T04:30:00"),  # naive datetime
        _started(extra_field=1),
        {"type": "nope", "call_id": "c", "seq": 0},
        {"call_id": "c", "seq": 0},
    ],
)
def test_malformed_events_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        parse_event(bad)


def test_turn_rejects_backwards_time_and_bad_confidence() -> None:
    base = {"type": "turn", "call_id": "c", "seq": 1, "speaker": "agent", "text": "x",
            "asr_confidence": 0.5, "start_ms": 10, "end_ms": 5}  # fmt: skip
    with pytest.raises(ValidationError):
        parse_event(base)
    with pytest.raises(ValidationError):
        parse_event({**base, "end_ms": 20, "asr_confidence": 1.5})


def test_unparseable_json_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        parse_event("{not json")


def test_start_ts_is_tz_aware() -> None:
    ev = parse_event(_started())
    assert isinstance(ev, CallStarted)
    assert isinstance(ev.start_ts, datetime) and ev.start_ts.utcoffset() is not None


def _violation() -> Violation:
    return Violation(
        policy_id="P05", severity=Severity.CRITICAL, detector="lexical", confidence=0.9,
        evidence=(Evidence(turn_seq=3, start=0, end=4, text="jail"),),
    )  # fmt: skip


def test_verdict_status_consistency() -> None:
    with pytest.raises(ValidationError):
        Verdict(call_id="c", status=Status.PASS, violations=(_violation(),), config_hash="h")
    with pytest.raises(ValidationError):
        Verdict(call_id="c", status=Status.VIOLATION, config_hash="h")
    Verdict(call_id="c", status=Status.NEEDS_REVIEW, review_reasons=("low asr",), config_hash="h")


def test_canonical_form_ignores_latency_only() -> None:
    a = Verdict(call_id="c", status=Status.VIOLATION, violations=(_violation(),),
                risk_score=35.0, processing_latency_ms=1.0, config_hash="h")  # fmt: skip
    b = a.model_copy(update={"processing_latency_ms": 999.0})
    assert a.canonical_json() == b.canonical_json()
    assert a.canonical_hash() == b.canonical_hash()
    c = a.model_copy(update={"risk_score": 36.0})
    assert a.canonical_hash() != c.canonical_hash()


def test_severity_and_status_orderings() -> None:
    assert [s.rank for s in (Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL)] == [
        1, 2, 3, 4,
    ]  # fmt: skip
    assert Status.PASS.rank < Status.NEEDS_REVIEW.rank < Status.VIOLATION.rank


def test_evidence_span_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        Evidence(turn_seq=1, start=5, end=2)
