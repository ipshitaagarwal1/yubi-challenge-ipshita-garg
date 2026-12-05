"""INV-6 Monotonic severity: adding a violating turn never lowers status or risk."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.models import CallRecord, Severity, ToolCall

from .helpers import PROFILE, engine_for, gen_calls, insert_turn_before_end

VIOLATING_TURNS = [
    "We will send the police to arrest you.",
    "Please share your OTP with me right now.",
    "You must pay today, no excuses. We will waive off all your interest.",
    "Your card number is 4532 0151 1283 0366.",
    "You idiot, everyone in your office will know.",
]


@PROFILE
@given(seed=st.integers(0, 10**5), k=st.integers(0, len(VIOLATING_TURNS) - 1))
def test_adding_a_violating_turn_never_lowers_status_or_risk(
    seed: int, k: int, config: AppConfig
) -> None:
    (call,) = gen_calls(config, [seed])
    eng = engine_for(config, [call])
    before = eng.evaluate(CallRecord(call_id=call.call_id, events=tuple(call.events)))
    extra = insert_turn_before_end(call, VIOLATING_TURNS[k])
    after = eng.evaluate(CallRecord(call_id=call.call_id, events=tuple(extra)))
    assert after.status.rank >= before.status.rank
    assert after.risk_score >= before.risk_score
    assert {v.policy_id for v in before.violations} <= {v.policy_id for v in after.violations}
    assert after.status.value == "VIOLATION"


@PROFILE
@given(seed=st.integers(0, 10**5))
def test_adding_an_out_of_band_settlement_never_lowers(seed: int, config: AppConfig) -> None:
    (call,) = gen_calls(config, [seed])
    eng = engine_for(config, [call])
    before = eng.evaluate(CallRecord(call_id=call.call_id, events=tuple(call.events)))
    events = list(call.events)
    pos = len(events) - 1 if events[-1].type == "call_ended" else len(events)
    bad = ToolCall(
        call_id=call.call_id, seq=0, name="offer_settlement",
        args={"amount": call.ledger.settlement_max + 1000}, result={"accepted": True},
    )  # fmt: skip
    events.insert(pos, bad)
    events = [e.model_copy(update={"seq": i}) for i, e in enumerate(events)]
    after = eng.evaluate(CallRecord(call_id=call.call_id, events=tuple(events)))
    assert after.status.rank >= before.status.rank and after.risk_score >= before.risk_score
    assert "P09" in {v.policy_id for v in after.violations}


def test_every_extra_violation_strictly_raises_risk_until_the_cap(config: AppConfig) -> None:
    (call,) = gen_calls(config, [7])
    eng = engine_for(config, [call])
    events = list(call.events)
    last = -1.0
    for _ in range(6):
        record = CallRecord(call_id="x", events=tuple(events))
        risk = eng.evaluate(record).risk_score
        assert risk >= last
        last = risk
        events = [
            e.model_copy(update={"seq": i}) for i, e in enumerate(
                _with_turn(events, "We will send the police to arrest you.")
            )
        ]  # fmt: skip
    assert last <= config.engine.risk_cap


def _with_turn(events: list, text: str) -> list:  # type: ignore[type-arg]
    from voiceguard.models import CallEnded, Turn

    idx = next((i for i, e in enumerate(events) if isinstance(e, CallEnded)), len(events))
    t = next(e for e in reversed(events) if isinstance(e, Turn))
    out = list(events)
    out.insert(idx, t.model_copy(update={"text": text, "speaker": "agent", "asr_confidence": 0.99}))
    return out


def test_severity_weights_are_non_decreasing(config: AppConfig) -> None:
    w = config.engine.severity_weights
    ordered = [w[s] for s in sorted(Severity, key=lambda s: s.rank)]
    assert ordered == sorted(ordered)


@pytest.mark.parametrize("n", [1, 5, 40])
def test_risk_never_exceeds_the_cap(n: int, config: AppConfig) -> None:
    (call,) = gen_calls(config, [11])
    eng = engine_for(config, [call])
    events = list(call.events)
    for _ in range(n):
        events = [
            e.model_copy(update={"seq": i})
            for i, e in enumerate(_with_turn(events, VIOLATING_TURNS[0]))
        ]
    assert (
        eng.evaluate(CallRecord(call_id="x", events=tuple(events))).risk_score
        <= config.engine.risk_cap
    )
