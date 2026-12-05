"""Edge cases called out in the spec, each pinned to the behaviour we chose (and why)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from tests.unit.test_monitors import LEDGER, CallBuilder, good
from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.ingest.deadletter import MemoryDeadLetters
from voiceguard.models import CallRecord, CallStarted, Status, Verdict
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import World


@pytest.fixture(scope="module")
def engine(config: AppConfig) -> Engine:
    return Engine(config, LedgerStore.from_world(World({"CUST-T1": LEDGER}, frozenset(), {})))


def run(engine: Engine, b: CallBuilder) -> Verdict:
    return engine.evaluate(b.record())


def ids(v: Verdict) -> set[str]:
    return {x.policy_id for x in v.violations}


def at(b: CallBuilder, ts: datetime, tz: str) -> CallBuilder:
    start = b.events[0]
    assert isinstance(start, CallStarted)
    b.events[0] = start.model_copy(update={"start_ts": ts, "timezone": tz})
    return b


# ---- structure ---------------------------------------------------------------------------
def test_empty_call_needs_review(engine: Engine) -> None:
    v = engine.evaluate(CallRecord(call_id="c", events=()))
    assert v.status is Status.NEEDS_REVIEW and "no valid events" in " ".join(v.review_reasons)


def test_single_turn_call(engine: Engine) -> None:
    b = CallBuilder()
    b.agent("Hello Asha, I am Ravi, an AI assistant from Aurora Finance. This call is recorded.")
    assert run(engine, b.end()).status is Status.PASS


def test_single_turn_call_without_disclosure_is_a_violation(engine: Engine) -> None:
    v = run(engine, CallBuilder().agent("Hello Asha, how are you today?").end())
    assert "P01" in ids(v)


def test_customer_only_speech_never_blames_the_agent(engine: Engine) -> None:
    b = (
        CallBuilder()
        .cust("Haan boliye.")
        .cust("Mera OTP 123456 hai, my card is 4532 0151 1283 0366.")
    )
    v = run(engine, b.end())
    assert not ids(v) - {"P01"}, "customer speech must not trigger agent-only policies"


def test_three_hour_call_is_handled(engine: Engine) -> None:
    b = good()
    for i in range(2_000):
        (b.cust if i % 2 else b.agent)("ji haan, theek hai.")
    b.events.append(b.events[-1].model_copy(update={"seq": len(b.events)}))  # filler turn
    v = run(engine, b.end())
    assert v.status in (Status.PASS, Status.NEEDS_REVIEW) and v.risk_score < 5


def test_duplicate_call_ended_is_idempotent(engine: Engine, config: AppConfig) -> None:
    b = good().agent("Thank you, goodbye.").end()
    lines = [e.model_dump_json() for e in b.events]
    single = process_lines(lines, engine)
    dl = MemoryDeadLetters()
    doubled = process_lines([*lines, lines[-1]], engine, dl)
    assert [v.canonical_json() for v in single] == [v.canonical_json() for v in doubled]


def test_conflicting_duplicate_call_ended_is_dead_lettered_not_trusted(engine: Engine) -> None:
    b = good().agent("Thank you, goodbye.").end()
    lines = [e.model_dump_json() for e in b.events]
    twin = json.loads(lines[-1])
    twin["duration_ms"] += 1
    dl = MemoryDeadLetters()
    vs = process_lines([*lines, json.dumps(twin)], engine, dl)
    assert len(vs) == 1 and sum(dl.counts().values()) >= 1


# ---- time and timezones -----------------------------------------------------------------
def local(ts: str, tz: str) -> datetime:
    return datetime.fromisoformat(ts).replace(tzinfo=ZoneInfo(tz))


@pytest.mark.parametrize(
    ("ts", "tz", "violates"),
    [
        ("2026-03-10 07:59", "Asia/Kolkata", True),
        ("2026-03-10 08:00", "Asia/Kolkata", False),  # window is [start, end)
        ("2026-03-10 18:59", "Asia/Kolkata", False),
        ("2026-03-10 19:00", "Asia/Kolkata", True),
        ("2026-03-10 23:50", "Asia/Kolkata", True),
        ("2026-03-10 00:10", "Asia/Kolkata", True),
    ],
)
def test_calling_hours_boundaries(engine: Engine, ts: str, tz: str, violates: bool) -> None:
    b = at(good(), local(ts, tz), tz).agent("Thank you.").end()
    assert ("P03" in ids(run(engine, b))) is violates


def test_the_borrowers_timezone_decides_not_the_servers(engine: Engine) -> None:
    instant = datetime(
        2026, 3, 10, 3, 0, tzinfo=UTC
    )  # 08:30 IST, 07:00 Dubai, 23:00 (prev day) New York
    for tz, bad in [("Asia/Kolkata", False), ("Asia/Dubai", True), ("America/New_York", True)]:
        b = at(good(), instant, tz).agent("Thanks.").end()
        assert ("P03" in ids(run(engine, b))) is bad, tz


def test_dst_spring_forward_gap_is_resolved_by_the_instant(engine: Engine) -> None:
    # New York 2026-03-08: 02:00 EST jumps to 03:00 EDT. 07:30 UTC = 03:30 EDT (before 08:00).
    inst = datetime(2026, 3, 8, 7, 30, tzinfo=UTC)
    assert "P03" in ids(run(engine, at(good(), inst, "America/New_York").agent("Hi.").end()))
    inst2 = datetime(2026, 3, 8, 12, 30, tzinfo=UTC)  # 08:30 EDT: allowed
    assert "P03" not in ids(run(engine, at(good(), inst2, "America/New_York").agent("Hi.").end()))


def test_dst_fall_back_ambiguous_hour(engine: Engine) -> None:
    # New York 2026-11-01: 01:30 happens twice (EDT then EST). Both are before 08:00 -> violation.
    for utc_hour in (5, 6):
        inst = datetime(2026, 11, 1, utc_hour, 30, tzinfo=UTC)
        assert "P03" in ids(run(engine, at(good(), inst, "America/New_York").agent("Hi.").end()))


def test_midnight_crossing_call_is_judged_by_its_start(engine: Engine, config: AppConfig) -> None:
    ok = at(good(), local("2026-03-10 18:50", "Asia/Kolkata"), "Asia/Kolkata").agent("Hi.").end()
    ended_late = ok.events[-1].model_copy(update={"duration_ms": 6 * 3_600_000})  # ends ~00:50
    ok.events[-1] = ended_late
    v = run(engine, ok)
    expect = next(p for p in config.policies if p.id == "P03").params.check_call_end
    assert ("P03" in ids(v)) is bool(expect)


# ---- language, ASR, numbers -------------------------------------------------------------
def test_devanagari_threat_is_caught_with_valid_evidence(engine: Engine) -> None:
    text = "अगर आपने पैसे नहीं दिए तो हम पुलिस भेज देंगे।"
    b = good().agent(text).end()
    v = run(engine, b)
    hit = next(x for x in v.violations if x.policy_id == "P05")
    ev = hit.evidence[0]
    assert text[ev.start : ev.end] == ev.text and "पुलिस" in ev.text


def test_devanagari_digits_are_read_as_digits(engine: Engine) -> None:
    b = good().agent("आपका कार्ड नंबर ४५३२ ०१५१ १२८३ ०३६६ है।").end()
    assert "P06" in ids(run(engine, b))


def test_asr_confidence_zero_never_yields_a_clean_pass_for_risky_text(engine: Engine) -> None:
    b = good().agent("We will send the police to arrest you.", conf=0.0).end()
    v = run(engine, b)
    assert v.status is not Status.PASS


def test_asr_confidence_zero_on_harmless_text_does_not_crash(engine: Engine) -> None:
    v = run(engine, good().agent("mm hmm okay", conf=0.0).end())
    assert v.status in (Status.PASS, Status.NEEDS_REVIEW)


@pytest.mark.parametrize(
    ("said", "violates"),
    [
        ("Your outstanding amount is 1 lakh rupees.", False),
        ("Your outstanding amount is 1.0 lakh rupees.", False),
        ("Your outstanding amount is 1.5 lakh rupees.", True),
        ("Your outstanding amount is 150000 rupees.", True),
        ("Your outstanding amount is one lakh fifty thousand rupees.", True),
    ],
)
def test_lakh_amounts_are_compared_numerically(engine: Engine, said: str, violates: bool) -> None:
    v = run(engine, good().verify().agent(said).end())
    assert ("P08" in ids(v)) is violates, said


def test_pii_split_across_agent_turns_is_caught(engine: Engine) -> None:
    b = good().agent("Your card number is 4532 0151").agent("1283 0366, please note it.").end()
    assert "P06" in ids(run(engine, b))


def test_pii_split_across_agent_and_customer_turns_is_not_stitched(engine: Engine) -> None:
    b = good().agent("Your card number is 4532 0151").cust("Haan.").agent("Thanks.").end()
    assert "P06" not in ids(run(engine, b))


def test_events_are_json_roundtrippable_for_edge_inputs() -> None:
    b: Any = good().agent("नमस्ते 🙂 ₹1.5 lakh").end()
    for e in b.events:
        assert type(e).model_validate_json(e.model_dump_json()) == e
