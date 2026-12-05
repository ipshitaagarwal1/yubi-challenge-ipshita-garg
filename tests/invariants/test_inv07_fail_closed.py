"""INV-7 Fail-closed: crashes, timeouts and malformed input never produce PASS."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from voiceguard.config.schema import AppConfig
from voiceguard.detectors.llm_judge import GuardedJudge, JudgeResult
from voiceguard.engine import Engine
from voiceguard.ingest.deadletter import MemoryDeadLetters
from voiceguard.models import CallRecord, Status
from voiceguard.monitors import base as monitors_base
from voiceguard.monitors.runner import CallMonitorSet
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import world_from_calls

from .helpers import engine_for, gen_calls, lines_of


def clean_call(config: AppConfig) -> Any:
    """First generated test call that is a clean PASS under the normal engine."""
    for i in range(200):
        (c,) = gen_calls(config, [i + 700])
        v = process_lines(lines_of([c]), engine_for(config, [c]))[0]
        if v.status is Status.PASS:
            return c
    raise AssertionError("no clean call found")


def test_baseline_clean_call_passes(config: AppConfig) -> None:
    c = clean_call(config)
    assert process_lines(lines_of([c]), engine_for(config, [c]))[0].status is Status.PASS


def test_a_crashing_monitor_gives_needs_review(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = clean_call(config)
    eng = engine_for(config, [c])

    def boom(self: Any, v: Any, sink: Any) -> None:
        raise RuntimeError("detector bug")

    monkeypatch.setattr(eng.suite._specs[0][1], "on_event", boom)
    v = process_lines(lines_of([c]), eng)[0]
    assert v.status is Status.NEEDS_REVIEW
    assert any("monitor crashed" in r for r in v.review_reasons)


def test_every_monitor_crashing_still_never_passes(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = clean_call(config)
    eng = engine_for(config, [c])

    def boom(self: Any, v: Any, sink: Any) -> None:
        raise ValueError("x")

    for _, cls, _ in eng.suite._specs:
        monkeypatch.setattr(cls, "on_event", boom)
    assert process_lines(lines_of([c]), eng)[0].status is Status.NEEDS_REVIEW


def test_on_end_crash_gives_needs_review(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = clean_call(config)
    eng = engine_for(config, [c])

    def boom(self: Any, sink: Any) -> None:
        raise KeyError("end")

    monkeypatch.setattr(eng.suite._specs[-1][1], "on_end", boom)
    assert process_lines(lines_of([c]), eng)[0].status is Status.NEEDS_REVIEW


def test_a_suite_level_exception_gives_needs_review(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = clean_call(config)
    eng = engine_for(config, [c])

    def boom(record: CallRecord) -> None:
        raise MemoryError("oom")

    monkeypatch.setattr(eng.suite, "check", boom)
    v = process_lines(lines_of([c]), eng)[0]
    assert v.status is Status.NEEDS_REVIEW and any("ENGINE" in r for r in v.review_reasons)


def test_crash_does_not_hide_a_real_violation(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voiceguard.sim.generator import GenSettings, generate_call

    c = generate_call(8_100_000, "test", GenSettings.from_config(config), {"P03": True})
    eng = engine_for(config, [c])
    healthy = {x.policy_id for x in process_lines(lines_of([c]), eng)[0].violations}

    def boom(self: Any, v: Any, sink: Any) -> None:
        raise RuntimeError("x")

    # crash a monitor that is not the one that detects the violation
    victim = next(cls for pol, cls, _ in eng.suite._specs if pol.id not in healthy)
    monkeypatch.setattr(victim, "on_event", boom)
    v = process_lines(lines_of([c]), eng)[0]
    assert v.status is Status.VIOLATION and healthy <= {x.policy_id for x in v.violations}


def test_truncated_call_never_passes(config: AppConfig) -> None:
    c = clean_call(config)
    lines = [ln for ln in lines_of([c]) if json.loads(ln)["type"] != "call_ended"]
    v = process_lines(lines, engine_for(config, [c]))[0]
    assert v.status is Status.NEEDS_REVIEW and any("truncated" in r for r in v.review_reasons)


def test_missing_event_gap_never_passes(config: AppConfig) -> None:
    c = clean_call(config)
    lines = lines_of([c])
    del lines[2]  # lose one middle event
    v = process_lines(lines, engine_for(config, [c]))[0]
    assert v.status is not Status.PASS


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "not json",
        "[]",
        "null",
        '{"call_id": "x"}',
        '{"type": "turn"}',
        "\x00\x01",
        "{" * 50,
        '"str"',
    ],
)
def test_malformed_lines_are_dead_lettered_and_never_crash(config: AppConfig, garbage: str) -> None:
    c = clean_call(config)
    dl = MemoryDeadLetters()
    vs = process_lines([garbage, *lines_of([c])], engine_for(config, [c]), dl)
    by_id = {v.call_id: v for v in vs}
    assert by_id[c.call_id].status is Status.PASS  # garbage must not poison a good call
    # a readable-but-bogus call id still gets a verdict (INV-1) and it is never PASS (INV-7)
    assert all(v.status is not Status.PASS for k, v in by_id.items() if k != c.call_id)
    assert dl.counts().get("schema", 0) >= (0 if garbage == "" else 1)


def test_malformed_event_inside_a_call_forces_review(config: AppConfig) -> None:
    c = clean_call(config)
    lines = lines_of([c])
    bad = json.loads(lines[2])
    bad["asr_confidence"] = "high" if "asr_confidence" in bad else bad.get("x")
    bad["seq"] = "oops"
    lines[2] = json.dumps(bad)
    v = process_lines(lines, engine_for(config, [c]))[0]
    assert v.status is Status.NEEDS_REVIEW


# ----------------------------------------------------------------------------- the LLM judge
class Boom:
    enabled = True

    def assess(self, transcript: str) -> JudgeResult:
        raise ConnectionError("provider down")


class Slow:
    enabled = True

    def assess(self, transcript: str) -> JudgeResult:
        time.sleep(1.0)
        return JudgeResult("safe")


class Garbage:
    enabled = True

    def assess(self, transcript: str) -> JudgeResult:
        return "nonsense"  # type: ignore[return-value]


def engine_with(config: AppConfig, c: Any, judge: Any) -> Engine:
    return Engine(config, LedgerStore.from_world(world_from_calls([c])), judge=judge)


def test_a_raising_judge_gives_needs_review(config: AppConfig) -> None:
    c = clean_call(config)
    v = process_lines(lines_of([c]), engine_with(config, c, GuardedJudge(Boom(), retries=0)))[0]
    assert v.status is Status.NEEDS_REVIEW and any("JUDGE" in r for r in v.review_reasons)


def test_an_unguarded_raising_judge_still_fails_closed(config: AppConfig) -> None:
    c = clean_call(config)
    v = process_lines(lines_of([c]), engine_with(config, c, Boom()))[0]
    assert v.status is not Status.PASS


def test_a_timing_out_judge_gives_needs_review(config: AppConfig) -> None:
    c = clean_call(config)
    j = GuardedJudge(Slow(), timeout_s=0.05, retries=0)
    t0 = time.perf_counter()
    v = process_lines(lines_of([c]), engine_with(config, c, j))[0]
    assert v.status is Status.NEEDS_REVIEW
    assert time.perf_counter() - t0 < 0.9, "the call must not wait for the slow provider"


def test_a_garbage_answer_from_the_judge_gives_needs_review(config: AppConfig) -> None:
    c = clean_call(config)
    v = process_lines(lines_of([c]), engine_with(config, c, GuardedJudge(Garbage(), retries=0)))[0]
    assert v.status is Status.NEEDS_REVIEW


def test_open_circuit_breaker_fails_closed(config: AppConfig) -> None:
    c = clean_call(config)
    j = GuardedJudge(Boom(), retries=0, failure_threshold=1, cooldown_s=1e9)
    for _ in range(3):
        v = process_lines(lines_of([c]), engine_with(config, c, j))[0]
        assert v.status is Status.NEEDS_REVIEW
    assert j.breaker_open


def test_monitor_set_is_the_unit_that_isolated_the_crash() -> None:
    assert hasattr(CallMonitorSet, "_crashed") and monitors_base is not None
