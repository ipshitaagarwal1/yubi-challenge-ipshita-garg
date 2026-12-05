"""INV-10 Evidence validity: every violation's evidence points at real text in the transcript."""

from __future__ import annotations

from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.models import ToolCall, Turn, Verdict
from voiceguard.pipeline import process_lines
from voiceguard.sim.generator import GenSettings, generate_call

from .helpers import INV_SEED_BASE, PROFILE, engine_for, lines_of


def check_evidence(call: Any, verdict: Verdict) -> int:
    by_seq = {e.seq: e for e in call.events}
    n = 0
    for v in verdict.violations:
        for ev in v.evidence:
            n += 1
            assert ev.turn_seq in by_seq, f"{v.policy_id}: evidence seq {ev.turn_seq} not in call"
            src = by_seq[ev.turn_seq]
            if ev.source == "turn_text":
                assert isinstance(src, Turn), f"{v.policy_id}: text evidence on a non-turn"
                assert 0 <= ev.start < ev.end <= len(src.text), (v.policy_id, ev.start, ev.end)
                real = src.text[ev.start : ev.end]
                if v.policy_id == "P06":  # PII evidence is masked: same length, last 4 kept
                    assert len(ev.text) == len(real)
                    keep = [i for i, c in enumerate(real) if c.isalnum()][-4:]
                    for i, (r, m) in enumerate(zip(real, ev.text, strict=True)):
                        assert (
                            m == r
                            if (i in keep or not r.isalnum())
                            else not m.isalnum() or m == "X"
                        )
                    assert ev.text != real or len(real) <= 4
                else:
                    assert ev.text == real, f"{v.policy_id}: {ev.text!r} != {real!r}"
            elif ev.source == "tool_call":
                assert isinstance(src, ToolCall)
            else:  # call_meta: points at call_started with an explanatory note
                assert ev.note
    return n


def test_every_violation_in_every_policy_has_valid_evidence(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    total = 0
    for pid in [p.id for p in config.policies if p.enabled]:
        for i in range(25):
            call = generate_call(INV_SEED_BASE + 400_000 + i, "test", s, {pid: True})
            vs = process_lines(lines_of([call]), engine_for(config, [call]))
            total += check_evidence(call, vs[0])
    assert total > 300


def test_evidence_valid_on_the_holdout_family_too(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    total = 0
    for i in range(80):
        call = generate_call(INV_SEED_BASE + 500_000 + i, "holdout", s, None)
        vs = process_lines(lines_of([call]), engine_for(config, [call]))
        total += check_evidence(call, vs[0])
    assert total > 0


@PROFILE
@given(seed=st.integers(0, 10**6))
def test_random_calls_have_valid_evidence(seed: int, config: AppConfig) -> None:
    call = generate_call(INV_SEED_BASE + 600_000 + seed, "test", GenSettings.from_config(config))
    vs = process_lines(lines_of([call]), engine_for(config, [call]))
    check_evidence(call, vs[0])


def test_pii_evidence_never_contains_the_full_number(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    seen = 0
    for i in range(40):
        call = generate_call(INV_SEED_BASE + 410_000 + i, "test", s, {"P06": True})
        v = process_lines(lines_of([call]), engine_for(config, [call]))[0]
        for viol in v.violations:
            if viol.policy_id != "P06":
                continue
            for ev in viol.evidence:
                digits = [c for c in ev.text if c.isdigit()]
                assert len(digits) <= 4, f"unmasked PII leaked into the audit trail: {ev.text!r}"
                seen += 1
    assert seen > 10
