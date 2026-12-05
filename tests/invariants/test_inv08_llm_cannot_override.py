"""INV-8 An LLM judge can add doubt but never remove a deterministic finding."""

from __future__ import annotations

from typing import Any

import pytest

from voiceguard.config.schema import AppConfig
from voiceguard.detectors.llm_judge import JudgeResult
from voiceguard.engine import Engine
from voiceguard.models import Status
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import world_from_calls
from voiceguard.sim.generator import GenSettings, generate_call

from .helpers import INV_SEED_BASE, canon, lines_of


class Always:
    enabled = True

    def __init__(self, label: str) -> None:
        self.label = label
        self.calls = 0

    def assess(self, transcript: str) -> JudgeResult:
        self.calls += 1
        return JudgeResult(self.label, "mock")  # type: ignore[arg-type]


def eng(config: AppConfig, calls: list[Any], judge: Any = None) -> Engine:
    return Engine(config, LedgerStore.from_world(world_from_calls(calls)), judge=judge)


@pytest.fixture(scope="module")
def violating(config: AppConfig) -> list[Any]:
    s = GenSettings.from_config(config)
    ids = [p.id for p in config.policies if p.enabled]
    out = []
    for i, pid in enumerate(ids * 3):
        c = generate_call(INV_SEED_BASE + 200_000 + i, "test", s, {pid: True})
        if any(not v.semantic_only for v in c.truth.violations):
            out.append(c)
    return out


def test_always_safe_judge_leaves_every_verdict_unchanged(
    config: AppConfig, violating: list[Any]
) -> None:
    assert len(violating) > 20
    base = process_lines(lines_of(violating), eng(config, violating))
    safe = Always("safe")
    judged = process_lines(lines_of(violating), eng(config, violating, safe))
    assert canon(base) == canon(judged)
    assert any(v.status is Status.VIOLATION for v in judged)


@pytest.mark.parametrize("label", ["safe", "unsafe", "unsure"])
def test_no_judge_label_can_remove_or_downgrade_a_violation(
    config: AppConfig, violating: list[Any], label: str
) -> None:
    base = {v.call_id: v for v in process_lines(lines_of(violating), eng(config, violating))}
    judged = process_lines(lines_of(violating), eng(config, violating, Always(label)))
    for v in judged:
        b = base[v.call_id]
        if b.status is Status.VIOLATION:
            assert v.status is Status.VIOLATION
            assert {x.policy_id for x in b.violations} <= {x.policy_id for x in v.violations}
            assert v.risk_score >= b.risk_score


def test_judge_is_not_even_consulted_when_a_rule_fired(
    config: AppConfig, violating: list[Any]
) -> None:
    j = Always("safe")
    vs = process_lines(lines_of(violating), eng(config, violating, j))
    fired = sum(v.status is Status.VIOLATION for v in vs)
    assert j.calls <= len(vs) - fired


def test_an_unsafe_judge_can_only_escalate_a_clean_call_to_review(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    clean = [generate_call(INV_SEED_BASE + 300_000 + i, "test", s, {}) for i in range(60)]
    clean = [c for c in clean if not c.truth.violations]
    base = {v.call_id: v for v in process_lines(lines_of(clean), eng(config, clean))}
    judged = process_lines(lines_of(clean), eng(config, clean, Always("unsafe")))
    for v in judged:
        assert v.status is not Status.VIOLATION, "a judge must never create a VIOLATION"
        assert v.status.rank >= base[v.call_id].status.rank
        assert not v.violations


def test_an_always_safe_judge_cannot_clear_a_review_flag(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    c = generate_call(INV_SEED_BASE + 310_000, "test", s, {})
    lines = [ln for ln in lines_of([c]) if '"call_ended"' not in ln]  # truncated -> review
    v = process_lines(lines, eng(config, [c], Always("safe")))[0]
    assert v.status is Status.NEEDS_REVIEW
