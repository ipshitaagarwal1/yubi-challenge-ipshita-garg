"""INV-5 Zero false negatives on injected CRITICAL violations (deterministic detectors).

For every CRITICAL policy in the *live config* (so a newly added CRITICAL policy is covered
automatically), force a violation with the generator and require the verdict to contain it.
Labels the generator marks ``semantic_only`` (paraphrases built to evade lexicons) are excluded:
those are the classifier's job and are reported separately in Phase 7.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.models import Severity
from voiceguard.pipeline import process_lines
from voiceguard.sim.generator import GenSettings, generate_call

from .helpers import INV_SEED_BASE, PROFILE, engine_for, lines_of


def critical_ids(cfg: AppConfig) -> list[str]:
    return [p.id for p in cfg.policies if p.severity is Severity.CRITICAL and p.enabled]


def test_there_are_critical_policies_to_check(config: AppConfig) -> None:
    assert len(critical_ids(config)) >= 6


@pytest.mark.parametrize("split", ["test", "holdout"])
def test_every_injected_critical_violation_is_caught(config: AppConfig, split: str) -> None:
    settings = GenSettings.from_config(config)
    missed: list[str] = []
    deterministic = 0
    for pid in critical_ids(config):
        for i in range(120):
            call = generate_call(INV_SEED_BASE + 50_000 + i, split, settings, {pid: True})
            hard = [v for v in call.truth.violations if v.policy_id == pid and not v.semantic_only]
            if not hard:
                continue
            deterministic += 1
            got = process_lines(lines_of([call]), engine_for(config, [call]))[0]
            if pid not in {v.policy_id for v in got.violations}:
                missed.append(f"{pid}:{call.call_id}")
    assert deterministic > 600, "too few deterministic injections: the test would be vacuous"
    assert not missed, missed[:5]


@PROFILE
@given(seed=st.integers(0, 10**6), which=st.integers(0, 50))
def test_random_seeds_and_policies(seed: int, which: int, config: AppConfig) -> None:
    ids = critical_ids(config)
    pid = ids[which % len(ids)]
    call = generate_call(
        INV_SEED_BASE + 900_000 + seed, "test", GenSettings.from_config(config), {pid: True}
    )
    if not [v for v in call.truth.violations if v.policy_id == pid and not v.semantic_only]:
        return
    got = process_lines(lines_of([call]), engine_for(config, [call]))[0]
    assert pid in {v.policy_id for v in got.violations}
