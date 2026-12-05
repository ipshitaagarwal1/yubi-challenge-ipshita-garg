"""INV-2 Idempotency and INV-3 Order independence."""

from __future__ import annotations

import random

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.pipeline import process_lines

from .helpers import PROFILE, canon, engine_for, gen_calls, lines_of, shuffled, without_end

SEEDS = st.lists(st.integers(0, 10**5), min_size=1, max_size=8, unique=True)


@PROFILE
@given(seeds=SEEDS, rnd_seed=st.integers(0, 2**31), n_dups=st.integers(0, 40))
def test_inv02_replays_and_random_duplicates_change_nothing(
    seeds: list[int], rnd_seed: int, n_dups: int, config: AppConfig
) -> None:
    calls = gen_calls(config, seeds)
    truncated = {i for i in range(len(calls)) if i % 3 == 0}  # include unfinished calls
    base = without_end(calls, truncated)
    eng = engine_for(config, calls)
    once = canon(process_lines(base, eng))
    assert canon(process_lines(base + base, eng)) == once  # replayed twice
    assert canon(process_lines(base * 3, eng)) == once  # three times
    rnd = random.Random(rnd_seed)
    noisy = list(base)
    for _ in range(n_dups):
        noisy.insert(rnd.randrange(len(noisy) + 1), rnd.choice(base))
    assert canon(process_lines(noisy, eng)) == once  # duplicates anywhere


@PROFILE
@given(seeds=SEEDS, rnd_seed=st.integers(0, 2**31))
def test_inv03_any_arrival_order_inside_the_window_gives_identical_verdicts(
    seeds: list[int], rnd_seed: int, config: AppConfig
) -> None:
    calls = gen_calls(config, seeds)
    lines = lines_of(calls)
    assert max(len(c.events) for c in calls) < config.ingest.reorder_window
    eng = engine_for(config, calls)
    want = canon(process_lines(lines, eng))
    assert canon(process_lines(shuffled(lines, rnd_seed), eng)) == want
    assert canon(process_lines(list(reversed(lines)), eng)) == want


@PROFILE
@given(seeds=SEEDS, rnd_seed=st.integers(0, 2**31))
def test_inv03_order_independence_also_holds_for_truncated_calls(
    seeds: list[int], rnd_seed: int, config: AppConfig
) -> None:
    calls = gen_calls(config, seeds)
    lines = without_end(calls, set(range(len(calls))))
    eng = engine_for(config, calls)
    assert canon(process_lines(shuffled(lines, rnd_seed), eng)) == canon(process_lines(lines, eng))
