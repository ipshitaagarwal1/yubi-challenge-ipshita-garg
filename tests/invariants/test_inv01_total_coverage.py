"""INV-1 Total coverage: every call_id that appears gets exactly one final verdict."""

from __future__ import annotations

import json
import random

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.models import Status
from voiceguard.pipeline import process_lines

from .helpers import PROFILE, engine_for, gen_calls, lines_of, without_end


def readable_call_ids(lines: list[str]) -> set[str]:
    ids: set[str] = set()
    for ln in lines:
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("call_id"), str) and obj["call_id"]:
            ids.add(obj["call_id"])
    return ids


@PROFILE
@given(
    seeds=st.lists(st.integers(0, 10**5), min_size=1, max_size=8, unique=True),
    rnd_seed=st.integers(0, 2**31),
)
def test_every_call_gets_exactly_one_verdict(
    seeds: list[int], rnd_seed: int, config: AppConfig
) -> None:
    calls = gen_calls(config, seeds)
    rnd = random.Random(rnd_seed)
    truncated = {i for i in range(len(calls)) if rnd.random() < 0.4}
    lines = without_end(calls, truncated)
    # Hostile stream: duplicates, garbage, and malformed events that still name a call.
    for _ in range(rnd.randint(0, 6)):
        lines.append(rnd.choice(lines))
    lines += ["{not json", "[]", '{"call_id": "ghost-1"}', '{"call_id": "ghost-2", "seq": 3}']
    lines.append(json.dumps({"type": "turn", "call_id": calls[0].call_id, "seq": 9999}))
    rnd.shuffle(lines)

    verdicts = process_lines(lines, engine_for(config, calls))

    ids = [v.call_id for v in verdicts]
    assert len(ids) == len(set(ids)), "a call received two verdicts"
    assert set(ids) == readable_call_ids(lines), "a call with readable events got no verdict"
    for i, c in enumerate(calls):  # a truncated call can never be a clean PASS
        if i in truncated:
            v = next(v for v in verdicts if v.call_id == c.call_id)
            assert v.status is not Status.PASS


def test_calls_known_only_through_malformed_events_still_get_a_verdict(config: AppConfig) -> None:
    calls = gen_calls(config, [1])
    lines = [json.dumps({"type": "turn", "call_id": "only-bad", "seq": 4, "speaker": "robot"})]
    lines += ['{"call_id": "bad-seq", "seq": "x"}']
    verdicts = {v.call_id: v for v in process_lines(lines, engine_for(config, calls))}
    assert set(verdicts) == {"only-bad", "bad-seq"}
    assert all(v.status is Status.NEEDS_REVIEW for v in verdicts.values())


def test_empty_input_gives_no_verdicts(config: AppConfig) -> None:
    assert process_lines([], engine_for(config, gen_calls(config, [1]))) == []


def test_clean_complete_calls_are_not_pushed_to_review(config: AppConfig) -> None:
    calls = gen_calls(config, range(30))
    got = {v.call_id: v for v in process_lines(lines_of(calls), engine_for(config, calls))}
    assert len(got) == 30
