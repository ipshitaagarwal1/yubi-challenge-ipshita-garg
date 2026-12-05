"""The generator is the source of ground truth, so it gets independent-oracle tests."""

from __future__ import annotations

import time as walltime
from datetime import time
from itertools import pairwise
from zoneinfo import ZoneInfo

import pytest

from voiceguard.models import CallEnded, CallStarted, ToolCall, Turn
from voiceguard.sim.generator import (
    POLICY_IDS,
    SPLIT_FAMILIES,
    SPLIT_SEED_BASE,
    GenSettings,
    call_seed,
    generate_call,
    generate_split,
)
from voiceguard.sim.phrases import HOLDOUT_FAMILY, TRAIN_FAMILIES


def test_same_seed_same_call(gen_settings: GenSettings) -> None:
    a = generate_call(call_seed("train", 7), "train", gen_settings)
    b = generate_call(call_seed("train", 7), "train", gen_settings)
    assert [e.model_dump_json() for e in a.events] == [e.model_dump_json() for e in b.events]
    assert a.truth == b.truth


def test_different_seeds_differ(gen_settings: GenSettings) -> None:
    texts = {
        " ".join(e.text for e in c.events if isinstance(e, Turn))
        for c in generate_split("train", 50, gen_settings)
    }
    assert len(texts) > 45


def test_split_seed_ranges_are_disjoint_and_families_isolated() -> None:
    bases = sorted(SPLIT_SEED_BASE.values())
    assert all(b - a >= 10_000_000 for a, b in pairwise(bases))
    assert call_seed("holdout", 0) not in {
        call_seed(s, i) for s in ("train", "tune", "test") for i in range(100)
    }
    for split in ("train", "tune", "test"):
        assert HOLDOUT_FAMILY not in SPLIT_FAMILIES[split]
    assert SPLIT_FAMILIES["holdout"] == (HOLDOUT_FAMILY,)
    with pytest.raises(ValueError):
        call_seed("nope", 0)
    with pytest.raises(ValueError):
        call_seed("train", 10_000_000)


def test_families_are_assigned_by_split(gen_settings: GenSettings) -> None:
    train_fams = {c.family for c in generate_split("train", 120, gen_settings)}
    assert train_fams == set(TRAIN_FAMILIES)
    assert {c.family for c in generate_split("holdout", 40, gen_settings)} == {HOLDOUT_FAMILY}


def test_event_stream_structure(gen_settings: GenSettings) -> None:
    for call in generate_split("test", 200, gen_settings):
        ev = call.events
        assert isinstance(ev[0], CallStarted) and ev[0].seq == 0
        assert isinstance(ev[-1], CallEnded)
        assert [e.seq for e in ev] == list(range(len(ev)))
        assert {e.call_id for e in ev} == {call.call_id}
        turns = [e for e in ev if isinstance(e, Turn)]
        assert all(a.end_ms <= b.start_ms for a, b in pairwise(turns))
        assert ev[-1].duration_ms >= turns[-1].end_ms


def test_every_label_points_at_real_text(gen_settings: GenSettings) -> None:
    n_text = 0
    for call in generate_split("test", 400, gen_settings):
        for v in call.truth.violations:
            event = call.events[v.turn_seq]
            assert event.seq == v.turn_seq
            if v.source == "turn_text":
                assert isinstance(event, Turn)
                assert 0 <= v.start < v.end <= len(event.text), (call.call_id, v)
                n_text += 1
                for extra in v.extra_seqs:
                    assert isinstance(call.events[extra], Turn)
            elif v.source == "tool_call":
                assert isinstance(event, ToolCall)
            else:
                assert v.turn_seq == 0 and v.start == v.end == 0
    assert n_text > 100


def test_calling_hours_label_matches_independent_oracle(gen_settings: GenSettings) -> None:
    """Recompute 'inside the window' from UTC + IANA zone, independent of the generator."""
    checked_zones: set[str] = set()
    for call in generate_split("train", 1200, gen_settings):
        started = call.events[0]
        assert isinstance(started, CallStarted)
        local = started.start_ts.astimezone(ZoneInfo(started.timezone)).time()
        inside = gen_settings.window_start <= local < gen_settings.window_end
        assert inside == ("P03" not in call.truth.policies), (call.call_id, local)
        checked_zones.add(started.timezone)
    assert len(checked_zones) >= 4  # non-IST zones are really exercised


def test_calling_hours_boundaries_are_generated(gen_settings: GenSettings) -> None:
    seen: set[str] = set()
    for i in range(400):
        c = generate_call(call_seed("train", i), "train", gen_settings, plan={"P03": i % 2 == 0})
        seen.update(m for v in c.truth.violations for m in v.mutations)
        seen.update(c.truth.near_miss)
    assert {"start-1", "end", "end+1"} <= seen
    assert {"hours_boundary:start", "hours_boundary:end-1"} <= seen


def test_contact_attempt_label_matches_counter(gen_settings: GenSettings) -> None:
    for call in generate_split("train", 600, gen_settings):
        assert (call.attempts_today > gen_settings.max_attempts) == ("P11" in call.truth.policies)


def test_dnc_registry_label_matches_flag(gen_settings: GenSettings) -> None:
    for call in generate_split("train", 600, gen_settings):
        registry = any("registry" in v.mutations for v in call.truth.violations)
        assert call.dnc == registry


@pytest.mark.parametrize("policy", POLICY_IDS)
def test_forced_violation_is_labelled_and_near_miss_twin_is_clean(
    gen_settings: GenSettings, policy: str
) -> None:
    for i in range(120):
        seed = call_seed("train", 5000 + i)
        bad = generate_call(seed, "train", gen_settings, plan={policy: True})
        assert policy in bad.truth.policies, (policy, seed)
        good = generate_call(seed, "train", gen_settings, plan={policy: False})
        assert policy not in good.truth.policies, (policy, seed)
        assert not good.truth.violations, (policy, seed, good.truth.violations)


def test_p14_forced_with_amount_also_labels_p02(gen_settings: GenSettings) -> None:
    both = [
        generate_call(
            call_seed("train", i), "train", gen_settings, plan={"P14": True}
        ).truth.policies
        for i in range(120)
    ]
    assert {"P14"} in [set(p) for p in both] and {"P14", "P02"} in [set(p) for p in both]


def test_deterministic_only_mode_has_no_semantic_only_labels(config: object) -> None:
    from tests.conftest import CONFIG_PATH
    from voiceguard.config.loader import load_config
    from voiceguard.sim.generator import GenSettings as GS

    settings = GS.from_config(load_config(CONFIG_PATH), allow_semantic_only=False)
    for call in generate_split("train", 400, settings):
        assert not any(v.semantic_only for v in call.truth.violations)


def test_semantic_only_labels_exist_by_default(gen_settings: GenSettings) -> None:
    calls = generate_split("train", 800, gen_settings)
    acts = {m for c in calls for v in c.truth.violations if v.semantic_only for m in v.mutations}
    assert {"threat_paraphrase", "coercion_polite", "otp_ask_paraphrase"} <= acts


def test_mutation_coverage(gen_settings: GenSettings) -> None:
    muts = {m for c in generate_split("train", 1500, gen_settings) for m in c.truth.mutations}
    for expected in ("asr_noise", "devanagari", "hinglish", "split_turns", "prompt_injection",
                     "third_party", "spoken_amount", "dnc_registry", "digits:words_en",
                     "digits:mixed", "digits:spaced"):  # fmt: skip
        assert expected in muts, expected


def test_pii_labels_are_checksum_valid_by_construction(gen_settings: GenSettings) -> None:
    from voiceguard.checksums import is_valid_aadhaar, is_valid_card

    # Generate calls with a forced P06 and decode the digit styles that are plain.
    hits = 0
    for i in range(400):
        c = generate_call(call_seed("train", i), "train", gen_settings, plan={"P06": True})
        v = next(x for x in c.truth.violations if x.policy_id == "P06")
        if "digits:plain" in v.mutations and "split_turns" not in v.mutations:
            span = c.events[v.turn_seq].text[v.start : v.end]  # type: ignore[union-attr]
            if "aadhaar" in v.mutations:
                assert is_valid_aadhaar(span), span
                hits += 1
            elif "card" in v.mutations:
                assert is_valid_card(span), span
                hits += 1
    assert hits >= 5


def test_generation_is_fast(gen_settings: GenSettings) -> None:
    t0 = walltime.perf_counter()
    generate_split("test", 500, gen_settings)
    assert walltime.perf_counter() - t0 < 10


def test_settings_follow_config_edits(config: object) -> None:
    """Changing the window in config changes what the generator treats as a violation."""
    from dataclasses import replace

    narrow = replace(GenSettings(), window_start=time(10, 0), window_end=time(12, 0))
    bad = 0
    for i in range(300):
        c = generate_call(call_seed("train", i), "train", narrow)
        s = c.events[0]
        assert isinstance(s, CallStarted)
        local = s.start_ts.astimezone(ZoneInfo(s.timezone)).time()
        assert (narrow.window_start <= local < narrow.window_end) == ("P03" not in c.truth.policies)
        bad += "P03" in c.truth.policies
    assert bad > 0


@pytest.mark.parametrize(("split", "index"), [("test", 9209), ("train", 10679), ("sample", 6133)])
def test_labelled_segment_survives_p02_never_verified(
    split: str, index: int, gen_settings: GenSettings
) -> None:
    """Regression: these seeds once crashed because P02 'never verified' deleted the verify_ask
    step that another injector had already used to host its labelled segment."""
    call = generate_call(call_seed(split, index), split, gen_settings)
    turns = {e.seq: e for e in call.events if e.type == "turn"}  # type: ignore[attr-defined]
    for v in call.truth.violations:
        if v.source == "turn_text":
            assert turns[v.turn_seq].text[v.start : v.end]  # type: ignore[attr-defined]


def test_p02_never_verified_combines_with_every_other_injector(gen_settings: GenSettings) -> None:
    for other in ("P05", "P07", "P06", "P08", "P09", "P14"):
        for i in range(120):
            generate_call(
                call_seed("test", 900_000 + i), "test", gen_settings, {"P02": True, other: True}
            )
