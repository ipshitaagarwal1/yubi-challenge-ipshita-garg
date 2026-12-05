"""Run every monitor over generated calls and compare with the generator's ground truth.

Deterministic-only monitors must find every non-semantic violation (recall 1.0) and flag nothing
the generator did not label (precision 1.0). The generator's paraphrase / semantic-only labels are
*expected* misses here: they exist so the Phase 7 classifier has something to do.

Three data sources: the committed development sample, and fresh calls from the test and holdout
seed ranges at indices that no one has tuned against (the held-out ``corporate`` template
family appears in all of them).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from voiceguard.config.schema import AppConfig
from voiceguard.models import CallRecord
from voiceguard.monitors import MonitorSuite
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import load_world, read_events, read_truth, world_from_calls
from voiceguard.sim.generator import GenSettings, GroundTruth, generate_split

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample"
FRESH_START = 100_000  # far beyond any index used while developing


def evaluate(
    suite: MonitorSuite, calls: dict[str, list], truth: dict[str, GroundTruth]
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str], dict[str, int]]:
    fp: dict[str, list[str]] = defaultdict(list)
    fn: dict[str, list[str]] = defaultdict(list)
    crashes: list[str] = []
    wrong_turn: dict[str, int] = defaultdict(int)
    for cid, evs in calls.items():
        res = suite.check(CallRecord(call_id=cid, events=tuple(sorted(evs, key=lambda e: e.seq))))
        crashes += [f.reason for f in res.flags if "crashed" in f.reason]
        gt = truth[cid]
        want = {v.policy_id for v in gt.violations if not v.semantic_only}
        sem = {v.policy_id for v in gt.violations if v.semantic_only}
        got = {v.policy_id for v in res.violations}
        for p in got - want - sem:
            fp[p].append(cid)
        for p in want - got:
            fn[p].append(cid)
        for p in want & got:  # evidence must point at a labelled turn
            labelled = {
                s for v in gt.violations if v.policy_id == p for s in (v.turn_seq, *v.extra_seqs)
            }
            cited = {e.turn_seq for v in res.violations if v.policy_id == p for e in v.evidence}
            if any(v.source == "turn_text" for v in gt.violations if v.policy_id == p) and not (
                labelled & cited
            ):
                wrong_turn[p] += 1
    return fp, fn, crashes, wrong_turn


def check(config: AppConfig, calls_events: dict[str, list], truth, store: LedgerStore) -> None:
    fp, fn, crashes, wrong_turn = evaluate(MonitorSuite(config, store), calls_events, truth)
    assert not crashes, crashes[:3]
    assert not fp, {p: ids[:3] for p, ids in fp.items()}
    assert not fn, {p: ids[:3] for p, ids in fn.items()}
    assert not wrong_turn, dict(wrong_turn)


def test_committed_sample(config: AppConfig) -> None:
    calls: dict[str, list] = defaultdict(list)
    for e in read_events(SAMPLE / "events.jsonl.gz"):
        calls[e.call_id].append(e)
    store = LedgerStore.from_world(load_world(SAMPLE / "world.json"))
    check(config, calls, read_truth(SAMPLE / "truth.jsonl.gz"), store)


@pytest.mark.parametrize("split", ["test", "holdout"])
def test_fresh_unseen_indices(config: AppConfig, gen_settings: GenSettings, split: str) -> None:
    generated = list(generate_split(split, 400, gen_settings, start=FRESH_START))
    calls = {g.call_id: list(g.events) for g in generated}
    truth = {g.call_id: g.truth for g in generated}
    check(config, calls, truth, LedgerStore.from_world(world_from_calls(generated)))
    assert any(g.truth.family == "corporate" for g in generated) or split == "test"


def test_pii_evidence_never_contains_a_full_identifier(
    config: AppConfig, gen_settings: GenSettings
) -> None:
    """INV-12 flavour: whatever the leak looked like, the serialised violation is masked."""
    import re

    from voiceguard.sim.generator import generate_call

    gens = [
        g
        for g in (
            generate_call(7_000_000 + i, "test", gen_settings, plan={"P06": True})
            for i in range(150)
        )
    ]
    suite = MonitorSuite(config, LedgerStore.from_world(world_from_calls(gens)))
    seen = 0
    for g in gens:
        res = suite.check(CallRecord(call_id=g.call_id, events=tuple(g.events)))
        for v in (v for v in res.violations if v.policy_id == "P06"):
            seen += 1
            dumped = v.model_dump_json()
            assert not re.search(r"\d{5,}", dumped), dumped  # no long digit runs survive
            for e in v.evidence:
                assert sum(c.isalnum() and c != "X" for c in e.text) <= 4, e.text
    assert seen >= 100
