"""Shared helpers for the INV-1..INV-12 suite."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from typing import Any

from hypothesis import HealthCheck, settings

from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.models import CallEnded, Turn, Verdict
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import world_from_calls
from voiceguard.sim.generator import GeneratedCall, GenSettings, generate_call

PROFILE = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

INV_SEED_BASE = 8_000_000  # inside the `test` split's range, far from every index used so far


def gen_calls(
    cfg: AppConfig, seeds: Sequence[int], split: str = "test", plan: Any = None
) -> list[GeneratedCall]:
    s = GenSettings.from_config(cfg)
    return [generate_call(INV_SEED_BASE + sd, split, s, plan) for sd in seeds]


def engine_for(cfg: AppConfig, calls: Sequence[GeneratedCall]) -> Engine:
    return Engine(cfg, LedgerStore.from_world(world_from_calls(list(calls))))


def lines_of(calls: Sequence[GeneratedCall]) -> list[str]:
    return [ev.model_dump_json() for c in calls for ev in c.events]


def canon(verdicts: Sequence[Verdict]) -> list[str]:
    return [v.canonical_json() for v in verdicts]


def without_end(calls: Sequence[GeneratedCall], which: set[int]) -> list[str]:
    """Event lines of ``calls`` where those at ``which`` indices lose their ``call_ended``."""
    out: list[str] = []
    for i, c in enumerate(calls):
        for ev in c.events:
            if i in which and isinstance(ev, CallEnded):
                continue
            out.append(ev.model_dump_json())
    return out


def insert_turn_before_end(call: GeneratedCall, text: str, speaker: str = "agent") -> list[Any]:
    """Events of ``call`` with one extra turn inserted just before ``call_ended`` (seqs shifted)."""
    events = list(call.events)
    end_idx = next((i for i, e in enumerate(events) if isinstance(e, CallEnded)), len(events))
    last_turn = next(e for e in reversed(events) if isinstance(e, Turn))
    new = last_turn.model_copy(update={"text": text, "speaker": speaker, "asr_confidence": 0.99})
    events.insert(end_idx, new)
    return [e.model_copy(update={"seq": i}) for i, e in enumerate(events)]


def shuffled(items: list[str], seed: int) -> list[str]:
    out = list(items)
    random.Random(seed).shuffle(out)
    return out


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True)
