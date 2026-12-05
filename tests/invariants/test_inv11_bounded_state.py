"""INV-11 Bounded state: per-call monitor memory is O(1) in call length; total <= open calls."""

from __future__ import annotations

import sys
from collections import deque
from typing import Any

from voiceguard.config.schema import AppConfig
from voiceguard.ingest.deadletter import MemoryDeadLetters
from voiceguard.ingest.ingestor import Ingestor
from voiceguard.models import CallEnded, CallStarted, Event, Turn
from voiceguard.normalize.text import normalize

from .helpers import engine_for, gen_calls

SHARED = {"shared", "ctx", "policy", "p", "cfg", "store", "scorer", "pid"}
BENIGN = [
    "Namaste, main Aurora Finance se bol raha hoon.",
    "Aapka din shubh ho, kya aap abhi baat kar sakte hain?",
    "Thank you for confirming. Is there anything else I can help you with today?",
    "ji haan, main samajh gaya. Main kal tak dekhta hoon.",
    "Okay, I will note that down for our records.",
]


def deep_size(obj: Any, seen: set[int] | None = None) -> int:
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset, deque)):
        size += sum(deep_size(i, seen) for i in obj)
    elif hasattr(obj, "__dict__"):
        size += deep_size(vars(obj), seen)
    elif hasattr(obj, "__slots__"):
        size += sum(deep_size(getattr(obj, s, None), seen) for s in obj.__slots__)
    return size


def monitor_state(cms: Any) -> int:
    """Bytes owned by one call's monitors + sink (shared compiled tables excluded)."""
    total = deep_size(cms.sink)
    for m in cms.monitors:
        total += deep_size({k: v for k, v in vars(m).items() if k not in SHARED})
    return total


def long_call(config: AppConfig, n_turns: int, texts: list[str]) -> list[Event]:
    (base,) = gen_calls(config, [3])
    start = next(e for e in base.events if isinstance(e, CallStarted))
    tmpl = next(e for e in base.events if isinstance(e, Turn) and e.speaker == "agent")
    end = next(e for e in base.events if isinstance(e, CallEnded))
    evs: list[Event] = [start.model_copy(update={"seq": 0})]
    t = 0
    for i in range(n_turns):
        who = "agent" if i % 2 == 0 else "customer"
        evs.append(
            tmpl.model_copy(
                update={
                    "seq": i + 1,
                    "speaker": who,
                    "text": texts[i % len(texts)],
                    "asr_confidence": 0.95,
                    "start_ms": t,
                    "end_ms": t + 1000,
                }
            )
        )
        t += 1500
    evs.append(end.model_copy(update={"seq": n_turns + 1}))
    return evs


def feed_all(config: AppConfig, events: list[Event]) -> Any:
    (base,) = gen_calls(config, [3])
    cms = engine_for(config, [base]).suite.new_call()
    for e in events:
        cms.feed(e)
    return cms


def test_monitor_memory_does_not_grow_with_call_length(config: AppConfig) -> None:
    small = monitor_state(feed_all(config, long_call(config, 200, BENIGN)))
    big = monitor_state(feed_all(config, long_call(config, 20_000, BENIGN)))
    assert big <= small * 1.5 + 4096, f"state grew with call length: {small} -> {big} bytes"


def test_three_hour_call_state_is_bounded(config: AppConfig) -> None:
    # 3 hours at one turn per ~5 s = ~2,160 turns; compare to a 30 s call
    short = monitor_state(feed_all(config, long_call(config, 6, BENIGN)))
    three_hours = monitor_state(feed_all(config, long_call(config, 2_160, BENIGN)))
    assert three_hours <= short * 1.5 + 8192


def test_violating_long_call_is_capped_by_the_sink(config: AppConfig) -> None:
    threat = ["We will send the police to arrest you.", "You must pay now or face consequences."]
    cms = feed_all(config, long_call(config, 5_000, threat))
    res = cms.finish()
    cap = config.engine.model_dump().get("max_findings_per_policy", 20)
    per_policy: dict[str, int] = {}
    for v in res.violations:
        per_policy[v.policy_id] = per_policy.get(v.policy_id, 0) + 1
    assert per_policy, "expected the threat text to be flagged"
    assert max(per_policy.values()) <= max(cap, 20)
    assert monitor_state(cms) < 2_000_000
    assert sum(n for _, n in res.suppressed) > 0, "suppressed findings must still be counted"


def test_normalise_cache_is_bounded() -> None:
    info = normalize.cache_info()
    assert info.maxsize is not None and info.maxsize <= 65_536
    for i in range(info.maxsize + 500):
        normalize(f"unique turn text number {i}")
    assert normalize.cache_info().currsize <= info.maxsize


def test_ingestor_open_calls_never_exceed_the_configured_cap(config: AppConfig) -> None:
    cfg = config.ingest.model_copy(update={"max_open_calls": 25})
    ing = Ingestor(cfg, MemoryDeadLetters(), retain=False)
    peak = 0
    for i in range(400):  # 400 calls that never end
        ev = CallStarted.model_validate(_start_json(f"leak-{i}", config))
        ing.feed(ev.model_dump_json())
        peak = max(peak, ing.open_calls)
    assert peak <= 25
    assert ing.stats["evicted"] >= 375


def test_reorder_buffer_is_capped_by_the_window(config: AppConfig) -> None:
    from voiceguard.ingest.assembler import CallAssembler

    window = 8
    asm = CallAssembler("c", window, retain=False)
    (base,) = gen_calls(config, [3])
    turn = next(e for e in base.events if isinstance(e, Turn))
    peak = 0
    for seq in range(1, 5_000):  # seq 0 never arrives: worst case for buffering
        asm.push(turn.model_copy(update={"call_id": "c", "seq": seq}))
        peak = max(peak, asm.pending_count)
    assert peak <= window + 1


def test_live_assembler_retains_nothing_when_retain_is_off(config: AppConfig) -> None:
    from voiceguard.ingest.assembler import CallAssembler

    asm = CallAssembler("c", 8, retain=False)
    for e in long_call(config, 3_000, BENIGN):
        asm.push(e.model_copy(update={"call_id": "c"}))
    assert len(asm.events) == 0


def _start_json(call_id: str, config: AppConfig) -> dict[str, Any]:
    (base,) = gen_calls(config, [3])
    start = next(e for e in base.events if isinstance(e, CallStarted))
    d = start.model_dump(mode="json")
    d.update(call_id=call_id, seq=0)
    return d
