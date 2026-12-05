import json
from itertools import pairwise

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard.config.schema import IngestConfig
from voiceguard.ingest import Ingestor, MemoryDeadLetters, SqliteDeadLetters
from voiceguard.models import CallEnded, CallRecord, CallStarted, Turn


def started(cid: str = "c1", seq: int = 0) -> dict[str, object]:
    return {
        "type": "call_started", "call_id": cid, "seq": seq, "agent_id": "a", "customer_id": "u",
        "phone": "+910000000000", "timezone": "Asia/Kolkata", "campaign": "x",
        "start_ts": "2026-01-05T10:00:00+05:30",
    }  # fmt: skip


def turn(cid: str, seq: int, text: str = "hello") -> dict[str, object]:
    return {
        "type": "turn", "call_id": cid, "seq": seq, "speaker": "agent", "text": text,
        "asr_confidence": 0.9, "start_ms": seq * 10, "end_ms": seq * 10 + 5,
    }  # fmt: skip


def ended(cid: str, seq: int) -> dict[str, object]:
    return {
        "type": "call_ended",
        "call_id": cid,
        "seq": seq,
        "reason": "completed",
        "duration_ms": 9,
    }


def mk(
    window: int = 8, max_open: int = 100, idle: int = 1000
) -> tuple[Ingestor, MemoryDeadLetters]:
    dl = MemoryDeadLetters()
    cfg = IngestConfig(reorder_window=window, idle_timeout_ms=idle, max_open_calls=max_open)
    return Ingestor(cfg, dl), dl


def run(ing: Ingestor, raws: list[object]) -> list[CallRecord]:
    done: list[CallRecord] = []
    for r in raws:
        done += ing.feed(r).finished  # type: ignore[arg-type]
    done += ing.close_all()
    return done


def full(cid: str = "c1", n: int = 4) -> list[dict[str, object]]:
    return [started(cid), *[turn(cid, i) for i in range(1, n)], ended(cid, n)]


def test_in_order_clean() -> None:
    ing, dl = mk()
    (rec,) = run(ing, list(full()))
    assert rec.complete and not rec.truncated and rec.gaps == () and rec.corrupt_events == 0
    assert [e.seq for e in rec.events] == [0, 1, 2, 3, 4]
    assert isinstance(rec.events[0], CallStarted) and isinstance(rec.events[-1], CallEnded)
    assert dl.counts() == {}


def test_out_of_order_within_window_is_reordered() -> None:
    ing, _ = mk()
    evs = full()
    evs[1], evs[3] = evs[3], evs[1]
    (rec,) = run(ing, evs)
    assert rec.complete and [e.seq for e in rec.events] == [0, 1, 2, 3, 4]


def test_duplicate_is_dropped_silently_and_conflict_dead_lettered() -> None:
    ing, dl = mk()
    evs = full()
    evs.insert(3, evs[2])  # identical duplicate
    evs.insert(5, turn("c1", 1, "different"))  # conflicting copy of seq 1
    (rec,) = run(ing, evs)
    assert rec.complete and len(rec.events) == 5
    assert ing.stats["duplicates"] >= 1
    # seq 1 arrived twice with different text after being released: a late duplicate is
    # dropped as a duplicate (it is below next_seq), never merged into the record.
    assert dl.counts() == {}


def test_conflicting_duplicate_of_pending_event() -> None:
    ing, dl = mk()
    ing.feed(started())
    ing.feed(turn("c1", 2, "a"))  # pending (seq 1 missing)
    ing.feed(turn("c1", 2, "b"))  # conflicts with the pending one
    assert dl.counts() == {"conflicting_duplicate": 1}


def test_gap_marks_record_incomplete() -> None:
    ing, _ = mk()
    evs = full()
    del evs[2]  # seq 2 never arrives
    (rec,) = run(ing, evs)
    assert not rec.complete and rec.gaps == ((2, 2),)


def test_gap_when_window_overflows_before_end() -> None:
    ing, _ = mk(window=2)
    raws = [started(), turn("c1", 5), turn("c1", 6), turn("c1", 7), ended("c1", 8)]
    (rec,) = run(ing, raws)
    assert rec.gaps == ((1, 4),)
    assert [e.seq for e in rec.events] == [0, 5, 6, 7, 8]


def test_late_event_after_gap_is_dead_lettered() -> None:
    ing, dl = mk(window=1)
    for r in [started(), turn("c1", 3), turn("c1", 4)]:
        ing.feed(r)
    ing.feed(turn("c1", 1))
    assert dl.counts() == {"late_after_gap": 1}


def test_malformed_without_call_id_is_dead_lettered_only() -> None:
    ing, dl = mk()
    out = ing.feed("{not json")
    assert out.events == [] and ing.open_calls == 0
    assert dl.counts() == {"schema": 1}
    assert ing.feed(b"\xff\xfe").events == []
    assert ing.feed({"type": "mystery"}).events == []
    assert dl.counts() == {"schema": 3}


def test_malformed_with_ids_leaves_a_gap_so_call_cannot_pass_clean() -> None:
    ing, dl = mk()
    bad = turn("c1", 2)
    bad["asr_confidence"] = 7  # out of range
    evs = [started(), turn("c1", 1), bad, turn("c1", 3), ended("c1", 4)]
    (rec,) = run(ing, evs)
    assert rec.gaps == ((2, 2),) and rec.corrupt_events == 1 and not rec.complete
    assert dl.counts() == {"schema": 1}


def test_event_after_end_rejected() -> None:
    ing, dl = mk()
    evs = full()
    out = [ing.feed(r) for r in evs]
    assert out[-1].finished and ing.open_calls == 0
    ing.feed(turn("c1", 9))  # straggler for a finished call: dead-lettered, no ghost record
    assert ing.open_calls == 0 and dl.counts() == {"after_close": 1}


def test_events_after_end_inside_same_assembler_are_rejected() -> None:
    ing, dl = mk()
    ing.feed(started())
    ing.feed(turn("c1", 3))  # pending, later than the end
    ing.feed(ended("c1", 2))  # pending too: seq 1 still missing
    res = ing.feed(turn("c1", 1))  # fills the hole, releases 1 and 2, then 3 is after_end
    assert [r.call_id for r in res.finished] == ["c1"]
    assert dl.counts() == {"after_end": 1}


def test_truncated_on_close_all() -> None:
    ing, _ = mk()
    ing.feed(started())
    ing.feed(turn("c1", 1))
    (rec,) = ing.close_all()
    assert rec.truncated and not rec.complete and len(rec.events) == 2


def test_idle_expiry() -> None:
    ing, _ = mk(idle=1000)
    ing.feed(started("a"), now_ms=0)
    ing.feed(started("b"), now_ms=900)
    assert ing.expire_idle(500) == []
    (rec,) = ing.expire_idle(1000)
    assert rec.call_id == "a" and rec.truncated
    assert ing.open_calls == 1


def test_lru_eviction_bounds_memory() -> None:
    ing, _ = mk(max_open=3)
    finished: list[CallRecord] = []
    for i in range(10):
        finished += ing.feed(started(f"c{i}")).finished
    assert ing.open_calls == 3 and len(finished) == 7
    assert all(r.truncated for r in finished) and ing.stats["evicted"] == 7


def test_sqlite_dead_letters(tmp_path) -> None:  # type: ignore[no-untyped-def]
    sink = SqliteDeadLetters(tmp_path / "dl.db")
    ing = Ingestor(IngestConfig(), sink)
    ing.feed("garbage")
    ing.feed(json.dumps({"call_id": "x"}))
    assert sink.counts() == {"schema": 2}
    sink.close()


@settings(max_examples=60, deadline=None)
@given(st.randoms(use_true_random=False), st.integers(0, 10))
def test_permutation_and_duplicates_give_identical_record(rnd, n_dups) -> None:  # type: ignore[no-untyped-def]
    base = full("c1", 12)
    want, _ = mk(window=64)
    (clean,) = run(want, list(base))
    shuffled = list(base) + [rnd.choice(base) for _ in range(n_dups)]
    # Keep the permutation within the reorder window (<= 13 events < 64).
    rnd.shuffle(shuffled)
    got, _ = mk(window=64)
    # call_ended may arrive before later seqs; those are legitimately after_end only if seq>ended.
    (rec,) = run(got, shuffled)
    assert rec == clean
    assert all(a.seq < b.seq for a, b in pairwise(rec.events))


def test_turn_type_exposed() -> None:
    assert Turn.model_fields["speaker"] is not None
