from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.unit.test_monitors import LEDGER, CallBuilder, good
from voiceguard.audit import GENESIS, AuditLog
from voiceguard.cli import main
from voiceguard.config.schema import AppConfig
from voiceguard.detectors.llm_judge import GuardedJudge, JudgeResult
from voiceguard.engine import Engine
from voiceguard.models import CallRecord, Severity, Status
from voiceguard.pipeline import evaluate, process_lines, run_batch
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import World, world_from_calls, write_dataset
from voiceguard.sim.generator import GenSettings, generate_split


@pytest.fixture(scope="module")
def engine(config: AppConfig) -> Engine:
    world = World({"CUST-T1": LEDGER}, frozenset(), {})
    return Engine(config, LedgerStore.from_world(world))


def verdict(engine: Engine, b: CallBuilder, **kw: object):
    return engine.evaluate(CallRecord(call_id="c", events=tuple(b.events), **kw))  # type: ignore[arg-type]


def test_clean_call_passes_and_carries_config_hash(engine: Engine, config: AppConfig) -> None:
    v = verdict(engine, good().verify().agent("Thanks, goodbye.").end())
    assert v.status is Status.PASS and v.risk_score == 0 and v.config_hash == config.version_hash


def test_violation_and_risk_use_configured_weights(engine: Engine, config: AppConfig) -> None:
    v = verdict(engine, good().agent("We will send the police to arrest you.").end())
    assert v.status is Status.VIOLATION
    w = config.engine.severity_weights
    assert v.risk_score == min(sum(w[x.severity] for x in v.violations), config.engine.risk_cap)


def test_truncated_and_gappy_calls_are_never_pass(engine: Engine) -> None:
    clean = good().verify().agent("Thanks.")
    assert verdict(engine, clean, truncated=True).status is Status.NEEDS_REVIEW
    assert verdict(engine, clean.end(), gaps=((3, 4),)).status is Status.NEEDS_REVIEW
    assert verdict(engine, clean, corrupt_events=1).status is Status.NEEDS_REVIEW
    empty = engine.evaluate(CallRecord(call_id="x", events=(), gaps=((0, 0),)))
    assert empty.status is Status.NEEDS_REVIEW


def test_engine_fault_fails_closed(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_r: CallRecord) -> None:
        raise RuntimeError("x")

    monkeypatch.setattr(engine.suite, "check", boom)
    v = verdict(engine, good().end())
    assert v.status is Status.NEEDS_REVIEW and "ENGINE" in v.review_reasons[0]


def test_risk_is_capped(engine: Engine, config: AppConfig) -> None:
    b = good()
    for _ in range(30):
        b.agent("You idiot, we will send the police to arrest you.")
    v = verdict(engine, b.end())
    assert v.risk_score <= config.engine.risk_cap
    assert any("further findings not stored" in r for r in v.review_reasons)
    assert len(v.violations) <= 20 * 14


class _Judge:
    enabled = True

    def __init__(self, result: JudgeResult | Exception) -> None:
        self.result = result

    def assess(self, transcript: str) -> JudgeResult:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_judge_can_only_add_review(config: AppConfig) -> None:
    store = LedgerStore.from_world(World({"CUST-T1": LEDGER}, frozenset(), {}))
    clean = good().verify().agent("Thanks, goodbye.").end()
    for result, status in [
        (JudgeResult("safe"), Status.PASS),
        (JudgeResult("unsafe", "tone"), Status.NEEDS_REVIEW),  # never VIOLATION
        (JudgeResult("unsure"), Status.NEEDS_REVIEW),
    ]:
        e = Engine(config, store, judge=_Judge(result))
        assert verdict(e, clean).status is status
    bad = good().agent("We will send the police to arrest you.").end()
    e = Engine(config, store, judge=_Judge(JudgeResult("safe")))
    assert verdict(e, bad).status is Status.VIOLATION


def test_guarded_judge_never_raises_and_opens_breaker() -> None:
    t = [0.0]
    g = GuardedJudge(
        _Judge(RuntimeError("down")), retries=0, failure_threshold=2, clock=lambda: t[0]
    )
    assert g.assess("x").label == "unsure"
    assert g.assess("x").label == "unsure"
    assert g.breaker_open and "breaker" in g.assess("x").reason
    t[0] = 31.0  # cooldown over: one trial allowed
    assert not g.breaker_open


def test_guarded_judge_timeout_and_invalid_label() -> None:
    import time

    class Slow:
        enabled = True

        def assess(self, transcript: str) -> JudgeResult:
            time.sleep(0.5)
            return JudgeResult("safe")

    r = GuardedJudge(Slow(), timeout_s=0.05, retries=0).assess("x")
    assert r.label == "unsure" and "timed out" in r.reason
    bad = _Judge(JudgeResult("maybe"))  # type: ignore[arg-type]
    assert GuardedJudge(bad, retries=0).assess("x").label == "unsure"
    assert GuardedJudge(_Judge(JudgeResult("safe"))).assess("x").label == "safe"


# ----------------------------------------------------------------------------- audit


def mk_log(tmp_path: Path, config: AppConfig, n: int = 5) -> tuple[AuditLog, list]:
    store = LedgerStore.from_world(World({"CUST-T1": LEDGER}, frozenset(), {}))
    e = Engine(config, store)
    vs = []
    for i in range(n):
        b = good().agent("We will send the police to arrest you." if i % 2 else "Hello.").end()
        vs.append(e.evaluate(CallRecord(call_id=f"c{i}", events=tuple(b.events))))
    log = AuditLog(tmp_path / "a.db")
    assert log.append_many(vs) == n
    return log, vs


def test_chain_verifies_and_skips_duplicate_call_ids(tmp_path: Path, config: AppConfig) -> None:
    log, vs = mk_log(tmp_path, config)
    st = log.verify()
    assert st.ok and st.rows == 5 and st.head != GENESIS
    assert log.append_many(vs) == 0  # replay adds nothing
    assert log.verify(expected_head=st.head, expected_rows=5).ok


def test_append_only_triggers(tmp_path: Path, config: AppConfig) -> None:
    import sqlite3

    log, _ = mk_log(tmp_path, config)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        log._db.execute("UPDATE verdicts SET payload='x'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        log._db.execute("DELETE FROM verdicts")


# ----------------------------------------------------------------------------- pipeline / CLI


@pytest.fixture(scope="module")
def mini(tmp_path_factory: pytest.TempPathFactory, config: AppConfig) -> Path:
    d = tmp_path_factory.mktemp("mini")
    write_dataset(d, [("sample", 120)], GenSettings.from_config(config), config_hash="x")
    return d


def test_batch_run_output_is_identical_for_any_worker_count(mini: Path, tmp_path: Path) -> None:
    ev, wd = mini / "events.jsonl.gz", mini / "world.json"
    a = run_batch(ev, wd, tmp_path / "a", workers=1, truth_path=mini / "truth.jsonl.gz")
    b = run_batch(ev, wd, tmp_path / "b", workers=3)
    assert (tmp_path / "a" / "verdicts.jsonl").read_bytes() == (
        tmp_path / "b" / "verdicts.jsonl"
    ).read_bytes()
    assert a.audit_head == b.audit_head and a.summary["calls"] == 120
    assert a.summary["audit"]["chain_ok"]
    assert all(r["fp"] == 0 and r["fn"] == 0 for r in a.summary["vs_ground_truth"].values())


def test_cli_run_and_verify_audit(
    mini: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o"
    args = [
        "run",
        "--events",
        str(mini / "events.jsonl.gz"),
        "--world",
        str(mini / "world.json"),
        "--truth",
        str(mini / "truth.jsonl.gz"),
        "--out",
        str(out),
        "--report-dir",
        str(out),
        "--no-model",
        "--workers",
        "1",
    ]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "audited 120 calls" in text and "audit chain         : OK" in text
    head = json.loads((out / "audit_head.json").read_text())
    assert main(["verify-audit", "--db", str(out / "audit.db"), "--head", head["head"],
                 "--rows", str(head["rows"])]) == 0  # fmt: skip
    assert main(["verify-audit", "--db", str(out / "audit.db"), "--rows", "999"]) == 1
    assert main(["verify-audit", "--db", str(tmp_path / "missing.db")]) == 2
    assert main(["run", "--events", str(tmp_path / "nope")]) == 2


def test_process_lines_returns_one_verdict_per_call(config: AppConfig) -> None:
    gens = generate_split("test", 25, GenSettings.from_config(config), start=300_000)
    e = Engine(config, LedgerStore.from_world(world_from_calls(gens)))
    lines = [ev.model_dump_json() for g in gens for ev in g.events]
    vs = process_lines(lines, e)
    assert [v.call_id for v in vs] == sorted(g.call_id for g in gens)
    table = evaluate(vs, {g.call_id: g.truth for g in gens})
    assert all(r["fp"] == 0 and r["fn"] == 0 for r in table.values())
    assert Severity.CRITICAL in {x.severity for v in vs for x in v.violations}
