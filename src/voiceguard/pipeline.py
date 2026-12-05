"""Batch pipeline: raw events -> ingestion -> engine (optionally multiprocess) -> audit log.

Per-call order is preserved because ingestion (serial) reassembles each call completely before
a worker sees it; workers get whole calls, partitioned by chunk, never partial ones. Output is
sorted by ``call_id`` so it is byte-identical for any worker count (INV-4).
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voiceguard import log
from voiceguard.audit import AuditLog
from voiceguard.config.loader import load_config
from voiceguard.config.schema import AppConfig, IngestConfig
from voiceguard.engine import Engine
from voiceguard.ingest import DeadLetterSink, Ingestor, MemoryDeadLetters, SqliteDeadLetters
from voiceguard.models import CallRecord, Status, Verdict
from voiceguard.monitors.semantic import SemanticScorer
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import load_world
from voiceguard.sim.generator import GroundTruth

CHUNK = 128


# ----------------------------------------------------------------------------- in-memory API
def iter_records(
    lines: Iterable[str | bytes | dict[str, Any]], ingest: IngestConfig, dl: DeadLetterSink
) -> Iterator[CallRecord]:
    """Feed raw events through ingestion; yield each call exactly once when it finishes."""
    ing = Ingestor(ingest, dl)
    for raw in lines:
        yield from ing.feed(raw).finished
    yield from ing.close_all()


def process_lines(
    lines: Iterable[str | bytes | dict[str, Any]],
    engine: Engine,
    dl: DeadLetterSink | None = None,
) -> list[Verdict]:
    """Ingest + evaluate in-process. One verdict per call_id, sorted by call_id."""
    sink = dl if dl is not None else MemoryDeadLetters()
    out = [engine.evaluate(r) for r in iter_records(lines, engine.cfg.ingest, sink)]
    return sorted(out, key=lambda v: v.call_id)


# ----------------------------------------------------------------------------- multiprocessing
_ENGINE: Engine | None = None


def _init_worker(config_path: str | None, world_path: str, scorer: SemanticScorer | None) -> None:
    global _ENGINE
    cfg = load_config(config_path)
    _ENGINE = Engine(cfg, LedgerStore.from_world(load_world(Path(world_path))), scorer)


def _work(chunk: list[CallRecord]) -> list[Verdict]:
    assert _ENGINE is not None
    return [_ENGINE.evaluate(r) for r in chunk]


def _chunks(records: Iterator[CallRecord], size: int) -> Iterator[list[CallRecord]]:
    buf: list[CallRecord] = []
    for r in records:
        buf.append(r)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


# ----------------------------------------------------------------------------- batch run
@dataclass
class RunResult:
    verdicts: list[Verdict]
    summary: dict[str, Any]
    audit_rows: int = 0
    audit_head: str = ""
    dead_letters: dict[str, int] = field(default_factory=dict)


def iter_raw_lines(path: Path) -> Iterator[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line


def run_batch(
    events_path: Path,
    world_path: Path,
    out_dir: Path,
    *,
    config_path: str | None = None,
    workers: int = 1,
    truth_path: Path | None = None,
    scorer: SemanticScorer | None = None,
) -> RunResult:
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("audit.db", "audit.db-wal", "audit.db-shm", "deadletters.db",
                  "deadletters.db-wal", "deadletters.db-shm"):  # fmt: skip
        (out_dir / stale).unlink(missing_ok=True)
    dl = SqliteDeadLetters(out_dir / "deadletters.db")
    records = iter_records(iter_raw_lines(events_path), cfg.ingest, dl)

    verdicts: list[Verdict] = []
    if workers <= 1:
        engine = Engine(cfg, LedgerStore.from_world(load_world(world_path)), scorer)
        verdicts = [engine.evaluate(r) for r in records]
    else:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(
            workers, initializer=_init_worker, initargs=(config_path, str(world_path), scorer)
        ) as pool:
            for part in pool.imap(_work, _chunks(records, CHUNK)):
                verdicts.extend(part)
    verdicts.sort(key=lambda v: v.call_id)

    audit = AuditLog(out_dir / "audit.db")
    audit.append_many(verdicts)
    rows, head = audit.head()
    status = audit.verify()
    audit.close()
    (out_dir / "verdicts.jsonl").write_text(
        "".join(v.canonical_json() + "\n" for v in verdicts), encoding="utf-8"
    )
    (out_dir / "audit_head.json").write_text(
        json.dumps({"rows": rows, "head": head}, indent=1) + "\n", encoding="utf-8"
    )
    dead = dl.counts()
    dl.close()

    elapsed = time.perf_counter() - t0
    summary = summarise(verdicts, cfg, elapsed, workers)
    summary["audit"] = {
        "rows": rows,
        "head": head,
        "chain_ok": status.ok,
        "problem": status.problem,
    }
    summary["dead_letters"] = dead
    log.get("pipeline").info(
        "batch_complete",
        extra={"calls": len(verdicts), "elapsed_s": round(elapsed, 3), "chain_ok": status.ok,
               "dead_letters": sum(dead.values()), "workers": workers},
    )  # fmt: skip
    if truth_path is not None and truth_path.exists():
        summary["vs_ground_truth"] = evaluate(verdicts, read_truth_file(truth_path))
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return RunResult(verdicts, summary, rows, head, dead)


def read_truth_file(path: Path) -> dict[str, GroundTruth]:
    from voiceguard.sim.dataset import read_truth

    return read_truth(path)


def summarise(
    verdicts: list[Verdict], cfg: AppConfig, elapsed: float, workers: int
) -> dict[str, Any]:
    by_status = Counter(v.status.value for v in verdicts)
    by_policy: Counter[str] = Counter()
    for v in verdicts:
        by_policy.update({x.policy_id for x in v.violations})
    lat = sorted(v.processing_latency_ms for v in verdicts) or [0.0]
    return {
        "calls": len(verdicts),
        "status": {s.value: by_status.get(s.value, 0) for s in Status},
        "violations_by_policy": dict(sorted(by_policy.items())),
        "config_hash": cfg.version_hash,
        "workers": workers,
        "elapsed_s": round(elapsed, 3),
        "throughput_calls_per_s": round(len(verdicts) / elapsed, 1) if elapsed else 0.0,
        "latency_ms": {
            "mean": round(statistics.fmean(lat), 3),
            "p50": round(lat[len(lat) // 2], 3),
            "p95": round(lat[int(len(lat) * 0.95) - 1] if len(lat) > 1 else lat[0], 3),
            "max": round(lat[-1], 3),
        },
    }


def evaluate(verdicts: list[Verdict], truth: dict[str, GroundTruth]) -> dict[str, Any]:
    """Per-policy call-level precision/recall. Semantic-only labels are reported separately:
    the deterministic engine is *expected* to miss those (Phase 7 adds the classifier)."""
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    sem_total: Counter[str] = Counter()
    sem_hit: Counter[str] = Counter()
    sem_flag: Counter[str] = Counter()
    for v in verdicts:
        gt = truth.get(v.call_id)
        if gt is None:
            continue
        got = {x.policy_id for x in v.violations}
        hard = {x.policy_id for x in gt.violations if not x.semantic_only}
        sem = {x.policy_id for x in gt.violations if x.semantic_only} - hard
        tp.update(got & hard)
        fp.update(got - hard - sem)
        fn.update(hard - got)
        sem_total.update(sem)
        sem_hit.update(got & sem)
        if v.status is not Status.PASS:  # caught as a violation, or at least sent to a human
            sem_flag.update(sem)
    table: dict[str, Any] = defaultdict(dict)
    for p in sorted({*tp, *fp, *fn, *sem_total}):
        prec = tp[p] / (tp[p] + fp[p]) if tp[p] + fp[p] else 1.0
        rec = tp[p] / (tp[p] + fn[p]) if tp[p] + fn[p] else 1.0
        table[p] = {
            "tp": tp[p], "fp": fp[p], "fn": fn[p],
            "precision": round(prec, 4), "recall": round(rec, 4),
            "semantic_only_total": sem_total[p], "semantic_only_caught": sem_hit[p],
            "semantic_only_flagged": sem_flag[p],
        }  # fmt: skip
    return dict(table)


def default_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))
