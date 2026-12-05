"""Live audit service: ingestion + per-call streaming monitors + final verdicts + audit log.

Design: while a call is open each released event is fed to that call's ``CallMonitorSet`` (so
``/v1/calls/{id}`` can show violations seen *so far*). The authoritative verdict is produced when
the call finishes (``call_ended``, idle expiry, eviction, or an explicit finalize) by running the
same ``Engine.evaluate`` as the batch path, so live and batch verdicts are identical (tested).

Everything here is single-threaded by construction (the FastAPI handlers are ``async`` and never
await while touching state), so no locks are needed.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voiceguard import log
from voiceguard.audit import AuditLog
from voiceguard.engine import Engine
from voiceguard.ingest import Ingestor, MemoryDeadLetters
from voiceguard.models import CallRecord, Status, Verdict, Violation
from voiceguard.monitors.runner import CallMonitorSet

_LOG = log.get("api")


@dataclass
class Service:
    engine: Engine
    audit: AuditLog
    keep_verdicts: int = 100_000
    verdicts: OrderedDict[str, Verdict] = field(default_factory=OrderedDict)
    live: dict[str, CallMonitorSet] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.dead = MemoryDeadLetters()
        self.ing = Ingestor(self.engine.cfg.ingest, self.dead)
        self.stats: dict[str, int] = {"events": 0, "calls_finished": 0}

    # -- ingestion ---------------------------------------------------------------------
    def ingest(self, raw_events: list[Any]) -> list[str]:
        """Feed raw events; return call_ids finalised by this batch."""
        finished: list[str] = []
        for raw in raw_events:
            self.stats["events"] += 1
            res = self.ing.feed(raw)
            for ev in res.events:
                cms = self.live.get(ev.call_id)
                if cms is None:
                    cms = self.live[ev.call_id] = self.engine.suite.new_call()
                cms.feed(ev)
            for record in res.finished:
                finished.append(self._finalise(record).call_id)
        return finished

    def finalize(self, call_id: str) -> Verdict | None:
        record = self.ing.finish_call(call_id)
        return self._finalise(record) if record else None

    def flush(self) -> list[str]:
        return [self._finalise(r).call_id for r in self.ing.close_all()]

    def _finalise(self, record: CallRecord) -> Verdict:
        self.live.pop(record.call_id, None)
        v = self.engine.evaluate(record)
        if record.call_id in self.verdicts:  # cannot normally happen (ingestor blocks it)
            return self.verdicts[record.call_id]
        self.verdicts[record.call_id] = v
        while len(self.verdicts) > self.keep_verdicts:
            self.verdicts.popitem(last=False)  # the audit log still holds it
        self.audit.append_many([v])
        self.stats["calls_finished"] += 1
        _LOG.info(
            "call_finalised",
            extra={
                "call_id": v.call_id,
                "status": v.status.value,
                "risk": v.risk_score,
                "policies": sorted({x.policy_id for x in v.violations}),
                "latency_ms": round(v.processing_latency_ms, 3),
            },
        )
        return v

    # -- queries -----------------------------------------------------------------------
    def live_violations(self, call_id: str) -> list[Violation] | None:
        cms = self.live.get(call_id)
        return list(cms.sink.violations) if cms is not None else None

    def query(self, status: str | None, min_risk: float, limit: int) -> list[Verdict]:
        out: list[Verdict] = []
        for v in reversed(self.verdicts.values()):
            if status and v.status.value != status:
                continue
            if v.risk_score < min_risk:
                continue
            out.append(v)
            if len(out) >= limit:
                break
        return out

    def metrics(self) -> dict[str, Any]:
        by_status = {s.value: 0 for s in Status}
        for v in self.verdicts.values():
            by_status[v.status.value] += 1
        rows, head = self.audit.head()
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "events_received": self.stats["events"],
            "calls_finished": self.stats["calls_finished"],
            "open_calls": self.ing.open_calls,
            "verdicts_in_memory": len(self.verdicts),
            "status": by_status,
            "dead_letters": self.dead.counts(),
            "audit": {"rows": rows, "head": head},
            "config_hash": self.engine.cfg.version_hash,
            "model": type(self.engine.suite.scorer).__name__,
        }


def open_audit(path: Path) -> AuditLog:
    path.parent.mkdir(parents=True, exist_ok=True)
    return AuditLog(path)


def parse_body(body: bytes) -> list[Any]:
    """A JSON object, a JSON array of objects, or JSON lines. Raises ``ValueError``."""
    text = body.decode("utf-8")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        return obj
    raise ValueError("body must be an event object, an array of events, or JSON lines")
