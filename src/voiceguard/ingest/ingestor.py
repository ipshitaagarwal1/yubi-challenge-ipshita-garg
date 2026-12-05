"""Multi-call ingestion: validate, attribute, dedupe, reorder, finalise, dead-letter.

Never raises on bad input: every failure mode ends in a dead letter and, when the call can be
identified, in a recorded gap so that call can never be a clean PASS (fail closed).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from voiceguard.config.schema import IngestConfig
from voiceguard.ingest.assembler import CallAssembler, Event
from voiceguard.ingest.deadletter import DeadLetter, DeadLetterSink, truncate_raw
from voiceguard.models import CallRecord, parse_event

Raw = str | bytes | dict[str, Any]


@dataclass
class FeedResult:
    """What one ``feed`` produced: in-order events and any calls that just finished."""

    events: list[Event] = field(default_factory=list)
    finished: list[CallRecord] = field(default_factory=list)


class Ingestor:
    def __init__(
        self, config: IngestConfig, dead_letters: DeadLetterSink, *, retain: bool = True
    ) -> None:
        self._cfg = config
        self._dl = dead_letters
        self._retain = retain
        self._open: OrderedDict[str, CallAssembler] = OrderedDict()  # LRU: oldest first
        # Recently finished call ids (bounded): a straggler for one must not open a ghost call.
        self._closed: OrderedDict[str, None] = OrderedDict()
        self.stats = {"received": 0, "duplicates": 0, "dead_lettered": 0, "evicted": 0}

    # -- public ----------------------------------------------------------------------

    @property
    def open_calls(self) -> int:
        return len(self._open)

    def feed(self, raw: Raw, now_ms: int | None = None) -> FeedResult:
        """Ingest one raw event. ``now_ms`` (stream time) enables idle-expiry bookkeeping."""
        self.stats["received"] += 1
        out = FeedResult()
        try:
            ev = parse_event(raw)
        except (ValidationError, ValueError, TypeError, UnicodeDecodeError) as exc:
            self._handle_malformed(raw, exc, out)
            return out
        if ev.call_id in self._closed:
            self._dead(ev.call_id, "after_close", f"seq={ev.seq}", ev.model_dump_json())
            return out
        asm = self._assembler(ev.call_id, out)
        if now_ms is not None:
            asm.last_seen_ms = now_ms
        res = asm.push(ev)
        self._collect(asm, res.released, out)
        if res.duplicate:
            self.stats["duplicates"] += 1
        for rejected, reason in res.rejected:
            self._dead(ev.call_id, reason, f"seq={rejected.seq}", rejected.model_dump_json())
        if asm.ended:
            self._finish(asm, out)
        return out

    def expire_idle(self, now_ms: int) -> list[CallRecord]:
        """Finalise calls with no event for ``idle_timeout_ms`` of stream time."""
        out = FeedResult()
        for call_id in [
            c for c, a in self._open.items() if now_ms - a.last_seen_ms >= self._cfg.idle_timeout_ms
        ]:
            self._force_finish(self._open[call_id], out)
        return out.finished

    def finish_call(self, call_id: str) -> CallRecord | None:
        """Finalise one open call now (e.g. on operator request); None if it is not open."""
        asm = self._open.get(call_id)
        if asm is None:
            return None
        out = FeedResult()
        self._force_finish(asm, out)
        return out.finished[0]

    def close_all(self) -> list[CallRecord]:
        """End of input: finalise every call still open (truncated if no ``call_ended``)."""
        out = FeedResult()
        for asm in list(self._open.values()):
            self._force_finish(asm, out)
        return out.finished

    # -- internals -------------------------------------------------------------------

    def _assembler(self, call_id: str, out: FeedResult) -> CallAssembler:
        asm = self._open.get(call_id)
        if asm is None:
            while len(self._open) >= self._cfg.max_open_calls:
                oldest = next(iter(self._open.values()))
                self.stats["evicted"] += 1
                self._force_finish(oldest, out)
            asm = CallAssembler(call_id, self._cfg.reorder_window, retain=self._retain)
            self._open[call_id] = asm
        else:
            self._open.move_to_end(call_id)
        return asm

    def _collect(self, asm: CallAssembler, released: list[Event], out: FeedResult) -> None:
        out.events.extend(released)

    def _force_finish(self, asm: CallAssembler, out: FeedResult) -> None:
        res = asm.flush()
        self._collect(asm, res.released, out)
        for rejected, reason in res.rejected:
            self._dead(asm.call_id, reason, f"seq={rejected.seq}", rejected.model_dump_json())
        self._finish(asm, out)

    def _finish(self, asm: CallAssembler, out: FeedResult) -> None:
        self._open.pop(asm.call_id, None)
        self._closed[asm.call_id] = None
        while len(self._closed) > max(self._cfg.max_open_calls, 1024):
            self._closed.popitem(last=False)
        out.finished.append(
            CallRecord(
                call_id=asm.call_id,
                events=tuple(asm.events),
                truncated=not asm.ended,
                gaps=tuple(asm.gaps),
                corrupt_events=asm.corrupt_events,
            )
        )

    def _handle_malformed(self, raw: Raw, exc: Exception, out: FeedResult) -> None:
        call_id, seq = _attribute(raw)
        self._dead(call_id or "", "schema", str(exc).splitlines()[0][:200], truncate_raw(raw))
        if call_id is not None and call_id not in self._closed:
            asm = self._assembler(call_id, out)
            if seq is None:
                asm.note_corrupt()
                return
            res = asm.mark_lost(seq)
            self._collect(asm, res.released, out)
            if asm.ended:
                self._finish(asm, out)

    def _dead(self, call_id: str, reason: str, detail: str, raw: str) -> None:
        self.stats["dead_lettered"] += 1
        self._dl.add(DeadLetter(call_id, reason, detail, raw))


def _attribute(raw: Raw) -> tuple[str | None, int | None]:
    """Best-effort ``(call_id, seq)`` from a malformed payload so the hole can be recorded."""
    try:
        obj = raw if isinstance(raw, dict) else json.loads(raw)
    except (ValueError, TypeError):
        return None, None
    if not isinstance(obj, dict):
        return None, None
    call_id, seq = obj.get("call_id"), obj.get("seq")
    ok_id = isinstance(call_id, str) and 0 < len(call_id) <= 128
    ok_seq = isinstance(seq, int) and not isinstance(seq, bool) and 0 <= seq <= 1_000_000
    return (call_id if ok_id else None), (seq if ok_seq else None)
