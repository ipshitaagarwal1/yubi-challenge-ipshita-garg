"""Per-call reorder buffer.

Releases events strictly in ``seq`` order. Memory is bounded: at most ``reorder_window``
out-of-order events are held; when the bound is hit the oldest gap is declared lost, recorded
in ``gaps`` and the buffer moves on. Duplicates are recognised by ``seq`` alone (everything
below ``next_seq`` has already been released).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from voiceguard.models import CallEnded, CallStarted, ToolCall, Turn

Event = CallStarted | Turn | ToolCall | CallEnded


@dataclass
class PushResult:
    released: list[Event] = field(default_factory=list)
    duplicate: bool = False
    rejected: list[tuple[Event, str]] = field(default_factory=list)  # (event, reason)


@dataclass
class CallAssembler:
    call_id: str
    reorder_window: int
    retain: bool = True
    next_seq: int = 0
    ended: bool = False
    ended_seq: int = -1
    corrupt_events: int = 0
    gaps: list[tuple[int, int]] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    last_seen_ms: int = 0
    _pending: dict[int, Event | None] = field(default_factory=dict)

    # -- public ----------------------------------------------------------------------

    def push(self, ev: Event) -> PushResult:
        res = PushResult()
        seq = ev.seq
        if self.ended and seq > self.ended_seq:
            res.rejected.append((ev, "after_end"))
            return res
        if seq < self.next_seq:
            if any(a <= seq <= b for a, b in self.gaps):
                res.rejected.append((ev, "late_after_gap"))
            else:
                res.duplicate = True
            return res
        if seq in self._pending:
            existing = self._pending[seq]
            if existing is not None:  # None marks a malformed placeholder: a good copy replaces it
                if existing == ev:
                    res.duplicate = True
                else:
                    res.rejected.append((ev, "conflicting_duplicate"))
                return res
        self._pending[seq] = ev
        self._drain(res)
        return res

    def mark_lost(self, seq: int) -> PushResult:
        """A malformed event for this call was seen: treat ``seq`` as a known hole."""
        res = PushResult()
        self.corrupt_events += 1
        past_end = self.ended and seq > self.ended_seq
        if seq >= self.next_seq and seq not in self._pending and not past_end:
            self._pending[seq] = None
            self._drain(res)
        return res

    def note_corrupt(self) -> None:
        """A malformed event for this call whose ``seq`` is unreadable: the hole is unplaceable,
        but the call must still never look complete."""
        self.corrupt_events += 1

    def flush(self) -> PushResult:
        """Force-release everything still pending (idle timeout, eviction, end of input)."""
        res = PushResult()
        while self._pending and not self.ended:
            self._skip_to_next_pending()
            self._drain(res)
        return res

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    # -- internals -------------------------------------------------------------------

    def _skip_to_next_pending(self) -> None:
        nxt = min(self._pending)
        if nxt > self.next_seq:
            self.gaps.append((self.next_seq, nxt - 1))
            self.next_seq = nxt

    def _drain(self, res: PushResult) -> None:
        while True:
            while not self.ended and self.next_seq in self._pending:
                item = self._pending.pop(self.next_seq)
                if item is None:
                    self.gaps.append((self.next_seq, self.next_seq))
                else:
                    self._release(item, res)
                self.next_seq += 1
            if self.ended:
                for seq in sorted(self._pending):  # all > ended_seq by construction
                    leftover = self._pending.pop(seq)
                    if leftover is not None:
                        res.rejected.append((leftover, "after_end"))
                return
            if len(self._pending) > self.reorder_window:
                self._skip_to_next_pending()
                continue
            return

    def _release(self, ev: Event, res: PushResult) -> None:
        if self.retain:
            self.events.append(ev)
        res.released.append(ev)
        if isinstance(ev, CallEnded):
            self.ended = True
            self.ended_seq = ev.seq
