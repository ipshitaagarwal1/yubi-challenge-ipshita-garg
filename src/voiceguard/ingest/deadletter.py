"""Dead-letter sinks: where events that cannot be processed go, so nothing is silently lost."""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_MAX_RAW = 2000  # never store unbounded payloads


@dataclass(frozen=True)
class DeadLetter:
    call_id: str  # "" when the event could not be attributed to a call
    reason: str  # schema | conflicting_duplicate | after_end | late_after_gap | after_close
    detail: str
    raw: str


class DeadLetterSink(Protocol):
    def add(self, letter: DeadLetter) -> None: ...

    def counts(self) -> dict[str, int]: ...


class MemoryDeadLetters:
    """In-memory sink (tests, batch runs). Bounded: keeps the first ``keep`` letters."""

    def __init__(self, keep: int = 10_000) -> None:
        self.letters: list[DeadLetter] = []
        self._counts: Counter[str] = Counter()
        self._keep = keep

    def add(self, letter: DeadLetter) -> None:
        self._counts[letter.reason] += 1
        if len(self.letters) < self._keep:
            self.letters.append(letter)

    def counts(self) -> dict[str, int]:
        return dict(self._counts)


class SqliteDeadLetters:
    """Durable sink: a ``dead_letters`` table next to the audit log."""

    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(str(path))
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS dead_letters ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT NOT NULL, "
            "reason TEXT NOT NULL, detail TEXT NOT NULL, raw TEXT NOT NULL)"
        )
        self._db.commit()

    def add(self, letter: DeadLetter) -> None:
        self._db.execute(
            "INSERT INTO dead_letters (call_id, reason, detail, raw) VALUES (?, ?, ?, ?)",
            (letter.call_id, letter.reason, letter.detail, letter.raw[:_MAX_RAW]),
        )
        self._db.commit()

    def counts(self) -> dict[str, int]:
        rows = self._db.execute("SELECT reason, COUNT(*) FROM dead_letters GROUP BY reason")
        return {r: int(n) for r, n in rows}

    def close(self) -> None:
        self._db.close()


def truncate_raw(raw: object) -> str:
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    return text[:_MAX_RAW]
