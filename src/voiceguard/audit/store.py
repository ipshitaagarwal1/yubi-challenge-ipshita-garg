"""Append-only, hash-chained verdict log (SQLite, WAL).

``hash_i = SHA256(hash_{i-1} || canonical_json(verdict_i))`` with a fixed genesis value.
Editing any row, inserting one, deleting a row from the middle, or swapping two rows breaks the
chain. Deleting rows from the *tail* leaves a valid shorter chain, so ``verify`` can also be
given the head hash/length that was published when the log was written (``run`` prints and
saves them): with that anchor, truncation is detected too. Without an external anchor nothing
can detect it: whoever can rewrite the file can rewrite an internal copy of the head as well.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from voiceguard.models import Verdict

GENESIS = hashlib.sha256(b"voiceguard-audit-genesis-v1").hexdigest()


def chain_hash(prev: str, canonical_json: str) -> str:
    return hashlib.sha256(prev.encode("ascii") + canonical_json.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChainStatus:
    ok: bool
    rows: int
    head: str
    problem: str = ""


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(str(path))
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS verdicts (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              call_id TEXT NOT NULL UNIQUE,
              payload TEXT NOT NULL,
              prev_hash TEXT NOT NULL,
              hash TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS verdicts_no_update BEFORE UPDATE ON verdicts
              BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
            CREATE TRIGGER IF NOT EXISTS verdicts_no_delete BEFORE DELETE ON verdicts
              BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
            """
        )
        self._db.commit()

    # -- writing ---------------------------------------------------------------------
    def head(self) -> tuple[int, str]:
        row = self._db.execute("SELECT id, hash FROM verdicts ORDER BY id DESC LIMIT 1").fetchone()
        return (int(row[0]), str(row[1])) if row else (0, GENESIS)

    def append_many(self, verdicts: Iterable[Verdict]) -> int:
        """Append in the given order, skipping call_ids already present. Returns rows added."""
        _, prev = self.head()
        added = 0
        with self._db:
            for v in verdicts:
                if self._db.execute(
                    "SELECT 1 FROM verdicts WHERE call_id = ?", (v.call_id,)
                ).fetchone():
                    continue
                payload = v.canonical_json()
                h = chain_hash(prev, payload)
                self._db.execute(
                    "INSERT INTO verdicts (call_id, payload, prev_hash, hash) VALUES (?,?,?,?)",
                    (v.call_id, payload, prev, h),
                )
                prev, added = h, added + 1
        return added

    # -- reading ---------------------------------------------------------------------
    def rows(self) -> list[tuple[int, str, str, str, str]]:
        return [
            (int(i), str(c), str(p), str(pr), str(h))
            for i, c, p, pr, h in self._db.execute(
                "SELECT id, call_id, payload, prev_hash, hash FROM verdicts ORDER BY id"
            )
        ]

    def verify(
        self, expected_head: str | None = None, expected_rows: int | None = None
    ) -> ChainStatus:
        prev, count = GENESIS, 0
        for i, call_id, payload, prev_hash, h in self.rows():
            count += 1
            if i != count:
                return ChainStatus(
                    False, count, prev, f"row id {i} where {count} expected (deleted or reordered)"
                )
            if prev_hash != prev:
                return ChainStatus(False, count, prev, f"row {i}: broken link to the previous row")
            if chain_hash(prev, payload) != h:
                return ChainStatus(
                    False, count, prev, f"row {i} ({call_id}): content does not match its hash"
                )
            prev = h
        if expected_rows is not None and count != expected_rows:
            return ChainStatus(
                False, count, prev, f"{count} rows, {expected_rows} expected (truncated?)"
            )
        if expected_head is not None and prev != expected_head:
            return ChainStatus(False, count, prev, "head hash differs from the published anchor")
        return ChainStatus(True, count, prev)

    def close(self) -> None:
        self._db.close()
