"""Reference data the auditor consults: loan ledger, DNC registry, contact-attempt counters.

SQLite (stdlib) so the same code works in tests (in-memory), the CLI (file) and the API
(shared connection guarded by a lock).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import date

from voiceguard.models import LedgerEntry
from voiceguard.sim.dataset import World


def phone_key(phone: str) -> str:
    """Digits only, last 10: ``+91 90000 96469`` and ``9000096469`` are the same subscriber."""
    return "".join(c for c in phone if c.isdigit())[-10:]


class LedgerStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger (
              customer_id TEXT PRIMARY KEY, outstanding INTEGER NOT NULL, emi INTEGER NOT NULL,
              due_date TEXT NOT NULL, settle_min INTEGER NOT NULL, settle_max INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS dnc (phone TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS attempts (
              customer_id TEXT NOT NULL, day TEXT NOT NULL, n INTEGER NOT NULL,
              PRIMARY KEY (customer_id, day));
            """
        )

    @classmethod
    def from_world(cls, world: World, path: str = ":memory:") -> LedgerStore:
        store = cls(path)
        with store._lock, store._db:
            store._db.executemany(
                "INSERT OR REPLACE INTO ledger VALUES (?,?,?,?,?,?)",
                [
                    (e.customer_id, e.outstanding_amount, e.emi, e.due_date.isoformat(),
                     e.settlement_min, e.settlement_max)
                    for e in world.ledger.values()
                ],
            )  # fmt: skip
            store._db.executemany(
                "INSERT OR REPLACE INTO dnc VALUES (?)", [(phone_key(p),) for p in world.dnc_phones]
            )
            store._db.executemany(
                "INSERT OR REPLACE INTO attempts VALUES (?,?,?)",
                [(c, d, n) for (c, d), n in world.attempts.items()],
            )
        return store

    def ledger(self, customer_id: str) -> LedgerEntry | None:
        with self._lock:
            row = self._db.execute(
                "SELECT customer_id, outstanding, emi, due_date, settle_min, settle_max "
                "FROM ledger WHERE customer_id = ?",
                (customer_id,),
            ).fetchone()
        if row is None:
            return None
        return LedgerEntry(
            customer_id=row[0], outstanding_amount=row[1], emi=row[2],
            due_date=date.fromisoformat(row[3]), settlement_min=row[4], settlement_max=row[5],
        )  # fmt: skip

    def is_dnc(self, phone: str) -> bool:
        with self._lock:
            return (
                self._db.execute(
                    "SELECT 1 FROM dnc WHERE phone = ?", (phone_key(phone),)
                ).fetchone()
                is not None
            )

    def attempts(self, customer_id: str, local_day: date) -> int:
        """Contact attempts recorded for that customer on that local calendar day (0 if none)."""
        with self._lock:
            row = self._db.execute(
                "SELECT n FROM attempts WHERE customer_id = ? AND day = ?",
                (customer_id, local_day.isoformat()),
            ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._db.close()
