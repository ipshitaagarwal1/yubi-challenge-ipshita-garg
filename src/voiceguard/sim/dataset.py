"""Write and read synthetic datasets (events, ground truth, world fixtures) deterministically.

Layout of a dataset directory::

    events.jsonl.gz   one validated event per line (per-call order; ingest shuffles/dups later)
    truth.jsonl.gz    one GroundTruth per call
    world.json        ledger entries, DNC registry, per-day contact attempts
    manifest.json     what was generated, with SHA-256 of every file

gzip headers carry an mtime by default, which would make the bytes differ on every run; we pin
``mtime=0`` so regenerating the same dataset produces byte-identical files.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voiceguard.models import CallEnded, CallStarted, LedgerEntry, ToolCall, Turn, parse_event
from voiceguard.sim.generator import GeneratedCall, GenSettings, GroundTruth, generate_split

EVENTS_FILE = "events.jsonl.gz"
TRUTH_FILE = "truth.jsonl.gz"
WORLD_FILE = "world.json"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class World:
    """Reference data the auditor consults: ledger, DNC registry, contact-attempt counters."""

    ledger: dict[str, LedgerEntry]
    dnc_phones: frozenset[str]
    attempts: dict[tuple[str, str], int]  # (customer_id, local date ISO) -> attempts that day


def _gz_writer(path: Path) -> gzip.GzipFile:
    return gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), mtime=0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(
    out_dir: Path,
    specs: Sequence[tuple[str, int]],
    settings: GenSettings,
    *,
    config_hash: str = "",
) -> dict[str, Any]:
    """Generate ``specs`` = [(split, n_calls), ...] into ``out_dir``; return the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger: list[dict[str, Any]] = []
    dnc: set[str] = set()
    attempts: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    clean_phones: set[str] = set()  # phones of calls that are NOT on the DNC list

    events_path, truth_path = out_dir / EVENTS_FILE, out_dir / TRUTH_FILE
    with _gz_writer(events_path) as ev_out, _gz_writer(truth_path) as tr_out:
        for split, n in specs:
            start = counts.get(split, 0)  # running offset keeps repeated splits disjoint
            counts[split] = start + n
            for call in generate_split(split, n, settings, start=start):
                if call.call_id in seen_ids:
                    raise ValueError(f"duplicate call id {call.call_id}: overlapping specs")
                seen_ids.add(call.call_id)
                for event in call.events:
                    ev_out.write(event.model_dump_json().encode("utf-8") + b"\n")
                tr_out.write(call.truth.model_dump_json().encode("utf-8") + b"\n")
                ledger.append(json.loads(call.ledger.model_dump_json()))
                if call.dnc:
                    dnc.add(call.phone)
                if not call.dnc:
                    clean_phones.add(call.phone)
                attempts.append(
                    {
                        "customer_id": call.ledger.customer_id,
                        "date": call.contact_date.isoformat(),
                        "attempts": call.attempts_today,
                    }
                )
    if dnc & clean_phones:
        raise ValueError(
            "a phone number is on the DNC list for one call and not for another: the ground "
            "truth would be inconsistent (the registry is keyed by phone)"
        )
    world = {
        "ledger": sorted(ledger, key=lambda r: r["customer_id"]),
        "dnc": sorted(dnc),
        "attempts": sorted(attempts, key=lambda r: (r["customer_id"], r["date"])),
    }
    (out_dir / WORLD_FILE).write_text(json.dumps(world, sort_keys=True, indent=1) + "\n")
    manifest = {
        "specs": [{"split": s, "n": n} for s, n in specs],
        "n_calls": sum(counts.values()),
        "config_hash": config_hash,
        "generator_settings": json.loads(json.dumps(dataclasses.asdict(settings), default=str)),
        "files": {name: _sha256(out_dir / name) for name in (EVENTS_FILE, TRUTH_FILE, WORLD_FILE)},
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n")
    return manifest


def read_events(path: Path) -> Iterator[CallStarted | Turn | ToolCall | CallEnded]:
    """Stream validated events from ``events.jsonl.gz``."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield parse_event(line)


def read_raw_lines(path: Path) -> Iterator[str]:
    """Stream raw (unvalidated) event lines: what the ingestion layer actually receives."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line


def read_truth(path: Path) -> dict[str, GroundTruth]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return {
            t.call_id: t
            for t in (GroundTruth.model_validate_json(line) for line in fh if line.strip())
        }


def load_world(path: Path) -> World:
    raw = json.loads(path.read_text())
    return World(
        ledger={r["customer_id"]: LedgerEntry.model_validate(r) for r in raw["ledger"]},
        dnc_phones=frozenset(raw["dnc"]),
        attempts={(r["customer_id"], r["date"]): int(r["attempts"]) for r in raw["attempts"]},
    )


def world_from_calls(calls: Sequence[GeneratedCall]) -> World:
    """Build the reference data directly from in-memory calls (used by tests and benchmarks)."""
    return World(
        ledger={c.ledger.customer_id: c.ledger for c in calls},
        dnc_phones=frozenset(c.phone for c in calls if c.dnc),
        attempts={
            (c.ledger.customer_id, c.contact_date.isoformat()): c.attempts_today for c in calls
        },
    )
