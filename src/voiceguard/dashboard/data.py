"""Pure data helpers for the dashboard (no Streamlit import, so they are unit-testable)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from voiceguard.audit import AuditLog
from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import World
from voiceguard.sim.dataset import load_world as _load_world


@dataclass(frozen=True)
class Outputs:
    root: Path

    @property
    def available(self) -> bool:
        return (self.root / "summary.json").exists() and (self.root / "verdicts.jsonl").exists()

    def summary(self) -> dict[str, Any]:
        return json.loads((self.root / "summary.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def anchor(self) -> dict[str, Any]:
        p = self.root / "audit_head.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def verdicts(self) -> list[dict[str, Any]]:
        with (self.root / "verdicts.jsonl").open(encoding="utf-8") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]


def calls_frame(verdicts: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "call_id": v["call_id"],
            "status": v["status"],
            "risk": v["risk_score"],
            "policies": ", ".join(sorted({x["policy_id"] for x in v["violations"]})),
            "worst": max((x["severity"] for x in v["violations"]), default="", key=_sev_rank),
            "n_violations": len(v["violations"]),
            "review_reasons": len(v["review_reasons"]),
        }
        for v in verdicts
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "call_id",
            "status",
            "risk",
            "policies",
            "worst",
            "n_violations",
            "review_reasons",
        ],
    )


def _sev_rank(s: str) -> int:
    return {"": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}.get(s, 0)


def policy_counts(verdicts: list[dict[str, Any]]) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for v in verdicts:
        for p in {x["policy_id"] for x in v["violations"]}:
            counts[p] = counts.get(p, 0) + 1
    return pd.DataFrame(sorted(counts.items()), columns=["policy", "calls"]).set_index("policy")


def verify_chain(root: Path) -> dict[str, Any]:
    """Re-verify ``audit.db`` against the anchor written by ``make run`` (head + row count)."""
    db = root / "audit.db"
    if not db.exists():
        return {"ok": False, "problem": "audit.db not found"}
    anchor = Outputs(root).anchor()
    log = AuditLog(db)
    try:
        st = log.verify(anchor.get("head"), anchor.get("rows"))
    finally:
        log.close()
    return {"ok": st.ok, "rows": st.rows, "head": st.head, "problem": st.problem or "",
            "anchored": bool(anchor)}  # fmt: skip


def audit_text(cfg: AppConfig, world: World, text: str, scorer: Any = None) -> list[dict[str, Any]]:
    """Run pasted JSON-lines events through the real ingestion + engine."""
    eng = Engine(cfg, LedgerStore.from_world(world), scorer)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return [json.loads(v.model_dump_json()) for v in process_lines(lines, eng)]


def load_world(path: Path) -> World:
    return _load_world(path) if path.exists() else World({}, frozenset(), {})


def evidence_rows(verdict: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for v in verdict["violations"]:
        for e in v["evidence"]:
            rows.append(
                {
                    "policy": v["policy_id"], "severity": v["severity"], "detector": v["detector"],
                    "turn": e["turn_seq"], "evidence": e["text"] or e.get("note", ""),
                    "message": v["message"],
                }
            )  # fmt: skip
    return pd.DataFrame(rows)
