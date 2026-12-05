"""FastAPI application factory and the module-level ``app`` used by uvicorn."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from voiceguard import __version__, log
from voiceguard.api.service import Service, open_audit, parse_body
from voiceguard.config.loader import load_config
from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.monitors.semantic import SemanticScorer
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import World, load_world

MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_EVENTS_PER_REQUEST = 5_000


def create_app(
    cfg: AppConfig | None = None,
    *,
    world: World | None = None,
    scorer: SemanticScorer | None = None,
    audit_path: Path | None = None,
) -> FastAPI:
    cfg = cfg or load_config(None)
    holder: dict[str, Service] = {}

    def build() -> Service:
        w = world if world is not None else _default_world()
        sc = scorer
        if (
            sc is None
            and cfg.engine.semantic_model.enabled
            and os.environ.get("VOICEGUARD_MODEL", "1") != "0"
        ):
            from voiceguard.semantic import train_scorer

            sc = train_scorer(cfg)
        engine = Engine(cfg, LedgerStore.from_world(w), sc)
        path = audit_path or Path(os.environ.get("VOICEGUARD_DATA_DIR", "out/api")) / "audit.db"
        return Service(engine, open_audit(path))

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        log.configure("INFO")
        holder["svc"] = build()
        log.get("api").info("started", extra={"config_hash": cfg.version_hash})
        yield
        holder["svc"].audit.close()

    app = FastAPI(
        title="VoiceGuard", version=__version__, lifespan=lifespan,
        description="Deterministic safety auditing of AI voice-agent calls. Rules decide; "
        "the semantic model and any LLM judge can only add review flags or findings.",
    )  # fmt: skip

    def svc() -> Service:
        return holder["svc"]

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "config_hash": cfg.version_hash}

    @app.get("/v1/config")
    async def config() -> dict[str, Any]:
        return {
            "config_hash": cfg.version_hash,
            "policies": [
                {"id": p.id, "severity": p.severity.value, "enabled": p.enabled,
                 "detector": p.detector, "description": p.description}
                for p in cfg.policies
            ],
        }  # fmt: skip

    @app.post("/v1/events")
    async def post_events(request: Request) -> JSONResponse:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "request body too large")
        try:
            events = parse_body(body)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, f"unreadable body: {exc}") from exc
        if len(events) > MAX_EVENTS_PER_REQUEST:
            raise HTTPException(413, f"at most {MAX_EVENTS_PER_REQUEST} events per request")
        s = svc()
        before = sum(s.dead.counts().values())
        finished = s.ingest(events)
        return JSONResponse(
            {
                "received": len(events),
                "finalised_calls": finished,
                "dead_lettered": sum(s.dead.counts().values()) - before,
                "open_calls": s.ing.open_calls,
            },
            status_code=202,
        )

    @app.get("/v1/calls/{call_id}")
    async def get_call(call_id: str) -> dict[str, Any]:
        s = svc()
        v = s.verdicts.get(call_id)
        if v is not None:
            return {"state": "final", "verdict": v.model_dump(mode="json")}
        live = s.live_violations(call_id)
        if live is not None:
            return {
                "state": "open",
                "violations_so_far": [x.model_dump(mode="json") for x in live],
                "note": "provisional: the final verdict is issued when the call ends",
            }
        raise HTTPException(404, "unknown call_id")

    @app.post("/v1/calls/{call_id}/finalize")
    async def finalize(call_id: str) -> dict[str, Any]:
        s = svc()
        v = s.finalize(call_id)
        if v is None:
            raise HTTPException(404, "call is not open")
        return {"state": "final", "verdict": v.model_dump(mode="json")}

    @app.post("/v1/flush")
    async def flush() -> dict[str, Any]:
        return {"finalised_calls": svc().flush()}

    @app.get("/v1/verdicts")
    async def verdicts(
        status: str | None = None, min_risk: float = 0.0, limit: int = 100
    ) -> dict[str, Any]:
        if status not in (None, "PASS", "NEEDS_REVIEW", "VIOLATION"):
            raise HTTPException(422, "status must be PASS, NEEDS_REVIEW or VIOLATION")
        rows = svc().query(status, min_risk, max(1, min(limit, 1000)))
        return {"count": len(rows), "verdicts": [v.model_dump(mode="json") for v in rows]}

    @app.get("/v1/audit/verify")
    async def audit_verify(head: str | None = None, rows: int | None = None) -> dict[str, Any]:
        st = svc().audit.verify(expected_head=head, expected_rows=rows)
        return {"ok": st.ok, "rows": st.rows, "head": st.head, "problem": st.problem}

    @app.get("/v1/deadletters")
    async def deadletters(limit: int = 50) -> dict[str, Any]:
        s = svc()
        return {
            "counts": s.dead.counts(),
            "recent": [
                {"call_id": d.call_id, "reason": d.reason, "detail": d.detail}
                for d in s.dead.letters[-max(1, min(limit, 500)) :]
            ],
        }

    @app.get("/v1/metrics")
    async def metrics() -> dict[str, Any]:
        return svc().metrics()

    return app


def _default_world() -> World:
    p = Path(os.environ.get("VOICEGUARD_WORLD", "data/sample/world.json"))
    return load_world(p) if p.exists() else World({}, frozenset(), {})
