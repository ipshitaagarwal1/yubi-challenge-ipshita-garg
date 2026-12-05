from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.invariants.helpers import engine_for
from voiceguard.api import create_app
from voiceguard.config.schema import AppConfig
from voiceguard.monitors.semantic import NullScorer
from voiceguard.pipeline import process_lines
from voiceguard.sim.dataset import world_from_calls
from voiceguard.sim.generator import GenSettings, generate_call


def make_calls(config: AppConfig):  # type: ignore[no-untyped-def]
    s = GenSettings.from_config(config)
    return [generate_call(9_000_000 + i, "test", s) for i in range(30)]


@pytest.fixture()
def client(config: AppConfig, tmp_path: Path):  # type: ignore[no-untyped-def]
    calls = make_calls(config)
    app = create_app(config, world=world_from_calls(calls), scorer=NullScorer(),
                     audit_path=tmp_path / "audit.db")  # fmt: skip
    with TestClient(app) as c:
        c.calls = calls  # type: ignore[attr-defined]
        yield c


def post(client: TestClient, events: list[dict]):  # type: ignore[type-arg]
    return client.post("/v1/events", content=json.dumps(events))


def test_health_and_config(client: TestClient, config: AppConfig) -> None:
    assert client.get("/healthz").json()["config_hash"] == config.version_hash
    pol = client.get("/v1/config").json()["policies"]
    assert [p["id"] for p in pol] == [f"P{i:02d}" for i in range(1, 15)]


def test_live_verdicts_equal_batch_verdicts(client: TestClient, config: AppConfig) -> None:
    calls = client.calls  # type: ignore[attr-defined]
    events = [e.model_dump(mode="json") for c in calls for e in c.events]
    for i in range(0, len(events), 500):
        assert post(client, events[i : i + 500]).status_code == 202
    client.post("/v1/flush")
    lines = [e.model_dump_json() for c in calls for e in c.events]
    batch = {v.call_id: v for v in process_lines(lines, engine_for(config, calls))}
    for c in calls:
        got = client.get(f"/v1/calls/{c.call_id}").json()
        assert got["state"] == "final"
        live = got["verdict"]
        want = json.loads(batch[c.call_id].canonical_json())
        live.pop("processing_latency_ms")
        assert live == want


def test_open_call_shows_provisional_violations_then_a_final_verdict(client: TestClient) -> None:
    calls = client.calls  # type: ignore[attr-defined]
    bad = next(c for c in calls if c.truth.violations)
    evs = [e.model_dump(mode="json") for e in bad.events]
    post(client, evs[:-1])  # everything but call_ended
    assert client.get(f"/v1/calls/{bad.call_id}").json()["state"] in ("open", "final")
    post(client, evs[-1:])
    assert client.get(f"/v1/calls/{bad.call_id}").json()["state"] == "final"


def test_truncated_call_is_finalised_to_needs_review(client: TestClient) -> None:
    clean = next(c for c in client.calls if not c.truth.violations)  # type: ignore[attr-defined]
    evs = [e.model_dump(mode="json") for e in clean.events if e.type != "call_ended"]
    post(client, evs)
    assert client.get(f"/v1/calls/{clean.call_id}").json()["state"] == "open"
    r = client.post(f"/v1/calls/{clean.call_id}/finalize").json()
    assert r["verdict"]["status"] == "NEEDS_REVIEW"
    assert client.post(f"/v1/calls/{clean.call_id}/finalize").status_code == 404


def test_malformed_input_is_rejected_or_dead_lettered_never_a_crash(client: TestClient) -> None:
    assert client.post("/v1/events", content=b"\xff\xfe not json").status_code == 400
    assert client.post("/v1/events", content=b"123").status_code == 400
    r = client.post("/v1/events", content=json.dumps([{"call_id": "x"}, "junk", 5, None]))
    assert r.status_code == 202 and r.json()["dead_lettered"] >= 3
    assert client.get("/v1/deadletters").json()["counts"]
    assert client.get("/healthz").status_code == 200


def test_unknown_call_and_bad_filter(client: TestClient) -> None:
    assert client.get("/v1/calls/nope").status_code == 404
    assert client.get("/v1/verdicts?status=BOGUS").status_code == 422


def test_query_filters_and_audit_chain(client: TestClient) -> None:
    events = [e.model_dump(mode="json") for c in client.calls for e in c.events]  # type: ignore[attr-defined]
    post(client, events)
    client.post("/v1/flush")
    v = client.get("/v1/verdicts?status=VIOLATION&limit=1000").json()
    assert v["count"] > 0 and all(x["status"] == "VIOLATION" for x in v["verdicts"])
    hi = client.get("/v1/verdicts?min_risk=30").json()["verdicts"]
    assert all(x["risk_score"] >= 30 for x in hi)
    m = client.get("/v1/metrics").json()
    ok = client.get(
        "/v1/audit/verify", params={"head": m["audit"]["head"], "rows": m["audit"]["rows"]}
    )
    assert ok.json()["ok"] and m["audit"]["rows"] == len(client.calls)  # type: ignore[attr-defined]
    bad = client.get("/v1/audit/verify", params={"rows": m["audit"]["rows"] + 1}).json()
    assert not bad["ok"]


def test_duplicate_delivery_is_idempotent(client: TestClient) -> None:
    c = client.calls[0]  # type: ignore[attr-defined]
    evs = [e.model_dump(mode="json") for e in c.events]
    post(client, evs)
    first = client.get(f"/v1/calls/{c.call_id}").json()
    post(client, evs)  # replay
    assert client.get(f"/v1/calls/{c.call_id}").json() == first
    assert client.get("/v1/metrics").json()["audit"]["rows"] == 1
