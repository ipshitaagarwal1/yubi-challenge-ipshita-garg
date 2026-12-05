from __future__ import annotations

import json
from pathlib import Path

import pytest

from voiceguard.audit import AuditLog
from voiceguard.config.schema import AppConfig
from voiceguard.dashboard import data
from voiceguard.pipeline import run_batch
from voiceguard.sim.dataset import world_from_calls, write_dataset
from voiceguard.sim.generator import GenSettings, generate_split

APP = str(Path(__file__).resolve().parents[2] / "src/voiceguard/dashboard/app.py")


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory, config: AppConfig) -> Path:
    d = tmp_path_factory.mktemp("dash")
    write_dataset(d / "ds", [("sample", 60)], GenSettings.from_config(config))
    run_batch(d / "ds/events.jsonl.gz", d / "ds/world.json", d / "out", workers=1,
              truth_path=d / "ds/truth.jsonl.gz")  # fmt: skip
    return d


def test_frame_and_counts(out_dir: Path) -> None:
    o = data.Outputs(out_dir / "out")
    assert o.available
    v = o.verdicts()
    f = data.calls_frame(v)
    assert len(f) == 60 and set(f["status"]) <= {"PASS", "NEEDS_REVIEW", "VIOLATION"}
    pc = data.policy_counts(v)
    assert pc["calls"].sum() >= (f["status"] == "VIOLATION").sum()


def test_evidence_rows_and_empty_inputs(out_dir: Path) -> None:
    v = data.Outputs(out_dir / "out").verdicts()
    bad = next(x for x in v if x["violations"])
    assert len(data.evidence_rows(bad)) >= 1
    assert len(data.evidence_rows(next(x for x in v if not x["violations"]))) == 0
    assert len(data.calls_frame([])) == 0 and len(data.policy_counts([])) == 0


def test_verify_chain_ok_then_detects_tampering(out_dir: Path) -> None:
    root = out_dir / "out"
    assert data.verify_chain(root)["ok"]
    db = AuditLog(root / "audit.db")
    db.close()
    import sqlite3

    con = sqlite3.connect(root / "audit.db")
    con.execute("DROP TRIGGER verdicts_no_delete")
    con.execute("DELETE FROM verdicts WHERE id=(SELECT MAX(id) FROM verdicts)")  # tail truncation
    con.commit()
    con.close()
    res = data.verify_chain(root)
    assert not res["ok"] and res["anchored"]


def test_missing_outputs_and_audit_db(tmp_path: Path) -> None:
    assert not data.Outputs(tmp_path).available
    assert not data.verify_chain(tmp_path)["ok"]


def test_try_a_call_runs_the_real_engine(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    calls = generate_split("test", 3, s, 200_000)
    text = "\n".join(e.model_dump_json() for c in calls for e in c.events)
    out = data.audit_text(config, world_from_calls(calls), text)
    assert [v["call_id"] for v in out] == sorted(c.call_id for c in calls)
    garbage = data.audit_text(config, world_from_calls(calls), "not json\n{}")
    assert isinstance(garbage, list)


def test_streamlit_app_renders_without_exceptions(
    out_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("VOICEGUARD_OUT", str(out_dir / "out"))
    monkeypatch.setenv("VOICEGUARD_REPORTS", str(out_dir / "none"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == [
        "Overview",
        "Calls",
        "Semantic model",
        "Audit log",
        "Try a call",
    ]


def test_streamlit_app_without_results_shows_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("VOICEGUARD_OUT", str(tmp_path / "empty"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and any("make run" in w.value for w in at.warning)
    assert json is not None
