from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from voiceguard import log
from voiceguard.bench import _boot, dist, pct, render
from voiceguard.cli import main


def test_json_logs_are_one_object_per_line_and_carry_extras() -> None:
    buf = io.StringIO()
    lg = logging.getLogger("voiceguard")
    for h in list(lg.handlers):
        lg.removeHandler(h)
    log.configure("INFO", buf)
    log.get("t").info("hello", extra={"call_id": "c1", "n": 3})
    rec = json.loads(buf.getvalue().strip())
    assert (
        rec["event"] == "hello"
        and rec["call_id"] == "c1"
        and rec["n"] == 3
        and rec["level"] == "INFO"
    )
    for h in list(lg.handlers):
        lg.removeHandler(h)


def test_percentiles_and_dist() -> None:
    xs = [float(i) for i in range(1, 101)]
    assert pct(xs, 50) == pytest.approx(50.5) and pct([], 50) == 0.0
    d = dist(xs)
    assert d["n"] == 100 and d["p99_ms"] > d["p95_ms"] > d["p50_ms"]


def test_bootstrap_ci_brackets_the_point_estimate() -> None:
    import numpy as np

    rng = np.random.default_rng(1)
    flags = np.array([(True, True)] * 90 + [(False, True)] * 10 + [(False, False)] * 50, dtype=bool)
    ci = _boot(flags, rng)
    lo, hi = ci["recall"]
    assert lo <= 0.9 <= hi and lo > 0.8 and hi < 0.97 and ci["precision"] == [1.0, 1.0]


def test_render_handles_a_minimal_report() -> None:
    zero = {"benign_calls": 0, "benign_false_violation_rate": 0, "benign_needs_review_rate": 0}
    q = {
        "calls": 1,
        "families": ["x"],
        "rules_plus_model": {"per_policy": {}, **zero},
        "rules_only": {"per_policy": {}, **zero},
        "semantic_only": {},
        "ablation_inclusive": {"rules_only": {}, "rules_plus_model": {}},
    }
    dd = {"n": 1, "p50_ms": 1, "p95_ms": 1, "p99_ms": 1, "max_ms": 1, "mean_ms": 1}
    env = dict.fromkeys(["cpu", "cores", "ram_gb", "python", "numpy", "scikit_learn"], "x")
    env |= {"quick": True, "config_hash": "x" * 16, "policies": 14, "model_train_s": 1, "seeds": {}}
    demand = dict.fromkeys(
        ["calls_per_day", "average_calls_per_s", "peak_factor", "peak_calls_per_s",
         "best_calls_per_s", "headroom_vs_average", "headroom_vs_peak"], 1,
    )  # fmt: skip
    stress = dict.fromkeys(
        ["calls", "events", "workers", "elapsed_s", "calls_per_s", "peak_rss_parent_mb",
         "peak_rss_children_mb", "audit_rows", "dead_letters"], 1,
    )  # fmt: skip
    stress["audit_chain_ok"] = True
    rep = {
        "environment": env,
        "throughput": {"rows": [], "demand": demand},
        "stress": stress,
        "latency_in_process": {"per_event": dd, "end_of_call_verdict": dd, "note": "n"},
        "latency_api": {"per_request": dd, "note": "n"},
        "holdout": q,
        "reference_in_family": q,
    }
    assert "Not measured" in render(rep)


def test_run_writes_a_summary_file(tmp_path: Path) -> None:
    out = tmp_path / "o"
    rc = main(["run", "--out", str(out), "--report-dir", str(out), "--no-model", "--workers", "1"])
    assert rc == 0
    txt = (out / "run_summary.md").read_text()
    assert "audit chain ok: True" in txt and "| P05 |" in txt


def test_unwritable_report_dir_does_not_fail_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a *file* where the report directory should be
    rc = main(
        [
            "run",
            "--out",
            str(tmp_path / "o"),
            "--report-dir",
            str(blocker / "sub"),
            "--no-model",
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    assert "could not write run_summary.md" in capsys.readouterr().err
