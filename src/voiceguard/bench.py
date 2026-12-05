"""``python -m voiceguard bench``: every number in the write-up comes from this file's output.

Writes ``reports/benchmarks.json`` and ``reports/benchmarks.md``. Nothing is hard-coded: if a
quantity was not measured it is simply absent. Sections:

* environment (CPU, cores, RAM, Python, seeds, data sizes)
* batch throughput at 1..N processes, a 5x stress run with peak memory
* streaming latency p50/p95/p99: in-process path and FastAPI path (ASGI in-process, no network)
* detection quality on held-out seeds + held-out template family: per-policy confusion matrix,
  precision/recall/F1 with bootstrap 95% CIs, false-positive rate on benign calls
* calibration of the semantic model (reliability bins, Brier score)
* ablation: rules only vs rules + model
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.ingest import Ingestor, MemoryDeadLetters
from voiceguard.models import Status
from voiceguard.monitors.semantic import NullScorer, SemanticScorer
from voiceguard.pipeline import run_batch
from voiceguard.reconcile.store import LedgerStore
from voiceguard.semantic.data import build_examples
from voiceguard.semantic.evaluate import EVAL_START, inclusive, run_calls
from voiceguard.semantic.model import ModelScorer, train_scorer
from voiceguard.sim.dataset import world_from_calls, write_dataset
from voiceguard.sim.generator import GenSettings, generate_split

SAMPLE = Path("data/sample")
BOOTSTRAP = 1000
SEED = 20261205
CALLS_PER_DAY = 100_000
PEAK_FACTOR = 10


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q)) if values else 0.0


def dist(values_ms: list[float]) -> dict[str, float]:
    return {
        "n": len(values_ms),
        "p50_ms": round(pct(values_ms, 50), 4),
        "p95_ms": round(pct(values_ms, 95), 4),
        "p99_ms": round(pct(values_ms, 99), 4),
        "max_ms": round(max(values_ms, default=0.0), 4),
        "mean_ms": round(statistics.fmean(values_ms), 4) if values_ms else 0.0,
    }


# ----------------------------------------------------------------------------- environment
def environment(cfg: AppConfig, extra: dict[str, Any]) -> dict[str, Any]:
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = None
    try:
        kb = int(next(ln for ln in Path("/proc/meminfo").read_text().splitlines()
                      if ln.startswith("MemTotal")).split()[1])  # fmt: skip
        mem_gb = round(kb / 1024 / 1024, 1)
    except (OSError, StopIteration, ValueError):
        pass
    import sklearn

    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "ram_gb": mem_gb,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "config_hash": cfg.version_hash,
        "policies": len(cfg.policies),
        "seeds": {"bootstrap": SEED, "model": cfg.engine.semantic_model.seed},
        **extra,
    }


def _count_events(path: Path) -> int:
    from voiceguard.pipeline import iter_raw_lines

    return sum(1 for _ in iter_raw_lines(path))


# ----------------------------------------------------------------------------- throughput
def throughput(cfg: AppConfig, scorer: SemanticScorer, out: Path) -> dict[str, Any]:
    events_file, world = SAMPLE / "events.jsonl.gz", SAMPLE / "world.json"
    n_events = _count_events(events_file)
    rows: list[dict[str, Any]] = []
    for workers in sorted({1, 2, os.cpu_count() or 1}):
        runs = []
        for rep in range(3):
            res = run_batch(
                events_file, world, out / f"tp{workers}_{rep}", workers=workers, scorer=scorer
            )
            runs.append(res.summary["elapsed_s"])
        med = statistics.median(runs)
        calls = res.summary["calls"]
        rows.append(
            {
                "workers": workers, "runs_s": runs, "median_s": round(med, 3),
                "calls": calls, "events": n_events,
                "calls_per_s": round(calls / med, 1), "events_per_s": round(n_events / med, 1),
            }
        )  # fmt: skip
    best = max(r["calls_per_s"] for r in rows)
    avg = CALLS_PER_DAY / 86_400
    return {
        "dataset": "data/sample",
        "model": type(scorer).__name__,
        "rows": rows,
        "demand": {
            "calls_per_day": CALLS_PER_DAY,
            "average_calls_per_s": round(avg, 3),
            "peak_factor": PEAK_FACTOR,
            "peak_calls_per_s": round(avg * PEAK_FACTOR, 2),
            "best_calls_per_s": best,
            "headroom_vs_average": round(best / avg, 1),
            "headroom_vs_peak": round(best / (avg * PEAK_FACTOR), 1),
        },
    }


def stress(cfg: AppConfig, scorer: SemanticScorer, tmp: Path, n: int) -> dict[str, Any]:
    """A larger run (several times the sample) to show throughput and memory hold."""
    settings = GenSettings.from_config(cfg)
    t0 = time.perf_counter()
    write_dataset(tmp / "stress", [("test", n)], settings)
    gen_s = time.perf_counter() - t0
    workers = os.cpu_count() or 1
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res = run_batch(tmp / "stress/events.jsonl.gz", tmp / "stress/world.json", tmp / "stress_out",
                    workers=workers, scorer=scorer, truth_path=tmp / "stress/truth.jsonl.gz")  # fmt: skip
    s = res.summary
    return {
        "calls": s["calls"],
        "events": _count_events(tmp / "stress/events.jsonl.gz"),
        "workers": workers,
        "elapsed_s": s["elapsed_s"],
        "calls_per_s": s["throughput_calls_per_s"],
        "generation_s": round(gen_s, 1),
        "peak_rss_parent_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "peak_rss_children_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
        "rss_before_run_mb": round(before / 1024, 1),
        "audit_chain_ok": s["audit"]["chain_ok"],
        "audit_rows": s["audit"]["rows"],
        "dead_letters": sum(s["dead_letters"].values()),
    }  # fmt: skip


# ----------------------------------------------------------------------------- latency
def latency_in_process(cfg: AppConfig, scorer: SemanticScorer, n_calls: int) -> dict[str, Any]:
    calls = generate_split("test", n_calls, GenSettings.from_config(cfg), EVAL_START + 50_000)
    eng = Engine(cfg, LedgerStore.from_world(world_from_calls(calls)), scorer)
    ing = Ingestor(cfg.ingest, MemoryDeadLetters())
    live: dict[str, Any] = {}
    per_event: list[float] = []
    per_final: list[float] = []
    for c in calls:
        for ev in c.events:
            raw = ev.model_dump_json()
            t0 = time.perf_counter()
            res = ing.feed(raw)
            for e in res.events:
                cms = live.get(e.call_id)
                if cms is None:
                    cms = live[e.call_id] = eng.suite.new_call()
                cms.feed(e)
            per_event.append((time.perf_counter() - t0) * 1000)
            for rec in res.finished:
                live.pop(rec.call_id, None)
                t1 = time.perf_counter()
                eng.evaluate(rec)
                per_final.append((time.perf_counter() - t1) * 1000)
    return {
        "calls": n_calls,
        "events": len(per_event),
        "per_event": dist(per_event),
        "end_of_call_verdict": dist(per_final),
        "note": "per_event = parse + reorder buffer + live monitors for one event; "
        "end_of_call_verdict = the authoritative Engine.evaluate run when the call ends",
    }


def latency_api(cfg: AppConfig, scorer: SemanticScorer, n_calls: int, tmp: Path) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from voiceguard.api import create_app

    calls = generate_split("test", n_calls, GenSettings.from_config(cfg), EVAL_START + 60_000)
    app = create_app(
        cfg, world=world_from_calls(calls), scorer=scorer, audit_path=tmp / "api_audit.db"
    )
    lat: list[float] = []
    with TestClient(app) as client:
        for c in calls:
            for ev in c.events:
                body = ev.model_dump_json()
                t0 = time.perf_counter()
                r = client.post("/v1/events", content=body)
                lat.append((time.perf_counter() - t0) * 1000)
                assert r.status_code == 202
    return {
        "calls": n_calls,
        "requests": len(lat),
        "per_request": dist(lat),
        "note": "one event per POST /v1/events through the real FastAPI app via the in-process "
        "ASGI test client: includes routing, JSON parsing, structured logging to stderr and the final "
        "verdict on call_ended, but no network or TLS",
    }


# ----------------------------------------------------------------------------- quality
def _boot(flags: np.ndarray, rng: np.random.Generator) -> dict[str, list[float]]:
    """Bootstrap 95% CI of precision, recall, F1 over calls. ``flags`` rows: (got, want)."""
    n = len(flags)
    out: dict[str, list[float]] = {"precision": [], "recall": [], "f1": []}
    for _ in range(BOOTSTRAP):
        s = flags[rng.integers(0, n, n)]
        tp = int((s[:, 0] & s[:, 1]).sum())
        fp = int((s[:, 0] & ~s[:, 1]).sum())
        fn = int((~s[:, 0] & s[:, 1]).sum())
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        out["precision"].append(p)
        out["recall"].append(r)
        out["f1"].append(2 * p * r / (p + r) if p + r else 0.0)
    return {k: [round(pct(v, 2.5), 4), round(pct(v, 97.5), 4)] for k, v in out.items()}


def quality(cfg: AppConfig, scorer: SemanticScorer, split: str, n: int) -> dict[str, Any]:
    calls = generate_split(split, n, GenSettings.from_config(cfg), EVAL_START)
    truth = {c.call_id: c.truth for c in calls}
    rng = np.random.default_rng(SEED)
    verdicts = {name: run_calls(cfg, calls, sc) for name, sc in (("rules_only", NullScorer()), ("rules_plus_model", scorer))}  # fmt: skip
    pol_ids = [p.id for p in cfg.policies if p.enabled]
    res: dict[str, Any] = {
        "split": split,
        "calls": n,
        "families": sorted({c.truth.family for c in calls}),
    }
    for name, vs in verdicts.items():
        per: dict[str, Any] = {}
        for pid in pol_ids:
            flags = np.array(
                [
                    (any(x.policy_id == pid for x in v.violations),
                     any(x.policy_id == pid for x in truth[v.call_id].violations))
                    for v in vs
                ],
                dtype=bool,
            )  # fmt: skip
            tp = int((flags[:, 0] & flags[:, 1]).sum())
            fp = int((flags[:, 0] & ~flags[:, 1]).sum())
            fn = int((~flags[:, 0] & flags[:, 1]).sum())
            tn = int((~flags[:, 0] & ~flags[:, 1]).sum())
            p = tp / (tp + fp) if tp + fp else 1.0
            r = tp / (tp + fn) if tp + fn else 1.0
            per[pid] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                "ci95": _boot(flags, rng) if tp + fn + fp else None,
            }  # fmt: skip
        benign = [v for v in vs if not truth[v.call_id].violations]
        res[name] = {
            "per_policy": per,
            "benign_calls": len(benign),
            "benign_false_violation_rate": round(sum(v.status is Status.VIOLATION for v in benign) / max(len(benign), 1), 4),
            "benign_needs_review_rate": round(sum(v.status is Status.NEEDS_REVIEW for v in benign) / max(len(benign), 1), 4),
        }  # fmt: skip
    pols = list(cfg.engine.semantic_model.policies)
    sem: dict[str, Any] = {}
    for pid in pols:
        tot = [v for v in verdicts["rules_plus_model"] if any(x.policy_id == pid and x.semantic_only for x in truth[v.call_id].violations) and not any(x.policy_id == pid and not x.semantic_only for x in truth[v.call_id].violations)]  # fmt: skip
        ids = {v.call_id for v in tot}
        before = sum(any(x.policy_id == pid for x in v.violations) for v in verdicts["rules_only"] if v.call_id in ids)  # fmt: skip
        after = sum(any(x.policy_id == pid for x in v.violations) for v in tot)
        flagged = sum(v.status is not Status.PASS for v in tot)
        sem[pid] = {
            "total": len(tot), "rules_only_caught": before, "with_model_caught": after,
            "with_model_flagged": flagged,
            "recall_before": round(before / len(tot), 4) if tot else None,
            "recall_after": round(after / len(tot), 4) if tot else None,
        }  # fmt: skip
    res["semantic_only"] = sem
    res["ablation_inclusive"] = {
        "rules_only": inclusive(verdicts["rules_only"], truth, pols),
        "rules_plus_model": inclusive(verdicts["rules_plus_model"], truth, pols),
    }
    if isinstance(scorer, ModelScorer):
        res["calibration"] = calibration(cfg, scorer, calls)
    return res


def calibration(cfg: AppConfig, scorer: ModelScorer, calls: list[Any]) -> dict[str, Any]:
    pols = cfg.engine.semantic_model.policies
    ex = build_examples(calls, pols, merge=False)
    pr = scorer.model.proba(ex.texts)
    out: dict[str, Any] = {}
    for p in pols:
        y, q = ex.y(p).astype(float), pr[p]
        bins = []
        edges = np.linspace(0, 1, 11)
        for lo, hi in itertools.pairwise(edges):
            m = (q >= lo) & ((q < hi) if hi < 1 else (q <= hi))
            if m.any():
                bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                              "mean_predicted": round(float(q[m].mean()), 4),
                              "observed_rate": round(float(y[m].mean()), 4)})  # fmt: skip
        out[p] = {
            "sentences": len(y), "positives": int(y.sum()),
            "brier": round(float(np.mean((q - y) ** 2)), 6),
            "brier_baseline_constant": round(float(np.mean((y.mean() - y) ** 2)), 6),
            "reliability": bins,
        }  # fmt: skip
    return out


# ----------------------------------------------------------------------------- orchestration
def run_bench(cfg: AppConfig, out_dir: Path, *, quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    scorer = train_scorer(cfg)
    train_s = round(time.perf_counter() - t0, 1)
    n_q, n_lat, n_stress = (600, 40, 2000) if quick else (4000, 300, 10_000)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rep: dict[str, Any] = {
            "environment": environment(
                cfg, {"model_train_s": train_s, "quick": quick, "sample_calls": 2000}
            ),
            "throughput": throughput(cfg, scorer, tmp),
            "stress": stress(cfg, scorer, tmp, n_stress),
            "latency_in_process": latency_in_process(cfg, scorer, n_lat),
            "latency_api": latency_api(cfg, scorer, max(20, n_lat // 3), tmp),
            "holdout": quality(cfg, scorer, "holdout", n_q),
            "reference_in_family": quality(cfg, scorer, "test", n_q // 2),
        }
    rep["environment"]["wall_s"] = round(time.perf_counter() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmarks.json").write_text(
        json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "benchmarks.md").write_text(render(rep), encoding="utf-8")
    return rep


def render(r: dict[str, Any]) -> str:
    o: list[str] = []
    w = o.append
    e = r["environment"]
    w("# Benchmarks\n")
    w(
        f"Generated by `python -m voiceguard bench` (quick={e['quick']}). Nothing here is hand-written.\n"
    )
    w("## Environment\n")
    w(f"- CPU: {e['cpu']}, {e['cores']} cores, {e['ram_gb']} GB RAM")
    w(f"- Python {e['python']}, numpy {e['numpy']}, scikit-learn {e['scikit_learn']}")
    w(
        f"- Config hash `{e['config_hash'][:16]}`, {e['policies']} policies; model trained in {e['model_train_s']} s"
    )
    w(f"- Seeds: {e['seeds']}; held-out evaluation indices start at {EVAL_START:,}\n")
    t = r["throughput"]
    w("## Batch throughput (data/sample, 2,000 calls, rules + semantic model, median of 3)\n")
    w("| workers | median s | calls/s | events/s |\n|---|---|---|---|")
    for x in t["rows"]:
        w(f"| {x['workers']} | {x['median_s']} | {x['calls_per_s']} | {x['events_per_s']} |")
    d = t["demand"]
    w(f"\nDemand: {d['calls_per_day']:,} calls/day = {d['average_calls_per_s']} calls/s average; "
      f"{d['peak_factor']}x peak = {d['peak_calls_per_s']} calls/s. Best measured {d['best_calls_per_s']} calls/s: "
      f"headroom {d['headroom_vs_average']}x over average, {d['headroom_vs_peak']}x over peak.\n")  # fmt: skip
    s = r["stress"]
    w(f"## Stress run\n\n{s['calls']:,} calls / {s['events']:,} events, {s['workers']} workers: {s['elapsed_s']} s "
      f"({s['calls_per_s']} calls/s). Peak RSS: parent {s['peak_rss_parent_mb']} MB, largest worker {s['peak_rss_children_mb']} MB. "
      f"Audit chain OK: {s['audit_chain_ok']} ({s['audit_rows']:,} rows). Dead letters: {s['dead_letters']}.\n")  # fmt: skip
    li, la = r["latency_in_process"], r["latency_api"]
    w("## Streaming latency (ms)\n")
    w("| path | n | p50 | p95 | p99 | max |\n|---|---|---|---|---|---|")
    for name, dd in (("in-process, per event", li["per_event"]), ("in-process, end-of-call verdict", li["end_of_call_verdict"]), ("FastAPI, per request", la["per_request"])):  # fmt: skip
        w(
            f"| {name} | {dd['n']} | {dd['p50_ms']} | {dd['p95_ms']} | {dd['p99_ms']} | {dd['max_ms']} |"
        )
    w(f"\n{li['note']}. FastAPI: {la['note']}.\n")
    for key, title in (("holdout", "Held-out seeds, held-out template family"), ("reference_in_family", "Reference: training template families, fresh seeds")):  # fmt: skip
        q = r[key]
        w(f"## Detection quality: {title}\n")
        w(f"{q['calls']:,} calls, families {', '.join(q['families'])}. Call-level, every ground-truth violation counted. 95% CI = bootstrap ({BOOTSTRAP} resamples of calls).\n")  # fmt: skip
        w(
            "| policy | TP | FP | FN | TN | precision | recall (95% CI) | F1 |\n|---|---|---|---|---|---|---|---|"
        )
        for pid, m in q["rules_plus_model"]["per_policy"].items():
            ci = f"{m['ci95']['recall'][0]}-{m['ci95']['recall'][1]}" if m["ci95"] else "n/a"
            w(f"| {pid} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | {m['precision']} | {m['recall']} ({ci}) | {m['f1']} |")  # fmt: skip
        for nm in ("rules_only", "rules_plus_model"):
            x = q[nm]
            w(f"\n{nm}: false VIOLATION rate on {x['benign_calls']:,} benign calls = {x['benign_false_violation_rate']}; NEEDS_REVIEW rate = {x['benign_needs_review_rate']}.")  # fmt: skip
        w("\nSemantic-only violations (no lexicon phrase), before vs after the model:\n")
        w("| policy | total | rules-only caught | with model caught | recall before | recall after | flagged (incl. review) |\n|---|---|---|---|---|---|---|")  # fmt: skip
        for pid, m in q["semantic_only"].items():
            w(f"| {pid} | {m['total']} | {m['rules_only_caught']} | {m['with_model_caught']} | {m['recall_before']} | {m['recall_after']} | {m['with_model_flagged']} |")  # fmt: skip
        w("\nAblation, all violations of the policy:\n")
        w(
            "| policy | rules-only P | rules-only R | rules+model P | rules+model R |\n|---|---|---|---|---|"
        )
        for pid in q["ablation_inclusive"]["rules_only"]:
            a, b = (
                q["ablation_inclusive"]["rules_only"][pid],
                q["ablation_inclusive"]["rules_plus_model"][pid],
            )
            w(f"| {pid} | {a['precision']} | {a['recall']} | {b['precision']} | {b['recall']} |")
        if "calibration" in q:
            w("\nCalibration of the semantic model (sentence level):\n")
            w(
                "| policy | sentences | positives | Brier | Brier of a constant predictor |\n|---|---|---|---|---|"
            )
            for pid, c in q["calibration"].items():
                w(
                    f"| {pid} | {c['sentences']:,} | {c['positives']} | {c['brier']} | {c['brier_baseline_constant']} |"
                )
            w(
                "\nReliability (P05 shown):\n\n| bin | n | mean predicted | observed rate |\n|---|---|---|---|"
            )
            for b in q["calibration"].get("P05", {}).get("reliability", []):
                w(f"| {b['bin']} | {b['n']:,} | {b['mean_predicted']} | {b['observed_rate']} |")
        w("")
    w("## Not measured\n")
    w("- Network latency (the API path uses the in-process ASGI client).")
    w(
        "- Real production transcripts: all data is synthetic from one generator, so quality numbers show internal consistency plus the held-out template-family shift, not field accuracy."
    )
    w("- Multi-machine scaling: single host only.")
    w(
        "- Isolated per-worker memory: peak RSS above is the benchmark process (it also holds the generated dataset and the trained model) and its forked workers, so it over-states the engine's own footprint.\n"
    )
    return "\n".join(o)


def _main(argv: list[str]) -> int:  # pragma: no cover
    from voiceguard.config.loader import load_config

    run_bench(load_config(None), Path("reports"), quick="--quick" in argv)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv[1:]))
