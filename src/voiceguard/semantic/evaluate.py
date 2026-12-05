"""Held-out evaluation and the rules-only vs rules+model ablation.

Protocol (fixed before looking at any held-out number):

* Train on ``train`` seeds, calibrate on ``tune`` seeds; hyper-parameters come from
  leave-one-family-out validation inside the training families.
* Evaluate on ``holdout`` seeds (template family ``corporate`` shares no sentence with training)
  and, for reference, on fresh ``test`` seeds of the training families. Indices start at 100,000,
  which no earlier error analysis consumed.
* Every call is run through the real ingestion + engine, twice: rules only (``NullScorer``) and
  rules + model. Metrics are call-level against the generator's ground truth.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from voiceguard.config.schema import AbuseThreatParams, AppConfig
from voiceguard.engine import Engine
from voiceguard.models import Verdict
from voiceguard.monitors.semantic import NullScorer, SemanticScorer
from voiceguard.pipeline import evaluate, process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.semantic.data import build_examples
from voiceguard.semantic.model import ModelScorer, train_scorer
from voiceguard.sim.dataset import world_from_calls
from voiceguard.sim.generator import GeneratedCall, GenSettings, generate_split

EVAL_START = 100_000  # indices no earlier analysis consumed


def run_calls(cfg: AppConfig, calls: list[GeneratedCall], scorer: SemanticScorer) -> list[Verdict]:
    eng = Engine(cfg, LedgerStore.from_world(world_from_calls(calls)), scorer)
    lines = [ev.model_dump_json() for c in calls for ev in c.events]
    return process_lines(lines, eng)


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total, err = len(p), 0.0
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            err += m.sum() / total * abs(p[m].mean() - y[m].mean())
    return float(err)


def sentence_quality(
    cfg: AppConfig, scorer: ModelScorer, calls: list[GeneratedCall]
) -> dict[str, Any]:
    """Sentence-level average precision and expected calibration error, per policy."""
    from sklearn.metrics import average_precision_score

    pols = cfg.engine.semantic_model.policies
    ex = build_examples(calls, pols, merge=False)
    pr = scorer.model.proba(ex.texts)
    out: dict[str, Any] = {}
    for p in pols:
        y = ex.y(p)
        out[p] = {
            "positives": int(y.sum()),
            "average_precision": round(float(average_precision_score(y, pr[p])), 4),
            "ece": round(_ece(pr[p], y), 4),
        }
    return out


def inclusive(
    verdicts: list[Verdict], truth: dict[str, Any], policies: list[str]
) -> dict[str, Any]:
    """Call-level precision/recall counting EVERY ground-truth violation, semantic-only ones
    included (``pipeline.evaluate`` sets those aside, which would hide the model's effect)."""
    out: dict[str, Any] = {}
    for p in policies:
        tp = fp = fn = 0
        for v in verdicts:
            gt = truth.get(v.call_id)
            if gt is None:
                continue
            got = any(x.policy_id == p for x in v.violations)
            want = any(x.policy_id == p for x in gt.violations)
            tp += got and want
            fp += got and not want
            fn += want and not got
        out[p] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 1.0,
        }
    return out


def _table(
    rules: dict[str, Any],
    both: dict[str, Any],
    inc_rules: dict[str, Any],
    inc_both: dict[str, Any],
    policies: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for p in policies:
        a, b = rules.get(p, {}), both.get(p, {})
        ia, ib = inc_rules[p], inc_both[p]
        rows.append(
            {
                "policy": p,
                "sem_total": b.get("semantic_only_total", 0),
                "rules_caught": a.get("semantic_only_caught", 0),
                "model_caught": b.get("semantic_only_caught", 0),
                "model_flagged": b.get("semantic_only_flagged", 0),
                "rules_precision": ia["precision"],
                "rules_recall": ia["recall"],
                "both_precision": ib["precision"],
                "both_recall": ib["recall"],
                "both_fp": ib["fp"],
                "rules_fp": ia["fp"],
                "rules_fn": ia["fn"],
                "both_fn": ib["fn"],
            }
        )
    return rows


def evaluate_split(
    cfg: AppConfig, scorer: SemanticScorer, split: str, n: int, settings: GenSettings
) -> dict[str, Any]:
    calls = generate_split(split, n, settings, EVAL_START)
    truth = {c.call_id: c.truth for c in calls}
    t0 = time.perf_counter()
    pols = sorted(cfg.engine.semantic_model.policies)
    v_rules = run_calls(cfg, calls, NullScorer())
    t1 = time.perf_counter()
    v_both = run_calls(cfg, calls, scorer)
    t2 = time.perf_counter()
    rules, both = evaluate(v_rules, truth), evaluate(v_both, truth)
    inc_r, inc_b = inclusive(v_rules, truth, pols), inclusive(v_both, truth, pols)
    res: dict[str, Any] = {
        "split": split,
        "calls": n,
        "families": sorted({c.truth.family for c in calls}),
        "first_index": EVAL_START,
        "rows": _table(rules, both, inc_r, inc_b, pols),
        "all_policies_rules": rules,
        "all_policies_rules_plus_model": both,
        "seconds": {"rules_only": round(t1 - t0, 2), "rules_plus_model": round(t2 - t1, 2)},
    }
    if isinstance(scorer, ModelScorer):
        res["sentence_level"] = sentence_quality(cfg, scorer, calls)
    return res


def leakage_check(cfg: AppConfig, settings: GenSettings, n: int = 2000) -> dict[str, int]:
    """Exact normalised sentences shared by training data and the held-out family."""
    m = cfg.engine.semantic_model
    pols = m.policies
    tr = build_examples(generate_split("train", m.train_calls, settings), pols)
    ho = build_examples(generate_split("holdout", n, settings, EVAL_START), pols)
    train_pos = {t for i, t in enumerate(tr.texts) if any(tr.labels[p][i] for p in pols)}
    ho_pos = {t for i, t in enumerate(ho.texts) if any(ho.labels[p][i] for p in pols)}
    return {
        "heldout_positive_sentences": len(ho_pos),
        "shared_with_training_positives": len(ho_pos & train_pos),
    }


def markdown(rep: dict[str, Any]) -> str:
    o: list[str] = []
    w = o.append
    w("# Semantic model: held-out evaluation and ablation\n")
    w(f"Config version `{rep['config_hash'][:16]}`; model trained in {rep['train_seconds']}s on the "
      f"`train`/`tune` splits only. Evaluation indices start at {EVAL_START:,}.\n")  # fmt: skip
    leak = rep["leakage"]
    w(f"Leakage check: {leak['shared_with_training_positives']} of "
      f"{leak['heldout_positive_sentences']} held-out violating sentences also occur in training.\n")  # fmt: skip
    gates = rep["thresholds"]
    w(f"Gate (config): violation >= {gates['violation']}, review >= {gates['review']}.\n")
    for key in ("holdout", "test"):
        r = rep[key]
        title = (
            "HELD-OUT seeds, held-out template family"
            if key == "holdout"
            else "fresh seeds, training families (reference)"
        )
        w(f"\n## {title}: {r['calls']} calls, families {', '.join(r['families'])}\n")
        w("Semantic-only violations (no lexicon phrase; rules alone cannot catch them):\n")
        w(
            "| policy | semantic-only | rules caught | **rules+model caught (VIOLATION)** | model flagged (VIOLATION or NEEDS_REVIEW) | recall (VIOLATION) | recall (flagged) |"
        )
        w("|---|---|---|---|---|---|---|")
        for x in r["rows"]:
            t = x["sem_total"] or 1
            w(f"| {x['policy']} | {x['sem_total']} | {x['rules_caught']} | **{x['model_caught']}** | "
              f"{x['model_flagged']} | {x['model_caught'] / t:.1%} | {x['model_flagged'] / t:.1%} |")  # fmt: skip
        w("\nAblation over ALL ground-truth violations of the policy, semantic-only included:\n")
        w(
            "| policy | rules-only P | rules-only R | rules+model P | rules+model R | FP rules | FP +model | FN rules | FN +model |"
        )
        w("|---|---|---|---|---|---|---|---|---|")
        for x in r["rows"]:
            w(f"| {x['policy']} | {x['rules_precision']:.3f} | {x['rules_recall']:.3f} | "
              f"{x['both_precision']:.3f} | {x['both_recall']:.3f} | {x['rules_fp']} | {x['both_fp']} | "
              f"{x['rules_fn']} | {x['both_fn']} |")  # fmt: skip
        if "sentence_level" in r:
            w("\nSentence-level model quality (calibration):\n")
            w("| policy | positives | average precision | ECE |")
            w("|---|---|---|---|")
            for p, q in r["sentence_level"].items():
                w(f"| {p} | {q['positives']} | {q['average_precision']} | {q['ece']} |")
        w(
            "\nNote on P12: its 'semantic-only' labels are paraphrased *pressure* turns, but the call is "
            "still caught by the structural rule (vulnerability signalled, no escalation within K "
            "turns), so the model adds nothing there. P05 and P07 are the policies where the model "
            "is the only thing that can catch a paraphrase."
        )
    return "\n".join(o) + "\n"


def run_evaluation(cfg: AppConfig, *, calls: int, out_dir: Path) -> dict[str, Any]:
    settings = GenSettings.from_config(cfg)
    t0 = time.perf_counter()
    scorer = train_scorer(cfg, settings)
    train_s = round(time.perf_counter() - t0, 1)
    params = cfg.params("P05")
    assert isinstance(params, AbuseThreatParams)
    gate = params.semantic
    rep: dict[str, Any] = {
        "config_hash": cfg.version_hash,
        "train_seconds": train_s,
        "model_policies": list(cfg.engine.semantic_model.policies),
        "thresholds": {"violation": gate.violation_threshold, "review": gate.review_threshold},
        "leakage": leakage_check(cfg, settings),
        "holdout": evaluate_split(cfg, scorer, "holdout", calls, settings),
        "test": evaluate_split(cfg, scorer, "test", calls, settings),
    }
    rep["markdown"] = markdown(rep)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "semantic_eval.md").write_text(rep["markdown"], encoding="utf-8")
    slim = {k: v for k, v in rep.items() if k != "markdown"}
    (out_dir / "semantic_eval.json").write_text(
        json.dumps(slim, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rep
