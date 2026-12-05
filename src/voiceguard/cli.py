"""Command-line interface: ``python -m voiceguard <command>``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from voiceguard import __version__
from voiceguard.config.loader import ConfigError, load_config
from voiceguard.sim.dataset import write_dataset
from voiceguard.sim.generator import SPLITS, GenSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voiceguard", description=__doc__)
    parser.add_argument("--version", action="version", version=f"voiceguard {__version__}")
    parser.add_argument("--config", default=None, help="path to policies.yaml")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="End-to-end batch audit (defaults to the sample data).")
    run.add_argument("--events", type=Path, default=Path("data/sample/events.jsonl.gz"))
    run.add_argument("--world", type=Path, default=Path("data/sample/world.json"))
    run.add_argument("--truth", type=Path, default=Path("data/sample/truth.jsonl.gz"))
    run.add_argument("--out", type=Path, default=Path("out"))
    run.add_argument("--workers", type=int, default=None, help="default: min(4, cpu count)")
    run.add_argument("--no-model", action="store_true", help="rules only: skip the semantic model")
    ev = sub.add_parser("eval", help="Held-out evaluation: rules-only vs rules+model ablation.")
    ev.add_argument("--calls", type=int, default=4000, help="calls per evaluation split")
    ev.add_argument("--out", type=Path, default=Path("reports"))
    ver = sub.add_parser("verify-audit", help="Verify the hash chain of an audit database.")
    ver.add_argument("--db", type=Path, default=Path("out/audit.db"))
    ver.add_argument("--head", default=None, help="published head hash (detects tail truncation)")
    ver.add_argument("--rows", type=int, default=None, help="published row count")
    sub.add_parser("validate-config", help="Validate policies.yaml and print its version hash.")
    gen = sub.add_parser("generate", help="Generate a seeded synthetic dataset.")
    gen.add_argument("--out", required=True, type=Path)
    gen.add_argument(
        "--split",
        action="append",
        required=True,
        metavar="SPLIT:N",
        help=f"split name ({', '.join(SPLITS)}) and call count, e.g. sample:2000 (repeatable)",
    )
    return parser


def _parse_specs(raw: list[str]) -> list[tuple[str, int]]:
    specs: list[tuple[str, int]] = []
    for item in raw:
        name, _, count = item.partition(":")
        if name not in SPLITS or not count.isdigit() or int(count) <= 0:
            raise ValueError(f"bad --split {item!r}; expected SPLIT:N with SPLIT in {SPLITS}")
        specs.append((name, int(count)))
    return specs


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch. Returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        sys.stderr.write(f"configuration error: {exc}\n")
        return 2

    if args.command == "validate-config":
        sys.stdout.write(
            f"config OK: {len(cfg.policies)} policies, version hash {cfg.version_hash}\n"
        )
        return 0
    if args.command == "generate":
        try:
            specs = _parse_specs(args.split)
        except ValueError as exc:
            sys.stderr.write(f"{exc}\n")
            return 2
        start = time.perf_counter()
        manifest = write_dataset(
            args.out, specs, GenSettings.from_config(cfg), config_hash=cfg.version_hash
        )
        sys.stdout.write(
            f"generated {manifest['n_calls']} calls into {args.out} "
            f"in {time.perf_counter() - start:.1f}s\n"
        )
        return 0
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "verify-audit":
        return _cmd_verify(args)
    return 2


def _cmd_run(args: argparse.Namespace) -> int:
    from voiceguard.pipeline import default_workers, run_batch

    for p in (args.events, args.world):
        if not p.exists():
            sys.stderr.write(f"input not found: {p}\n")
            return 2
    start = time.perf_counter()
    workers = args.workers or default_workers()
    cfg = load_config(args.config)
    out = sys.stdout.write
    scorer = None
    if not args.no_model and cfg.engine.semantic_model.enabled:
        from voiceguard.semantic import train_scorer

        t_train = time.perf_counter()
        scorer = train_scorer(cfg)
        out(f"semantic model trained in {time.perf_counter() - t_train:.1f}s "
            f"(train/tune splits only)\n")  # fmt: skip
    res = run_batch(
        args.events, args.world, args.out, config_path=args.config, workers=workers,
        truth_path=args.truth, scorer=scorer,
    )  # fmt: skip
    s = res.summary
    out(f"voiceguard: audited {s['calls']} calls with {workers} worker(s)\n")
    out(f"  config version hash : {s['config_hash'][:16]}\n")
    counts = ", ".join(f"{k}={v}" for k, v in s["status"].items())
    out(f"  verdicts            : {counts}\n")
    lat, aud = s["latency_ms"], s["audit"]
    out(f"  latency per call    : p50 {lat['p50']} ms, p95 {lat['p95']} ms\n")
    out(f"  dead letters        : {sum(s['dead_letters'].values())}\n")
    chain = "OK" if aud["chain_ok"] else "BROKEN"
    out(f"  audit chain         : {chain} ({aud['rows']} rows, head {aud['head'][:16]})\n")
    if "vs_ground_truth" in s:
        out("\n  policy   tp   fp   fn  precision  recall   (semantic-only caught/flagged/total)\n")
        for p, r in s["vs_ground_truth"].items():
            sem = (
                f"{r['semantic_only_caught']}/{r['semantic_only_flagged']}/"
                f"{r['semantic_only_total']}"
            )
            out(
                f"  {p:<6} {r['tp']:4d} {r['fp']:4d} {r['fn']:4d}   "
                f"{r['precision']:.3f}     {r['recall']:.3f}    {sem}\n"
            )
    out(f"\nelapsed: {time.perf_counter() - start:.1f}s (outputs in {args.out}/)\n")
    return 0 if s["audit"]["chain_ok"] else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    from voiceguard.audit import AuditLog

    if not args.db.exists():
        sys.stderr.write(f"audit database not found: {args.db}\n")
        return 2
    log = AuditLog(args.db)
    st = log.verify(expected_head=args.head, expected_rows=args.rows)
    log.close()
    if st.ok:
        sys.stdout.write(f"audit chain OK: {st.rows} rows, head {st.head}\n")
        return 0
    sys.stdout.write(f"audit chain BROKEN: {st.problem}\n")
    return 1


def _cmd_eval(args: argparse.Namespace) -> int:
    from voiceguard.semantic.evaluate import run_evaluation

    cfg = load_config(args.config)
    report = run_evaluation(cfg, calls=args.calls, out_dir=args.out)
    sys.stdout.write(report["markdown"])
    return 0
