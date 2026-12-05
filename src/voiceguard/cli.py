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
    sub.add_parser("run", help="End-to-end batch audit on the sample data.")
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
        start = time.perf_counter()
        # Phase 1/2 scaffold: the audit pipeline is wired in later phases.
        sys.stdout.write("voiceguard scaffold OK (audit pipeline not implemented yet)\n")
        sys.stdout.write(f"config version hash: {cfg.version_hash[:16]}\n")
        sys.stdout.write(f"elapsed: {time.perf_counter() - start:.3f}s\n")
        return 0
    return 2
