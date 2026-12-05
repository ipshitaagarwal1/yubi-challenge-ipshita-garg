"""Command-line interface: ``python -m voiceguard <command>``."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

from voiceguard import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voiceguard", description=__doc__)
    parser.add_argument("--version", action="version", version=f"voiceguard {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="End-to-end batch audit on the sample data.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch. Returns a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        start = time.perf_counter()
        # Phase 1 scaffold: the audit pipeline is wired in later phases.
        sys.stdout.write("voiceguard scaffold OK (audit pipeline not implemented yet)\n")
        sys.stdout.write(f"elapsed: {time.perf_counter() - start:.3f}s\n")
        return 0
    parser.print_help()
    return 2
