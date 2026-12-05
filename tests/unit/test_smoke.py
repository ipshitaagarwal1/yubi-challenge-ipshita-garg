"""Scaffold smoke tests: package imports and the CLI entry point works."""

from pathlib import Path

import pytest

import voiceguard
from voiceguard.cli import main

from ..conftest import CONFIG_PATH, REPO_ROOT


def test_version_is_exposed() -> None:
    assert voiceguard.__version__ == "0.1.0"


def test_run_command_audits_the_committed_sample(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert (
        main(
            [
                "--config",
                str(CONFIG_PATH),
                "run",
                "--out",
                str(tmp_path),
                "--report-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "audited 2000 calls" in out and "audit chain         : OK" in out
