"""Scaffold smoke tests: package imports and the CLI entry point works."""

import pytest

import voiceguard
from voiceguard.cli import main

from ..conftest import CONFIG_PATH


def test_version_is_exposed() -> None:
    assert voiceguard.__version__ == "0.1.0"


def test_run_command_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--config", str(CONFIG_PATH), "run"]) == 0
    assert "scaffold OK" in capsys.readouterr().out
