"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from voiceguard.config.loader import load_config
from voiceguard.config.schema import AppConfig
from voiceguard.sim.generator import GenSettings

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "policies.yaml"


@pytest.fixture(scope="session")
def config() -> AppConfig:
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="session")
def gen_settings(config: AppConfig) -> GenSettings:
    return GenSettings.from_config(config)
