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


@pytest.fixture(scope="session")
def small_scorer(config: AppConfig):  # type: ignore[no-untyped-def]
    """A real trained model, smaller than production so the suite stays fast."""
    from voiceguard.semantic import train_scorer

    m = config.engine.semantic_model.model_copy(update={"train_calls": 1500, "tune_calls": 800})
    cfg = config.model_copy(
        update={"engine": config.engine.model_copy(update={"semantic_model": m})}
    )
    return train_scorer(cfg)
