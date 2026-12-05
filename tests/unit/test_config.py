"""policies.yaml validation: every kind of bad config must fail loudly and specifically."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from voiceguard.cli import main
from voiceguard.config.loader import CONFIG_ENV_VAR, ConfigError, load_config
from voiceguard.config.schema import AppConfig

from ..conftest import CONFIG_PATH


def _raw() -> dict[str, Any]:
    loaded = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_default_config_loads_all_fourteen_policies(config: AppConfig) -> None:
    assert [p.id for p in config.policies] == [f"P{i:02d}" for i in range(1, 15)]
    assert config.params("P03").start_time.hour == 8
    assert config.params("P10").max_agent_turns == 3


def test_version_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    a = load_config(CONFIG_PATH).version_hash
    assert load_config(CONFIG_PATH).version_hash == a
    raw = _raw()
    raw["policies"][2]["params"]["end"] = "18:00"
    assert load_config(_write(tmp_path, raw)).version_hash != a


def test_live_change_is_a_config_edit(tmp_path: Path) -> None:
    """Drill: 'change the calling window / the human-transfer K' needs only YAML."""
    raw = _raw()
    raw["policies"][2]["params"].update(start="09:00", end="18:00")
    raw["policies"][9]["params"]["max_agent_turns"] = 2
    cfg = load_config(_write(tmp_path, raw))
    assert (cfg.params("P03").start, cfg.params("P03").end) == ("09:00", "18:00")
    assert cfg.params("P10").max_agent_turns == 2


def _mutate(fn: Any) -> dict[str, Any]:
    raw = _raw()
    fn(raw)
    return raw


@pytest.mark.parametrize(
    ("mutation", "needle"),
    [
        (lambda r: r["policies"].append(dict(r["policies"][0])), "duplicate policy ids"),
        (lambda r: r["policies"][0]["params"].update(typo_key=1), "typo_key"),
        (lambda r: r["policies"][2]["params"].update(start="8am"), "HH:MM"),
        (lambda r: r["policies"][2]["params"].update(start="19:00", end="08:00"), "earlier"),
        (lambda r: r["policies"][0].update(detector="telepathy"), "detector"),
        (lambda r: r["policies"][0].update(severity="URGENT"), "severity"),
        (lambda r: r["policies"][0].update(id="policy-1"), "id"),
        (lambda r: r["policies"][0]["params"].update(max_agent_turns=0), "max_agent_turns"),
        (lambda r: r["policies"][0]["params"].update(ai_phrases=[]), "ai_phrases"),
        (lambda r: r["policies"][4]["params"]["semantic"].update(review_threshold=0.9), "review"),
        (
            lambda r: r["engine"].update(
                severity_weights={"LOW": 5, "MEDIUM": 4, "HIGH": 12, "CRITICAL": 35}
            ),
            "non-decreasing",
        ),
        (lambda r: r.update(policies=[]), "policies"),
        (lambda r: r.update(schema_version=2), "schema_version"),
        (lambda r: r.update(unknown_section={}), "unknown_section"),
    ],
)
def test_invalid_configs_fail_with_specific_message(
    tmp_path: Path, mutation: Any, needle: str
) -> None:
    with pytest.raises(ConfigError) as err:
        load_config(_write(tmp_path, _mutate(mutation)))
    assert needle in str(err.value)


def test_duplicate_yaml_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text("schema_version: 1\nschema_version: 1\npolicies: []\n")
    with pytest.raises(ConfigError, match="duplicate YAML key"):
        load_config(path)


@pytest.mark.parametrize("content", ["", "- a\n- b\n", "key: [unclosed", "just a string"])
def test_garbage_yaml_is_a_config_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


def test_env_var_selects_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CONFIG_ENV_VAR, str(CONFIG_PATH))
    assert len(load_config().policies) == 14


def test_cli_exits_nonzero_on_bad_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("policies: []\n")
    assert main(["--config", str(bad), "validate-config"]) == 2
    assert "configuration error" in capsys.readouterr().err
    assert main(["--config", str(CONFIG_PATH), "validate-config"]) == 0
