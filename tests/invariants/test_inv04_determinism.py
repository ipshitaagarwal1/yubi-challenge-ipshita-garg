"""INV-4 Determinism: same input + config + seed -> byte-identical output (hash compared)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from voiceguard.config.schema import AppConfig
from voiceguard.pipeline import process_lines, run_batch
from voiceguard.sim.dataset import write_dataset
from voiceguard.sim.generator import GenSettings

from .helpers import canon, engine_for, gen_calls, lines_of


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory, config: AppConfig) -> Path:
    d = tmp_path_factory.mktemp("inv4")
    write_dataset(d, [("sample", 80), ("holdout", 40)], GenSettings.from_config(config))
    return d


def test_same_input_same_config_same_bytes(dataset: Path, tmp_path: Path) -> None:
    ev, wd = dataset / "events.jsonl.gz", dataset / "world.json"
    runs = [run_batch(ev, wd, tmp_path / f"r{i}", workers=w) for i, w in enumerate((1, 1, 2, 4))]
    hashes = {sha(tmp_path / f"r{i}" / "verdicts.jsonl") for i in range(4)}
    assert len(hashes) == 1, "verdict bytes differ between runs / worker counts"
    assert len({r.audit_head for r in runs}) == 1, "audit chain head differs between runs"
    assert all(r.summary["audit"]["chain_ok"] for r in runs)


def test_regenerating_the_dataset_gives_identical_bytes(config: AppConfig, tmp_path: Path) -> None:
    s = GenSettings.from_config(config)
    write_dataset(tmp_path / "a", [("test", 30)], s)
    write_dataset(tmp_path / "b", [("test", 30)], s)
    for name in ("events.jsonl.gz", "truth.jsonl.gz", "world.json"):
        assert sha(tmp_path / "a" / name) == sha(tmp_path / "b" / name)


def test_in_process_output_is_deterministic(config: AppConfig) -> None:
    calls = gen_calls(config, range(25))
    eng = engine_for(config, calls)
    a = canon(process_lines(lines_of(calls), eng))
    b = canon(process_lines(lines_of(calls), engine_for(config, calls)))  # fresh engine
    assert a == b


def test_a_config_change_changes_the_stamped_hash(config: AppConfig, tmp_path: Path) -> None:
    calls = gen_calls(config, range(3))
    v1 = process_lines(lines_of(calls), engine_for(config, calls))[0]
    other = config.model_copy(deep=True)
    other.engine.asr_min_confidence = 0.5
    v2 = process_lines(lines_of(calls), engine_for(other, calls))[0]
    assert v1.config_hash == config.version_hash != v2.config_hash
