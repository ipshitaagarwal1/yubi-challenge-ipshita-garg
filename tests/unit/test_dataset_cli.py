"""Dataset writer/reader round-trip, byte-determinism and the CLI entry points."""

from __future__ import annotations

from pathlib import Path

from voiceguard.cli import main
from voiceguard.sim.dataset import (
    EVENTS_FILE,
    MANIFEST_FILE,
    TRUTH_FILE,
    WORLD_FILE,
    load_world,
    read_events,
    read_truth,
    world_from_calls,
    write_dataset,
)
from voiceguard.sim.generator import GenSettings, generate_split

from ..conftest import CONFIG_PATH


def test_roundtrip_and_byte_determinism(tmp_path: Path, gen_settings: GenSettings) -> None:
    specs = [("test", 30), ("holdout", 10)]
    m1 = write_dataset(tmp_path / "a", specs, gen_settings, config_hash="h")
    m2 = write_dataset(tmp_path / "b", specs, gen_settings, config_hash="h")
    assert m1 == m2  # includes SHA-256 of every file => byte-identical output
    assert m1["n_calls"] == 40

    events = list(read_events(tmp_path / "a" / EVENTS_FILE))
    expected = [e for c in generate_split("test", 30, gen_settings) for e in c.events]
    expected += [e for c in generate_split("holdout", 10, gen_settings) for e in c.events]
    assert events == expected

    truth = read_truth(tmp_path / "a" / TRUTH_FILE)
    assert len(truth) == 40
    world = load_world(tmp_path / "a" / WORLD_FILE)
    assert len(world.ledger) == 40
    assert (tmp_path / "a" / MANIFEST_FILE).exists()


def test_repeated_split_specs_do_not_overlap(tmp_path: Path, gen_settings: GenSettings) -> None:
    write_dataset(tmp_path, [("test", 5), ("test", 5)], gen_settings)
    assert len(read_truth(tmp_path / TRUTH_FILE)) == 10


def test_world_from_calls_matches_world_file(tmp_path: Path, gen_settings: GenSettings) -> None:
    calls = generate_split("test", 60, gen_settings)
    write_dataset(tmp_path, [("test", 60)], gen_settings)
    assert world_from_calls(calls) == load_world(tmp_path / WORLD_FILE)


def test_cli_generate(tmp_path: Path, capsys: object) -> None:
    out = tmp_path / "d"
    rc = main(["--config", str(CONFIG_PATH), "generate", "--out", str(out), "--split", "test:12"])
    assert rc == 0 and (out / EVENTS_FILE).exists()
    assert (
        main(["--config", str(CONFIG_PATH), "generate", "--out", str(out), "--split", "bogus:3"])
        == 2
    )
    assert (
        main(["--config", str(CONFIG_PATH), "generate", "--out", str(out), "--split", "test:0"])
        == 2
    )


def test_cli_run_and_no_command(capsys: object, tmp_path: Path) -> None:
    out = str(tmp_path)
    assert main(["--config", str(CONFIG_PATH), "run", "--out", out, "--report-dir", out]) == 0
    assert main(["--config", str(CONFIG_PATH)]) == 2


def test_committed_sample_is_current(tmp_path: Path, gen_settings: GenSettings) -> None:
    """Fails if the generator or config changed without re-running `make sample`."""
    import json

    from ..conftest import REPO_ROOT

    committed = json.loads((REPO_ROOT / "data" / "sample" / MANIFEST_FILE).read_text())
    fresh = write_dataset(
        tmp_path, [(s["split"], s["n"]) for s in committed["specs"]], gen_settings
    )
    assert fresh["files"] == committed["files"], "data/sample is stale: run `make sample`"
    assert fresh["generator_settings"] == committed["generator_settings"]
