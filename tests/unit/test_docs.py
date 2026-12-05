"""The write-up is part of the deliverable: keep it checkable."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_submission_template_budget_and_number_provenance() -> None:
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_submission.py")],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    words = int(re.search(r"words: (\d+)", r.stdout).group(1))  # type: ignore[union-attr]
    assert words <= 800


def test_defense_prep_has_15_questions_and_3_drills() -> None:
    text = (ROOT / "docs/DEFENSE_PREP.md").read_text(encoding="utf-8")
    assert [int(n) for n in re.findall(r"^\*\*(\d+)\. ", text, re.M)] == list(range(1, 16))
    assert len(re.findall(r"^\*\*Drill \d:", text, re.M)) == 3


def test_readme_starts_with_the_one_command_run() -> None:
    head = (ROOT / "README.md").read_text(encoding="utf-8").split("## Commands")[0]
    assert "## One-command run" in head and "make run" in head and "docker run" in head
    assert (
        head.index("make run") < head.index("## Architecture")
        if "## Architecture" in head
        else True
    )
