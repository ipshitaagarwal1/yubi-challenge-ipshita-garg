"""Regenerate the committed sample dataset (data/sample). Deterministic: same bytes every run.

The sample uses the dedicated ``sample`` split (its own seed range, never used for training,
threshold tuning or the headline benchmark numbers) and mixes the three training template
families with the held-out ``corporate`` family.
"""

from __future__ import annotations

import sys

from voiceguard.cli import main

SAMPLE_CALLS = 2000

if __name__ == "__main__":
    sys.exit(main(["generate", "--out", "data/sample", "--split", f"sample:{SAMPLE_CALLS}"]))
