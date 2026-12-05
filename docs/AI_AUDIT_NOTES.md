# AI Assistance Audit Log (running)

Real bugs, wrong assumptions, or tests that passed for the wrong reason, recorded as they are
caught. Format: symptom, root cause, fix, guarding test. Nothing here is invented.

| # | Phase | Symptom | Root cause | Fix | Guarding test |
|---|-------|---------|-----------|-----|---------------|
| 1 | 1 | `uv lock` failed: "numpy==2.5.5 only supports >=3.12". | The AI picked "latest on the index" from `pip index versions`, which reports versions for the *container's* Python 3.13, not the project's 3.11 target. It never checked `Requires-Python`. | Resolved with `uv pip compile --python-version 3.11`; numpy pinned to 2.4.6 (newest with 3.11 support). | `uv lock` / `uv sync --frozen` in CI (fails if the lock cannot resolve on 3.11.18). |
| 2 | 1 | A "pip freeze matches the lock" check printed success while comparing two empty lists. | The freeze command ran against the wrong interpreter and returned nothing, and the `diff` of empty against an empty-filtered set trivially passed. The AI reported success from exit code, not from content. | Re-ran with `uv pip freeze --python .venv/bin/python`, asserted counts (64 installed, all present in lock), compared in both directions. | Counts are printed before the comparison; to become a script check in the final gate. |
