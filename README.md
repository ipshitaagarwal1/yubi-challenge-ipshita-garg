# VoiceGuard: AI Voice Agent Safety & Invariant Verification

Yubi Engineering Campus Challenge, Problem 4. *(Work in progress: Phases 1-2 done, the audit
pipeline is wired in later phases. The final README replaces this one.)*

## One-command run

```bash
make run
```

```bash
docker build -t voiceguard . && docker run --rm voiceguard
```

Python 3.11.18 is pinned everywhere (`.python-version`, `Dockerfile`, CI). All dependencies are
pinned with hashes in `uv.lock`; install with `uv sync --frozen`.

## Commands

| Command | Purpose |
|---|---|
| `make run` | End-to-end audit (stub until Phase 5) |
| `make test` | Tests + coverage |
| `make lint` | ruff + mypy --strict |
| `make sample` | Regenerate `data/sample` (deterministic, byte-identical) |
| `make validate-config` | Validate `configs/policies.yaml`, print its version hash |
| `python -m voiceguard generate --out DIR --split train:5000` | Seeded synthetic dataset |

## What exists so far

* `configs/policies.yaml`: the 14 policies (P01-P14). Every threshold, window and phrase list is
  config; bad config fails at startup with a precise message and a non-zero exit.
* `src/voiceguard/models.py`: strict Pydantic event / verdict schemas.
* `src/voiceguard/sim/`: seeded call generator with ground-truth labels (exact turn and character
  span), adversarial mutations and near-miss benign calls. Splits use disjoint seed ranges
  (`train`, `tune`, `test`, `holdout`, `sample`); the `holdout` split uses a template family
  (`corporate`) that shares no sentence with training.
* `data/sample/`: 2,000 generated calls (the `sample` split) used by `make run`.
