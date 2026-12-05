# VoiceGuard: AI Voice Agent Safety & Invariant Verification

Yubi Engineering Campus Challenge, Problem 4. *(Work in progress: Phases 1-8 done: engine, audit chain,
`make run`, the INV-1..INV-12 suite, the semantic model, the HTTP API and the dashboard. The final README replaces this one.)*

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
| `make run` | Trains the semantic model (~11 s), audits `data/sample`, verifies the audit chain (~18 s total) |
| `make eval` | Held-out evaluation and rules vs rules+model ablation -> `reports/semantic_eval.md` (~2 min) |
| `make api` | HTTP API on :8000 (`/docs` for the OpenAPI UI) |
| `make dashboard` | Streamlit dashboard on :8501; reads `out/` and `reports/`, separate from `make run` |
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
* `src/voiceguard/normalize/`: Unicode/ASR normalisation with an offset map back to the original
  transcript (spoken digits, Devanagari, fillers, curly quotes), so evidence always points at the
  text the agent actually said.
* `src/voiceguard/ingest/`: per-call reorder buffer, duplicate and conflict handling, bounded
  memory (LRU eviction, idle expiry), dead-letter sinks. Malformed events never crash the stream;
  a lost event leaves a recorded gap so the call can never be a clean PASS.
* `src/voiceguard/detectors/`, `reconcile/`, `monitors/`: fuzzy phrase matcher, PII scanner
  (Verhoeff/Luhn/PAN, spoken and split-across-turn digits), amount/date extraction, a SQLite
  ledger store and one streaming monitor per policy. Monitors are finite-state machines with
  bounded state; the same code runs live and in batch. A monitor that crashes becomes a review
  flag, never a silent pass.
* Deterministic rules decide. The semantic scorer interface exists (`NullScorer` by default) and
  can only add findings, never clear a rule hit.
