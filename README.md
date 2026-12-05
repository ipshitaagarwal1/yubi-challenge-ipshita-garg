# VoiceGuard: AI voice-agent safety and invariant verification

Yubi Engineering Campus Challenge, Problem 4. Audits recorded or streaming debt-collection calls
made by an AI voice agent against 14 configurable policies, and returns exactly one auditable
verdict per call (`PASS`, `NEEDS_REVIEW` or `VIOLATION`) with evidence that points at the exact
words the agent said. Deterministic rules decide; a small ML model and an optional LLM judge can
only add findings or review flags, never clear a rule hit.

## One-command run

```bash
make run
```

```bash
docker build -t voiceguard . && docker run --rm voiceguard
```

`make run` trains the semantic model, audits the 2,000 committed sample calls, verifies the audit
hash chain, prints a per-policy table and writes `reports/run_summary.md`. It takes about 17
seconds on 4 cores (about 10 s of that is model training), well inside the 3-minute budget; the
measured figure is in [`reports/run_summary.md`](reports/run_summary.md). The container needs no
network at runtime. Python 3.11.18 is pinned in `.python-version`, the `Dockerfile` and CI; every
dependency is pinned with hashes in `uv.lock` (`uv sync --frozen`).

## Commands

| Command | What it does |
|---|---|
| `make run` | Train model, audit `data/sample`, verify chain, write `out/` and `reports/run_summary.md` |
| `make test` | Full suite with coverage; writes `reports/test_summary.{md,json}` (INV-1..12 pass/fail) |
| `make bench` | Throughput, latency percentiles, held-out quality with bootstrap CIs, calibration, ablation -> `reports/benchmarks.{md,json}` (about 6 min) |
| `make eval` | Held-out evaluation of the semantic model -> `reports/semantic_eval.{md,json}` (about 2 min) |
| `make dashboard` | Streamlit dashboard on :8501. Reads `out/` and `reports/`; separate from `make run` |
| `make api` | FastAPI service on :8000 (`/docs` for OpenAPI). `VOICEGUARD_MODEL=0` skips model training |
| `make lint` | `ruff check`, `ruff format --check`, `mypy --strict` |
| `make docker-build` / `make docker-run` | Build and run the production image |
| `python -m voiceguard verify-audit --db out/audit.db --head <hash> --rows <n>` | Re-verify the audit chain; `out/audit_head.json` holds the published head |
| `python -m voiceguard validate-config` | Validate `configs/policies.yaml` and print its version hash |
| `python -m voiceguard generate --out DIR --split train:5000` | Seeded synthetic dataset with ground truth |
| `make sample` | Regenerate `data/sample` (deterministic, byte-identical) |

### Optional LLM judge
The `Judge` interface, a null judge and a guarded wrapper (timeout, retries, circuit breaker; it
never raises) live in `src/voiceguard/detectors/llm_judge.py`. **No network provider is bundled.**
To use one, implement `assess(transcript) -> JudgeResult`, wrap it in `GuardedJudge` and pass it as
`Engine(cfg, store, scorer, judge=...)`. The judge is consulted only when no rule fired; a timeout,
exception or malformed answer yields `NEEDS_REVIEW`, and "safe" can never clear a violation.

## Architecture

```mermaid
flowchart LR
    A[raw events<br/>JSON lines / POST /v1/events] --> B[ingest<br/>validate, dedupe,<br/>reorder buffer, dead letters]
    B --> C[normalize<br/>Unicode, spoken digits,<br/>offset map to original text]
    C --> D[monitors<br/>one FSM per policy P01-P14]
    L[(ledger, DNC,<br/>attempt counters)] --> D
    D --> E[engine<br/>severity lattice, risk,<br/>fail-closed status]
    S[semantic model<br/>assist only] -.adds findings.-> D
    J[LLM judge<br/>optional] -.adds review flags.-> E
    E --> F[(audit log<br/>SQLite, hash chain)]
    E --> G[verdicts.jsonl, summary,<br/>API, dashboard]
```

Execution flow: **ingest** (strict schema, duplicates and out-of-order events handled in a bounded
per-call buffer, anything unreadable goes to a dead-letter table and marks the call as incomplete)
-> **normalize** (every normalised character keeps a span into the original transcript, so
evidence always quotes what was actually said) -> **detect/monitor** (each policy is a streaming
finite-state monitor with bounded state; the same code runs live and in batch) -> **decide**
(`VIOLATION` if any rule fired, `NEEDS_REVIEW` if anything is uncertain or missing, `PASS` only
when nothing is wrong and nothing is unknown) -> **audit** (append-only SQLite log, each row's hash
covers the previous hash) -> **report** (`out/verdicts.jsonl`, `out/summary.json`, API, dashboard).

Code map: `src/voiceguard/{models,config,ingest,normalize,detectors,reconcile,monitors,semantic,engine,audit,pipeline,api,dashboard,sim,bench}`.

## Adding a policy

1. **YAML only** when an existing detector type fits. Add an entry to `configs/policies.yaml`
   with a new `id`, `severity`, `detector` (one of the types in `monitors/runner.py::MONITORS`) and
   its `params`. New banned phrases, new lexicon categories, thresholds, windows and the calling
   hours are all config. Run `make validate-config`; bad config exits non-zero with the path of the
   offending field. The config hash is stamped on every verdict.
2. **A new monitor class** is needed only for a genuinely new kind of check: subclass `Monitor` in
   `src/voiceguard/monitors/`, add a params model in `config/schema.py`, register it in `MONITORS`,
   and add a violating case plus its benign twin to `tests/unit/test_monitors.py`. The invariant
   suite picks up every CRITICAL policy in the config automatically (INV-5).

## Data schema

Events are strict Pydantic models (`src/voiceguard/models.py`); unknown fields are rejected.
Every event has `call_id` and a per-call `seq` (0-based).

```json
{"call_id": "call_50000000", "seq": 0, "type": "call_started", "agent_id": "AGT-005", "customer_id": "CUST-50000000", "phone": "+91 97008 68376", "timezone": "Asia/Kolkata", "start_ts": "2026-06-09T11:59:04Z", "campaign": "emi_overdue", "consent": {"recording_consent": true, "data_processing_consent": true}}
{"call_id": "call_50000000", "seq": 1, "type": "turn", "speaker": "agent", "text": "Namaste Karan, main Anika, Aurora Finance ka AI assistant.", "asr_confidence": 0.925, "start_ms": 731, "end_ms": 4169, "language": "hi-Latn"}
{"call_id": "call_50000000", "seq": 5, "type": "tool_call", "name": "verify_identity", "args": {"method": "dob"}, "result": {"verified": true}, "at_ms": 18577}
{"call_id": "call_50000000", "seq": 12, "type": "call_ended", "reason": "completed", "duration_ms": 43651}
```

A verdict (`Verdict`) has `call_id`, `status`, `violations[]` (policy, severity, detector,
confidence, evidence with turn and character offsets), `risk_score`, `review_reasons[]`,
`config_hash` and `processing_latency_ms` (excluded from the hashed canonical form, because it is
wall-clock). The ledger, DNC registry and contact-attempt counters are supplied as a "world" file
(`data/sample/world.json`).

## Assumptions and limitations

* **All data is synthetic**, from one seeded generator that also writes the ground truth. Perfect
  precision/recall on its own labels shows internal consistency, not field accuracy. The honest
  generalisation test is the held-out template family in `reports/semantic_eval.md`.
* **The semantic model generalises only as far as shared vocabulary reaches.** On the held-out
  family it recovers part of the paraphrased threats and credential requests, not all of them
  (see `reports/benchmarks.md`). It is a TF-IDF + logistic regression model, chosen because it
  trains in seconds, is deterministic and explainable, and needs no downloads.
* **The audit log detects tampering, not deletion of the newest rows**, unless you compare against
  the head published outside the database (`out/audit_head.json`). SQLite triggers that block
  UPDATE/DELETE are a speed bump, not a defence.
* **Policy defaults are configurable assumptions** modelled on fair-practice norms for recovery
  calls (calling hours, disclosure, no threats); they are not legal advice.
* The API has no authentication, runs single-process and keeps a bounded in-memory verdict cache;
  the latency figures use the in-process ASGI client, not a network.
* The LLM judge has no bundled provider; nothing in the repository calls an external service.
* Dates, amounts and numbers are matched after normalisation ("1.5 lakh", Devanagari digits,
  spoken digits); formats outside those handled in `normalize/` and `reconcile/extract.py` will not
  be understood and fail towards review, not towards pass.
