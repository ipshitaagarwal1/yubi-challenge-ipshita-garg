Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Ipshita Garg
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE11436
GitHub Repository Link: https://github.com/ipshitaagarwal1/yubi-challenge-ipshita-garg
Target Commit Hash: 3599c3d5dbc5db9a43eebb09db985da4d3d9f44f

1. Problem Definition
   - An AI agent phones borrowers. Each call must be audited against 14 policies (calling hours, AI/recording disclosure, PII, threats, OTP requests, hallucinated amounts, human transfer, vulnerability, prompt injection) and yield one explainable, tamper-evident verdict per call. Misses are costly, so uncertainty must fail towards human review, never PASS.

2. Solution Approach with use case
   - Compliance officer: `make run` audits calls; every violation quotes the exact words, policy and severity.
   - Ops lead: a risk-ranked NEEDS_REVIEW queue; thresholds, phrases and calling hours are YAML edits, hashed into every verdict.
   - Live supervisor: POST events; open calls show provisional violations, the final verdict arrives at call end.
   - Trade-offs: rules decide, ML only adds findings (explainable, reproducible); a small TF-IDF model instead of a transformer (seconds to train, no downloads, weaker on unseen wording); synthetic data because real calls are unavailable.

3. User Interface Design (Streamlit dashboard + API; describe screens)
   - Dashboard: Overview (status counts, violations per policy, risk histogram, ground-truth table); Calls (filter by status, policy, risk; evidence per call); Semantic model (held-out tables); Audit log (re-verify the hash chain); Try a call (paste events).
   - API: POST /v1/events, GET /v1/calls/{id}, /v1/verdicts, /v1/audit/verify, /v1/metrics.

4. System Architecture & Technical Approach
   - Formulation: a call is an event trace; each policy is a past-time temporal property run as a finite-state monitor with O(1) state. Severity is a lattice LOW<MEDIUM<HIGH<CRITICAL; status PASS<NEEDS_REVIEW<VIOLATION; risk is a capped sum of configured weights, so added evidence never lowers it. The semantic layer returns Platt-calibrated probabilities, gated by configured thresholds.
   - Pipeline: ingest (bounded reorder buffer, dedupe, dead letters) → normalise (offset map to original text) → monitors → engine → SHA-256 hash-chained SQLite audit log.
   - Choices: SymSpell-style fuzzy phrase index, Verhoeff/Luhn checks, multiprocessing by whole call (deterministic output), scikit-learn, FastAPI, SQLite.

5. Invariants, Concurrency & Edge Conditions
   - INV-1..INV-12, all passing in the 412-test suite (90.1% line coverage): total coverage, idempotency, order independence, determinism, zero false negatives on CRITICAL rules, monotonic severity, fail-closed, LLM cannot override rules, audit integrity, evidence validity, bounded state, masked PII not flagged. Hypothesis drives seeds, shuffles, duplicates and truncation.
   - Edge cases: empty and single-turn calls, customer-only speech, 3-hour calls, midnight crossing, IST versus other zones and DST, Devanagari, ASR confidence 0, fractional-lakh amounts, PII split across turns, duplicate call_ended, malformed events.

6. Empirical Benchmarks & Performance Metrics
   - Environment: Intel Xeon 2.30GHz, 4 cores, 15.7 GB RAM, Python 3.11.18. Data are synthetic, seeded; held-out = unseen seeds and an unseen template family (4,000 calls).
   - `make run`: 16.9 s including 10.0 s model training. Batch throughput 862.1 calls/s (12322.8 events/s) on 4 workers; 10,000-call stress run 447.2 calls/s, audit chain intact.
   - Latency (ms, p50/p95/p99): per event in-process 0.1647/2.4033/3.2465; FastAPI per request (in-process ASGI, no network) 2.7634/7.8196/10.8951.
   - Held-out quality: precision 1.0 on every policy, 0.0 false VIOLATIONs on 2,421 benign calls. Semantic-only recall, rules only → rules+model: P05 0.0 → 60.9% (28/46); P07 0.0 → 29.8% (25/84). All-violation recall P05 62.9% → 85.5%, P07 34.9% → 54.3% (95% bootstrap CI 0.4596–0.6239). Brier P05 0.0014 versus 0.003951 for a constant predictor.
   - Limits: P07 recall is weak on unseen wording; synthetic ground truth shows internal consistency, not field accuracy.

7. Trade-Off Analysis & Scalability Limits
   - Deterministic rules versus ML recall (above); SQLite versus a distributed store; streaming latency versus batch accuracy (the final verdict re-runs the engine, 3.0436 ms p50).
   - At 10× scale (1M calls/day = 11.57 calls/s) CPU is not first to break (74.5× headroom measured). Bottlenecks: single-writer SQLite audit and ledger, per-process reorder state, per-sentence model scoring, LLM judge latency.
   - Remediation: Kafka partitioned by call_id, stateless detector workers, Postgres/ClickHouse verdicts with per-partition chains and externally published heads, model serving, LLM judge only on the uncertain band.

8. AI Assistance Audit Log (Mandatory)
   - Tools: Claude Code (MODEL NAME HERE) produced the code, tests and docs in this repository under my direction; Claude chat (Claude Opus 5.5) was used to write the project prompt. Every mistake it made is logged in docs/AI_AUDIT_NOTES.md.
   - Real flaw: the AI popped finished calls from the open set and assumed nothing would arrive for them. A duplicate of an early event arriving after call_ended opened a second assembler, producing a ghost "truncated" call: two verdicts for one call, breaking INV-1. Hand-written cases never replayed a straggler; the Hypothesis shuffle-plus-duplicates property found it. Fix: a bounded memory of recently finished call ids; stragglers go to the dead-letter table. Guarded by test_permutation_and_duplicates_give_identical_record and test_event_after_end_rejected.
