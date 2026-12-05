# Defense prep

Two parts. **Part A** is the running log of "Defense notes", one section per phase, appended as
each phase is finished (kept verbatim so you can rehearse the reasoning while it is fresh).
**Part B** (15 Q&As and 3 live-change drills) is written in the docs phase.

---

## Part A: Defense notes by phase

### Phase 1: scaffold

- **Why uv with a hashed lockfile:** it installs exactly the locked versions and verifies each
  file's hash. Without the lock, pins in `pyproject.toml` would still leave transitive
  dependencies free to drift.
- **Why multi-stage and non-root:** the build tools stay out of the final image, and a
  compromised process runs as an unprivileged user.
- **Alternative:** `pip-compile --generate-hashes` also works but needs more steps.
  `uv sync --frozen` is a single step and fails if the lock is stale.
- **Likely questions:** "How do you know the container needs no network at runtime?" The CI job
  runs it with `--network none`. "Why Python 3.11 if numpy 2.5 is newer?" 3.11 was the chosen
  target, so numpy is capped at 2.4.6 (numpy 2.5 needs Python 3.12).

### Phase 2: models, config, generator (written retroactively)

*This phase's report did not include a Defense notes section; these were written afterwards from
what the phase built.*

- **Why a seeded generator with labels by construction:** the generator decides where a violation
  goes *before* it writes the text, so the label (turn and character span) is true by
  construction rather than found by a detector. That is what makes recall measurable.
- **Why disjoint seed ranges and a held-out template family:** `train`, `tune`, `test`,
  `holdout`, `sample` never share seeds, and `holdout` uses the `corporate` phrase bank that
  shares no sentence with training. A test enforces both. This is the answer to "how do you know
  you did not overfit?".
- **Why near-miss twins:** every violation has a benign twin that differs only at the rule's
  boundary (disclosure at turn K vs K+1, 18:59:59 vs 19:00:01, "pin code" vs "PIN"). Precision on
  twins is what tells you the rule is not simply keyword spotting.
- **Why ASR noise is limited:** one edit per word, never on words under 5 letters, never on
  numbers. The matcher's fuzzy limits and the noise model must agree, otherwise "misses" are
  built in (this went wrong twice; audit rows 4 and 14).
- **Why strict models (`extra="forbid"`) and per-detector parameter models:** a typo in
  `policies.yaml` fails at startup with a precise message instead of silently disabling a rule.
- **Honest limit:** the generator and detectors share an author, so perfect scores on generated
  data show consistency, not accuracy on real calls.

### Phase 3: ingestion and normalization

- **Why a per-call reorder buffer with a window:** delivery is at-least-once and unordered.
  Buffering up to `reorder_window` events per call restores order in bounded memory; beyond the
  window a gap is recorded rather than waiting forever.
- **Why a gap means "never PASS":** a missing event means we cannot know what was said. Unknown
  is not safe, so such a call is NEEDS_REVIEW at best.
- **Why an offset map:** evidence must point into the transcript as spoken, after spoken digits,
  fillers and Unicode folding were applied. Each normalised character remembers its original span.
- **Why spoken digits convert only in runs of two or more:** a lone "do" (Hindi two / English
  verb) or "one" is almost always an ordinary word; identifiers are four digits or more.
- **Straggler rule:** events for a call that already finished go to the dead letters
  (`after_close`), they never open a second record.

### Phase 4: detectors, monitors, reconciliation

- **Why fuzzy matching only above a minimum length:** one edit on a 3-4 letter word like "jail"
  or "pin" would collide with ordinary words. Such words are exact-only; real words that sit one
  edit from a lexicon word ("policy"/"police") are in `fuzzy_exclusions`.
- **Why monitors are state machines:** each holds bounded state and never revisits earlier
  events, so live streaming and batch replay run the same code and cannot drift apart.
- **Why a lost event blocks a clean PASS:** same principle as above. Monitor crashes become
  review flags.
- **Why checksums plus context for PII:** a Verhoeff-valid 12-digit string is still wrong about
  10% of the time. Dates, money, formatted numbers, `+` phone numbers and the customer's own
  number are excluded before anything is called PII.
- **Why evidence for PII is masked:** only the last four characters ever leave the detector, so
  the audit log is not itself a PII leak.
- **Why the LLM/semantic layer can only add:** a classifier is probabilistic; a hard rule is a
  statement of policy. Letting a model clear a rule hit would let a prompt injection clear it.

### Phase 5: engine, audit chain, `make run`

- **Verdict logic:** VIOLATION if any rule fired; NEEDS_REVIEW if anything is uncertain
  (low-confidence trigger word, gaps, truncated call, malformed events, crashed monitor, unsure
  judge); PASS only when nothing is wrong *and* nothing is unknown. A truncated call with no
  findings is therefore NEEDS_REVIEW, not PASS.
- **Monotonic risk:** risk is the sum of the configured severity weights of the violations
  (capped at `risk_cap`) plus a small bounded amount per review reason. Adding evidence only
  adds terms, so it can never lower the score.
- **Why the audit log is hash-chained:** `hash_i = SHA256(hash_{i-1} || canonical_json_i)`.
  Editing, inserting, deleting from the middle, or reordering rows breaks the chain.
  **Limitation to state up front:** deleting rows from the *tail* leaves a valid shorter chain;
  it is only detected against an externally published head (`out/audit_head.json`, printed by
  `run`, accepted by `verify-audit --head/--rows`). Whoever can rewrite the file could also
  rewrite an internal copy of the head. The SQLite triggers that block UPDATE/DELETE are a speed
  bump, not a defence: the chain is the defence.
- **Why latency is excluded from the canonical form:** it is wall-clock. INV-4 (byte-identical
  output) is stated over the canonical verdict, and the verdict file is sorted by `call_id`.
- **Why multiprocessing is by whole calls:** ingestion (cheap, serial) reassembles each call
  fully; workers receive complete calls, so per-call order is preserved and any worker count
  gives byte-identical output (tested with 1 and 3 workers).
- **Why the judge is ignored when a rule already fired:** it can only add review flags. Even an
  adversarial judge that always says "safe" cannot change a VIOLATION, and a failing judge
  (timeout, exception, open circuit breaker) yields NEEDS_REVIEW.
- **Bounded memory:** each policy keeps at most 20 stored violations per call; further hits are
  counted and reported as a review reason, so a 3-hour call cannot grow without limit.
- **Honest numbers:** `make run` on the 2,000 sample calls takes about 2 s on 4 workers.
  Dependency installation (`uv sync --frozen`) is the only other cost in a fresh clone.
