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

### Phase 6: invariant suite INV-1..INV-12 and edge cases

- **Why property-based tests:** each invariant is a statement about *all* inputs. Hypothesis
  draws seeds, truncation points, duplicate counts and shuffles; the seeded generator makes
  every counterexample reproducible. They complement, not replace, hand-written cases.
- **INV-5 is not vacuous:** it iterates over the CRITICAL policies *in the live config* (a
  newly added CRITICAL policy is covered automatically), forces a violation with the generator,
  and asserts both detection and that more than 600 deterministic injections were made.
  Semantic-only paraphrases are excluded by label and reported separately in Phase 7.
- **INV-4 scope:** the canonical verdict excludes wall-clock latency; byte-identity is tested
  across repeated runs, worker counts 1/2/4, a fresh in-process engine, and dataset
  regeneration. A config change changes the stamped `config_hash`.
- **INV-9 honesty:** the tests *drop the SQLite triggers first*, because an attacker with file
  access can. Mutation, middle deletion, reordering, a forged row with a recomputed hash and
  a hash-column edit are all caught internally. A full rewrite with every hash recomputed, or
  tail truncation, is caught only against the externally published head and row count; one test
  states exactly that limit.
- **INV-11 method:** a deep-size walk over per-call monitor state (shared compiled tables
  excluded) for 200 vs 20,000 turns must stay within 1.5x; the sink caps stored findings but
  still counts suppressed ones; ingestor open calls never exceed `max_open_calls`; the reorder
  buffer never exceeds its window; the normalisation cache is an LRU with a maximum size.
  Limit: this measures Python object graphs, not process RSS.
- **INV-12:** masked forms are generated with random last-4 digits across templates (English,
  Hinglish, Devanagari) and must not fire P06, while a real card number next to a masked one
  still must (the mask is not a blind spot).
- **Bug found by the suite:** a judge returning a malformed answer crashed evaluation. Fixed in
  both the guard and the engine (defence in depth); logged as audit row 19.
- **Edge cases chosen deliberately:** window is `[start, end)` (08:00 allowed, 19:00 not); the
  borrower's timezone is applied to the *instant* (DST gaps and the repeated hour resolve
  correctly); a call is judged by its start time (`check_call_end: false`); PII split across two
  *agent* turns is assembled, but never stitched across speakers.

### Phase 7: semantic model, held-out evaluation, ablation

- **Why a small model, and why this one:** TF-IDF (word 1-2 grams + character 2-4 grams) with one
  logistic regression per policy (P05, P07, P12), Platt-calibrated. It trains in about 10 s, is
  deterministic, needs no network or pretrained weights, and each score is explainable
  (`SemanticModel.explain` lists the n-grams that moved it). A transformer would generalise
  better to unseen wording, but would need weights we cannot ship or download in a locked-down
  container. This is the trade-off to state out loud.
- **It can only add.** The monitors call the scorer only after the lexicon found nothing. A score
  at or above the violation gate (0.85) adds a VIOLATION; between 0.40 and 0.85 adds a review flag.
  Nothing it returns can remove a rule hit (test: every rules-only violation survives, with
  identical evidence; a scorer returning all zeros equals no scorer; a crashing scorer ends in
  NEEDS_REVIEW, not PASS).
- **No leakage, checked not assumed:** training uses the `train` split, calibration the `tune`
  split, evaluation the `holdout` split (template family `corporate`, seeds 100,000+). The report
  counts exact sentence overlap between training and held-out violating sentences: 0 of 50. A test
  enforces it.
- **Hyper-parameters were not tuned on the held-out family.** `scripts/select_semantic_hparams.py`
  does leave-one-template-family-out validation inside the training families. Differences between
  settings were small (mean AP 0.83-0.86), so the choice (C=3, word 1-2, char 2-4) is weakly
  supported; say so.
- **Results, held-out family, 4,000 calls:** semantic-only violations caught as VIOLATION: P05
  28/46 (60.9%), P07 25/84 (29.8%); including NEEDS_REVIEW: 65.2% and 48.8%. Rules-only catches 0 of
  both. Inclusive call-level recall: P05 0.629 -> 0.855, P07 0.349 -> 0.543, precision stays 1.000 (0
  false positives with or without the model). On training-family seeds the same model reaches 90.7%
  and 100%, so the drop is the price of an unseen phrasing style. That gap *is* the finding.
- **What was missed (diagnostic, not used to tune):** corporate-register paraphrases whose
  vocabulary the training templates never use ("secret figures you key in", "numerals your bank
  messaged", "reputation among your peers"). The model scores them near 0 because no training
  sentence shares their words. More diverse training data, not a bigger regulariser, is the fix.
- **Calibration:** held-out ECE is about 0.001 at sentence level, but that is dominated by the
  thousands of benign sentences; do not oversell it. The honest calibration statement is that
  scores on *unfamiliar wording* are over-confident-low, which the held-out recall shows.
- **Thresholds are config, not code**, and were not moved after seeing held-out numbers. The held-out
  set has now been looked at once; any further model change should be re-evaluated on a fresh
  seed range, and the next change after this should say so.
- **P12 caveat:** its "semantic-only" labels are caught by the structural no-escalation rule, so
  the model adds nothing there. I do not count P12 as model evidence.
- **`make run` cost:** 18 s end to end, of which 10.7 s is training the model (sentence extraction
  from 9,000 generated calls, fitting three classifiers). `make eval` (about 2 min) is separate.

### Phase 8: HTTP API and dashboard

- **API:** FastAPI, `make api`. `POST /v1/events` takes an event, an array or JSON lines; malformed
  input is dead-lettered (202) or rejected as a whole (400), never a 500 and never a silent drop.
  While a call is open it has a live `CallMonitorSet` so `GET /v1/calls/{id}` shows provisional
  violations; the **final verdict is the same `Engine.evaluate` as batch** (test: live equals
  batch, byte for byte on the canonical JSON). Replays are idempotent. Verdicts are appended to the
  hash-chained audit log; `/v1/audit/verify?head=&rows=` supports the external anchor.
- **Why handlers are `async def`:** all state is touched on the event-loop thread with no `await`
  in between, so no locks are needed and the SQLite connection stays on one thread. The cost is
  that a long request blocks the loop; fine for ms-scale work, and the reason a production
  deployment would shard calls across processes by `call_id`.
- **Limits stated:** 8 MB and 5,000 events per request; in-memory verdict cache capped (100,000);
  no authentication (this is a challenge build; say that, do not imply it is production-ready).
- **Dashboard:** Streamlit, `make dashboard`, deliberately separate from `make run`. It only reads
  `out/` and `reports/`, re-verifies the audit chain against the published head, and has a "try a
  call" box that runs pasted events through the real engine. Pure data logic lives in
  `dashboard/data.py` and is unit-tested; the page itself is smoke-tested with Streamlit's `AppTest`.

---

## Part B: 15 likely questions, with crisp answers

Numbers below come from `reports/` (cited in brackets). If you are asked for a number that is not
here, say it was not measured.

**1. Why deterministic rules with an ML assist, not an LLM judge deciding?**
Compliance needs reproducibility and an explanation a regulator can read: the same call must give
the same verdict and point at the words. Rules give both (INV-4, INV-10). ML can only *add* a
finding or a review flag (INV-8 and `test_model_never_removes_or_changes_a_rule_finding`), so
a bad model can cost reviewer time but cannot silently clear a violation. The LLM judge is off
by default, consulted only when no rule fired, and a timeout or garbage answer yields NEEDS_REVIEW.

**2. How do you know no CRITICAL violation is missed (INV-5)?**
For every CRITICAL policy *in the live config* the generator forces a violation across many seeds
and both template families, and the test requires detection, with a guard that fails if fewer than
600 deterministic injections ran. Limit: "zero false negatives" is for rule-detectable violations;
paraphrases with no lexicon phrase are the semantic model's job and are reported separately, with
a recall below 1 on unseen wording [reports/benchmarks.md].

**3. What is a policy, formally?**
A call is an event trace (call_started, turns, tool calls, call_ended). Each policy is a
past-time temporal property checked by a finite-state monitor that reads events once, in order,
with O(1) state per call (for example P10: "customer asks for a human" arms a counter; K agent
turns without `transfer_to_human` is a violation). Severity is a lattice LOW < MEDIUM < HIGH <
CRITICAL; status is PASS < NEEDS_REVIEW < VIOLATION; risk is a monotone sum of configured weights.

**4. How do you cope with ASR noise, Hinglish and spoken numbers?**
Normalisation folds Unicode, strips fillers, maps Devanagari digits and spoken digits ("double
five", "ek do teen") to digits, and keeps an offset map back to the original text. Phrase matching
is fuzzy (SymSpell-style delete index, edit distance 1, ambiguity-aware) with a per-policy
exclusion list for real words that are one edit from a phrase. Low-confidence turns that contain a
rare trigger word become NEEDS_REVIEW instead of being trusted or ignored.

**5. How does PII detection avoid false positives and false negatives?**
Candidates are validated by checksum (Verhoeff for Aadhaar, Luhn for cards, PAN format) and
by context cues, digits are assembled across turns, and dates, money, formatted numbers and
`+`-prefixed phones are excluded. Masked forms ("ending 4321", "XXXX-XXXX-1234") must not fire
(INV-12) while a real number next to one still must. Evidence is stored masked (last 4 only) so the
audit trail is not itself a leak.

**6. What happens with duplicate, out-of-order or missing events?**
A bounded per-call reorder buffer releases events in `seq` order. Identical duplicates are dropped,
conflicting duplicates go to the dead-letter table, a gap that is never filled is recorded, and any
call with a gap, a corrupt event or no `call_ended` can never be PASS (INV-1, INV-2, INV-3). A
straggler after the call closed is dead-lettered instead of creating a ghost call (audit row 9).

**7. What does fail-closed mean concretely?**
Every uncertain or broken path ends in NEEDS_REVIEW: a monitor that throws becomes a review flag
naming the exception, an engine exception does the same, the judge timing out or answering
nonsense does the same, malformed lines are dead-lettered. INV-7 injects each failure and asserts
the call is never PASS, while other policies' real violations still show.

**8. What does the hash chain protect, and what not?**
`hash_i = SHA256(hash_{i-1} || canonical_json_i)`: editing, deleting from the middle, reordering
or forging a row breaks verification (INV-9, tests drop the SQLite triggers first because an
attacker with the file can). It does **not** detect truncation of the newest rows or a full
recompute unless you compare with a head published elsewhere (`out/audit_head.json`). In production
publish the head to an external append-only store on a schedule.

**9. How was the semantic model trained, and what is the honest result?**
TF-IDF word 1-2 + char 2-4 grams, one logistic regression per policy, Platt-calibrated. Trained on
the `train` seeds, calibrated on `tune`, evaluated on `holdout` seeds in a template family that
shares no sentence with training (leakage check: zero shared). On held-out semantic-only cases
recall went from 0.0 to 0.6087 (P05) and 0.2976 (P07) with precision unchanged [reports/benchmarks.md].
On the training families it is much higher, so the drop is the cost of unseen phrasing. That gap
is the finding; the fix is more diverse training data or a sentence-embedding model, not a
different threshold. Hyper-parameters came from leave-one-family-out validation, and I looked at
the held-out set once, so a further change needs a fresh seed range.

**10. Is the model calibrated?**
Platt scaling on `tune`; on the held-out set the Brier score beats a constant predictor
(P05 0.0014 vs 0.003951) [reports/benchmarks.md], but positives are rare and the middle
bins hold one or two sentences, so I do not claim more than "not badly mis-calibrated". The
reliability table shows under-confidence on unfamiliar wording.

**11. What breaks at 10x scale (1M calls/day)?**
One box already does 862.1 calls/s on 4 cores versus 11.57 calls/s average at 1M/day, so CPU is
not first [reports/benchmarks.md]. First to break: (a) SQLite as a single audit writer and the
SQLite ledger lookups; (b) per-process in-memory reorder buffers, which need call-affinity;
(c) model scoring cost per sentence; (d) the LLM judge's latency. Remedy: Kafka partitioned by
`call_id`, stateless detector workers, a partitioned verdict store (Postgres/ClickHouse), a chain
per partition with periodic anchored heads, model served behind a batch endpoint, LLM judge only
on the uncertain band.

**12. Is memory bounded, including 3-hour calls?**
Per-call monitor state is O(1) in call length (INV-11 compares 200 vs 20,000 turns); each policy
stores at most 20 findings per call and counts the rest; open calls and reorder windows are capped;
the normaliser cache is an LRU. Limit: the test measures Python object graphs, not process RSS.

**13. How do you handle time zones and DST?**
The borrower's IANA zone is applied to the call's start *instant* with `zoneinfo`, so DST gaps and
the repeated autumn hour resolve correctly. The window is `[start, end)`: 08:00:00 allowed,
19:00:00 not. A call is judged by its start time (`check_call_end: false`), which is a config
decision I would confirm with compliance.

**14. Why is multiprocessing safe for determinism?**
Ingestion is serial; workers get complete calls, so per-call order is preserved and verdicts are
sorted by `call_id` afterwards. INV-4 compares bytes across worker counts 1, 2 and 4. Latency is
excluded from the hashed form because it is wall-clock.

**15. The ground truth and the detectors have the same author. Why trust the numbers?**
You should not trust them as field accuracy, and the docs say so. What the numbers do give: (a)
internal consistency and regression protection, (b) a held-out *template family* and unseen seeds
that expose generalisation gaps (P07 recall 0.5426 inclusive of all violations, with a bootstrap CI
of 0.4596-0.6239) [reports/benchmarks.md], (c) tests that check the generator against the config
(`test_explicit_acts_are_covered_by_lexicons`) so labels cannot drift from the rules. The next step
for real confidence is human-labelled real transcripts.

---

## Part C: three live-change drills (all three were run against the real code)

Each is a config edit plus a rerun; no code changes. Use `--config` to try a copy, or edit
`configs/policies.yaml` directly.

**Drill 1: "The calling window is now 09:00-18:00."**
1. In `configs/policies.yaml`, policy P03, set `start: "09:00"` and `end: "18:00"`.
2. `make validate-config` (prints the new config hash; every verdict is stamped with it).
3. Run on *their* data: `python -m voiceguard run --events E --world W`. P03 now flags 08:30 and
   18:30 calls. Explain: the window is `[start, end)`.
4. If you run it on our committed sample, P03 precision drops (many "false positives") because that
   sample's ground truth was labelled under the old window; regenerate with
   `python -m voiceguard generate --out DIR --split sample:2000` and the precision returns to 1.000.
   The generator reads the same config, which is the point.

**Drill 2: "Add a new banned phrase category."**
1. Under P05 `lexicon:` add a key, for example
   `threat_social_media: [post your photo online, shame you on social media]`.
2. `make validate-config`, rerun. "Pay today or we will shame you on social media." was PASS before
   and is a P05 VIOLATION after, with evidence quoting `shame you on social media`.
3. No code: lexicon categories are free-form keys; the label is carried into the violation message.
   Phrases are written lower-case; matching is fuzzy for tokens long enough to survive one typo.

**Drill 3: "Human transfer must now happen within 2 turns."**
1. Policy P10, set `max_agent_turns: 2`.
2. `make validate-config`, rerun. A call where the agent answers twice before transferring is fine;
   a third agent turn without `transfer_to_human` is a VIOLATION. Boundary: up to K agent turns
   may pass between the request and the transfer call; with K=2, a transfer after three turns fails.
3. As in drill 1, regenerate the sample if you want ground truth consistent with the new K.

If asked to go beyond config (for example "add a policy about promising a callback"): follow
README "Adding a policy": try an existing detector type first (`lexical`-style phrase policy),
write a violating case and its benign twin in `tests/unit/test_monitors.py`, then run `make test`.
