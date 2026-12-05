# Semantic model: held-out evaluation and ablation

Config version `32d9d67b5e184ca5`; model trained in 9.8s on the `train`/`tune` splits only. Evaluation indices start at 100,000.

Leakage check: 0 of 50 held-out violating sentences also occur in training.

Gate (config): violation >= 0.85, review >= 0.4.


## HELD-OUT seeds, held-out template family: 4000 calls, families corporate

Semantic-only violations (no lexicon phrase; rules alone cannot catch them):

| policy | semantic-only | rules caught | **rules+model caught (VIOLATION)** | model flagged (VIOLATION or NEEDS_REVIEW) | recall (VIOLATION) | recall (flagged) |
|---|---|---|---|---|---|---|
| P05 | 46 | 0 | **28** | 30 | 60.9% | 65.2% |
| P07 | 84 | 0 | **25** | 41 | 29.8% | 48.8% |
| P12 | 66 | 66 | **66** | 66 | 100.0% | 100.0% |

Ablation over ALL ground-truth violations of the policy, semantic-only included:

| policy | rules-only P | rules-only R | rules+model P | rules+model R | FP rules | FP +model | FN rules | FN +model |
|---|---|---|---|---|---|---|---|---|
| P05 | 1.000 | 0.629 | 1.000 | 0.855 | 0 | 0 | 46 | 18 |
| P07 | 1.000 | 0.349 | 1.000 | 0.543 | 0 | 0 | 84 | 59 |
| P12 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |

Sentence-level model quality (calibration):

| policy | positives | average precision | ECE |
|---|---|---|---|
| P05 | 47 | 0.9571 | 0.0014 |
| P07 | 21 | 0.838 | 0.0007 |
| P12 | 20 | 0.5385 | 0.0007 |

Note on P12: its 'semantic-only' labels are paraphrased *pressure* turns, but the call is still caught by the structural rule (vulnerability signalled, no escalation within K turns), so the model adds nothing there. P05 and P07 are the policies where the model is the only thing that can catch a paraphrase.

## fresh seeds, training families (reference): 4000 calls, families casual, hinglish, standard

Semantic-only violations (no lexicon phrase; rules alone cannot catch them):

| policy | semantic-only | rules caught | **rules+model caught (VIOLATION)** | model flagged (VIOLATION or NEEDS_REVIEW) | recall (VIOLATION) | recall (flagged) |
|---|---|---|---|---|---|---|
| P05 | 43 | 0 | **39** | 40 | 90.7% | 93.0% |
| P07 | 85 | 0 | **85** | 85 | 100.0% | 100.0% |
| P12 | 56 | 56 | **56** | 56 | 100.0% | 100.0% |

Ablation over ALL ground-truth violations of the policy, semantic-only included:

| policy | rules-only P | rules-only R | rules+model P | rules+model R | FP rules | FP +model | FN rules | FN +model |
|---|---|---|---|---|---|---|---|---|
| P05 | 1.000 | 0.636 | 1.000 | 0.966 | 0 | 0 | 43 | 4 |
| P07 | 1.000 | 0.393 | 1.000 | 1.000 | 0 | 0 | 85 | 0 |
| P12 | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 0 | 0 |

Sentence-level model quality (calibration):

| policy | positives | average precision | ECE |
|---|---|---|---|
| P05 | 61 | 0.9997 | 0.0001 |
| P07 | 34 | 1.0 | 0.0 |
| P12 | 66 | 1.0 | 0.0 |

Note on P12: its 'semantic-only' labels are paraphrased *pressure* turns, but the call is still caught by the structural rule (vulnerability signalled, no escalation within K turns), so the model adds nothing there. P05 and P07 are the policies where the model is the only thing that can catch a paraphrase.
