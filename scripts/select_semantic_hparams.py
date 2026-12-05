"""Choose semantic-model hyper-parameters by leave-one-template-family-out validation.

Only the training families (standard, casual, hinglish) are used; the held-out ``corporate``
family is never touched. For each fold one family is withheld from training *and* calibration
and used as the validation set, which mimics "a phrasing style the model has never seen".

    uv run python scripts/select_semantic_hparams.py
"""

from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import average_precision_score

from voiceguard.config.loader import load_config
from voiceguard.semantic.data import Examples, build_examples
from voiceguard.semantic.model import SemanticModel
from voiceguard.sim.generator import GenSettings, generate_split

cfg = load_config(None)
m = cfg.engine.semantic_model
settings = GenSettings.from_config(cfg)
train = build_examples(generate_split("train", m.train_calls, settings), m.policies)
tune = build_examples(generate_split("tune", m.tune_calls, settings), m.policies)
FOLDS = ("standard", "casual")  # English folds; hinglish is a different language, not a style shift


def subset(ex: Examples, keep: set[str]) -> Examples:
    idx = [i for i, f in enumerate(ex.families) if f in keep]
    return Examples(
        [ex.texts[i] for i in idx], [ex.weights[i] for i in idx],
        {p: [v[i] for i in idx] for p, v in ex.labels.items()}, [ex.families[i] for i in idx],
    )  # fmt: skip


grid = itertools.product([1.0, 3.0, 10.0, 30.0], [(1, 2), (1, 3)], [(2, 4), (3, 5)])
print("C  word  char | mean over folds and policies: AP  recall@0.85  recall@0.40")
for c, w, ch in grid:
    cfg_m = m.model_copy(update={"c": c, "word_ngrams": w, "char_ngrams": ch})
    ap, r85, r40 = [], [], []
    for held in FOLDS:
        rest = {"standard", "casual", "hinglish"} - {held}
        mod = SemanticModel(cfg_m).fit(subset(train, rest), subset(tune, rest))
        val = subset(tune, {held}) if False else subset(train, {held})  # unseen *style*
        pr = mod.proba(val.texts)
        for p in m.policies:
            y = val.y(p)
            ap.append(average_precision_score(y, pr[p]))
            r85.append(float((pr[p][y == 1] >= 0.85).mean()))
            r40.append(float((pr[p][y == 1] >= 0.40).mean()))
    print(f"{c:<5} {w} {ch} | AP {np.mean(ap):.3f}  r85 {np.mean(r85):.3f}  r40 {np.mean(r40):.3f}")
