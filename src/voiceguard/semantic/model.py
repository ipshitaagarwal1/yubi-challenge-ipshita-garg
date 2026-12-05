"""TF-IDF (word + character n-grams) + one logistic regression per policy, Platt-calibrated.

Why this and not a transformer: it trains in seconds on a laptop, is fully deterministic, needs no
network or pretrained weights, and its decisions are inspectable (see ``explain``). Its limit is
equally plain: it only generalises as far as shared vocabulary and word shapes reach, which the
held-out template family measures honestly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import hstack, spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from voiceguard.config.schema import AppConfig, SemanticModelConfig
from voiceguard.detectors.sentences import sentence_starts
from voiceguard.monitors.semantic import NullScorer, SemanticScorer
from voiceguard.semantic.data import Examples, build_examples, split_sentences
from voiceguard.sim.generator import GenSettings, generate_split


@dataclass
class _Platt:
    a: float
    b: float

    def __call__(self, d: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * d + self.b)))


class SemanticModel:
    def __init__(self, cfg: SemanticModelConfig) -> None:
        self.cfg = cfg
        self.word = TfidfVectorizer(
            analyzer="word", ngram_range=cfg.word_ngrams, min_df=cfg.min_df,
            sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
        )  # fmt: skip
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=cfg.char_ngrams, min_df=cfg.min_df, sublinear_tf=True
        )
        self.clf: dict[str, LogisticRegression] = {}
        self.platt: dict[str, _Platt] = {}

    # -- features ----------------------------------------------------------------------
    def _x(self, texts: list[str], fit: bool = False) -> spmatrix:
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    # -- training ----------------------------------------------------------------------
    def fit(self, train: Examples, tune: Examples) -> SemanticModel:
        x = self._x(train.texts, fit=True)
        xt = self._x(tune.texts)
        for p in self.cfg.policies:
            y = train.y(p)
            if y.sum() == 0:
                raise ValueError(f"no positive training sentences for {p}")
            clf = LogisticRegression(
                C=self.cfg.c, class_weight="balanced", max_iter=2000, solver="liblinear",
                random_state=self.cfg.seed,
            )  # fmt: skip
            clf.fit(x, y, sample_weight=train.w())
            self.clf[p] = clf
            # Platt scaling on the tune split: the raw margin is not a probability.
            d = clf.decision_function(xt)
            cal = LogisticRegression(C=1e4, solver="liblinear", random_state=self.cfg.seed)
            cal.fit(d.reshape(-1, 1), tune.y(p), sample_weight=tune.w())
            self.platt[p] = _Platt(float(cal.coef_[0, 0]), float(cal.intercept_[0]))
        return self

    # -- inference ---------------------------------------------------------------------
    def proba(self, sentences: list[str]) -> dict[str, np.ndarray]:
        if not sentences:
            return {p: np.zeros(0) for p in self.cfg.policies}
        x = self._x(sentences)
        return {p: self.platt[p](self.clf[p].decision_function(x)) for p in self.cfg.policies}

    def explain(self, sentence: str, policy: str, top: int = 8) -> list[tuple[str, float]]:
        """Largest contributions to the margin: which n-grams pushed the score."""
        x = self._x([sentence])
        names = np.concatenate(
            [self.word.get_feature_names_out(), self.char.get_feature_names_out()]
        )
        contrib = x.multiply(self.clf[policy].coef_[0]).toarray()[0]
        idx = np.argsort(-np.abs(contrib))[:top]
        return [(str(names[i]), float(contrib[i])) for i in idx if contrib[i] != 0]


class ModelScorer:
    """``SemanticScorer`` over a trained model: per policy, the max over the turn's sentences."""

    def __init__(self, model: SemanticModel, cache_size: int = 8192) -> None:
        self.model = model
        self._cached = lru_cache(maxsize=cache_size)(self._score)

    def _score(self, text: str) -> tuple[tuple[str, float], ...]:
        sents = [s for _, _, s in split_sentences(text)] or [text]
        probs = self.model.proba(sents)
        return tuple((p, float(a.max())) for p, a in sorted(probs.items()))

    def score(self, text: str) -> Mapping[str, float]:
        return dict(self._cached(text))

    def sentence_starts(self, text: str) -> list[int]:  # pragma: no cover - convenience
        return sentence_starts(text)


def train_scorer(cfg: AppConfig, settings: GenSettings | None = None) -> SemanticScorer:
    """Train from the generator's ``train`` and ``tune`` splits. Deterministic and ~seconds."""
    m = cfg.engine.semantic_model
    if not m.enabled:
        return NullScorer()
    settings = settings or GenSettings.from_config(cfg)
    train = build_examples(generate_split("train", m.train_calls, settings), m.policies)
    tune = build_examples(generate_split("tune", m.tune_calls, settings), m.policies)
    return ModelScorer(SemanticModel(m).fit(train, tune))
