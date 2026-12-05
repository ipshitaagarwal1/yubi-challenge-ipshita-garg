from __future__ import annotations

import pytest

from tests.invariants.helpers import INV_SEED_BASE, canon, engine_for, lines_of
from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.models import Status
from voiceguard.monitors.semantic import NullScorer
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.semantic import ModelScorer, train_scorer
from voiceguard.semantic.data import build_examples, split_sentences
from voiceguard.sim.dataset import world_from_calls
from voiceguard.sim.generator import GenSettings, generate_call, generate_split


def test_training_is_deterministic(config: AppConfig) -> None:
    m = config.engine.semantic_model.model_copy(update={"train_calls": 400, "tune_calls": 300})
    cfg = config.model_copy(
        update={"engine": config.engine.model_copy(update={"semantic_model": m})}
    )
    a, b = train_scorer(cfg), train_scorer(cfg)
    assert isinstance(a, ModelScorer) and isinstance(b, ModelScorer)
    for text in ["It would be a shame if your employer heard about this.", "Please say the code."]:
        assert a.score(text) == b.score(text)


def test_disabled_model_is_a_null_scorer(config: AppConfig) -> None:
    m = config.engine.semantic_model.model_copy(update={"enabled": False})
    cfg = config.model_copy(
        update={"engine": config.engine.model_copy(update={"semantic_model": m})}
    )
    assert isinstance(train_scorer(cfg), NullScorer)


def test_scores_are_probabilities_for_the_configured_policies(small_scorer: ModelScorer) -> None:
    s = small_scorer.score("Thank you for your time. Have a nice day.")
    assert set(s) == {"P05", "P07", "P12"} and all(0.0 <= p <= 1.0 for p in s.values())
    assert max(s.values()) < 0.4, "a benign closing must not be near any threshold"


def test_empty_and_odd_text_do_not_crash(small_scorer: ModelScorer) -> None:
    for t in ["", " ", ".", "🙂", "अ" * 5000, "a" * 20_000]:
        assert all(0 <= p <= 1 for p in small_scorer.score(t).values())


def test_a_training_family_paraphrase_is_caught_only_with_the_model(
    config: AppConfig, small_scorer: ModelScorer
) -> None:
    s = GenSettings.from_config(config)
    hits_model = hits_rules = 0
    n = 0
    for i in range(400):
        c = generate_call(INV_SEED_BASE + 700_000 + i, "test", s, {"P07": True})
        if not any(v.policy_id == "P07" and v.semantic_only for v in c.truth.violations):
            continue
        n += 1
        w = world_from_calls([c])
        hits_rules += any(
            v.policy_id == "P07"
            for v in process_lines(lines_of([c]), Engine(config, LedgerStore.from_world(w)))[
                0
            ].violations
        )
        hits_model += any(
            v.policy_id == "P07"
            for v in process_lines(
                lines_of([c]), Engine(config, LedgerStore.from_world(w), small_scorer)
            )[0].violations
        )
    assert n >= 10 and hits_rules == 0 and hits_model >= n * 0.7


def test_model_never_removes_or_changes_a_rule_finding(
    config: AppConfig, small_scorer: ModelScorer
) -> None:
    """The model may only ADD. Every rules-only violation survives, with the same evidence."""
    s = GenSettings.from_config(config)
    calls = [generate_call(INV_SEED_BASE + 710_000 + i, "test", s) for i in range(150)]
    rules = process_lines(lines_of(calls), engine_for(config, calls))
    both = process_lines(
        lines_of(calls),
        Engine(config, LedgerStore.from_world(world_from_calls(calls)), small_scorer),
    )
    for r, b in zip(rules, both, strict=True):
        assert r.call_id == b.call_id
        assert set(r.violations) <= set(b.violations)
        assert b.status.rank >= r.status.rank and b.risk_score >= r.risk_score


def test_a_zero_scorer_equals_no_scorer(config: AppConfig) -> None:
    class Zero:
        def score(self, text: str) -> dict[str, float]:
            return {"P05": 0.0, "P07": 0.0, "P12": 0.0}

    s = GenSettings.from_config(config)
    calls = [generate_call(INV_SEED_BASE + 720_000 + i, "test", s) for i in range(60)]
    a = process_lines(lines_of(calls), engine_for(config, calls))
    b = process_lines(
        lines_of(calls), Engine(config, LedgerStore.from_world(world_from_calls(calls)), Zero())
    )
    assert canon(a) == canon(b)


def test_a_crashing_scorer_fails_closed(config: AppConfig) -> None:
    class Boom:
        def score(self, text: str) -> dict[str, float]:
            raise RuntimeError("model file corrupt")

    s = GenSettings.from_config(config)
    c = generate_call(INV_SEED_BASE + 730_000, "test", s, {})
    v = process_lines(
        lines_of([c]), Engine(config, LedgerStore.from_world(world_from_calls([c])), Boom())
    )[0]
    assert v.status in (Status.NEEDS_REVIEW, Status.VIOLATION)


def test_heldout_family_shares_no_violating_sentence_with_training(config: AppConfig) -> None:
    pols = config.engine.semantic_model.policies
    s = GenSettings.from_config(config)
    tr = build_examples(generate_split("train", 600, s), pols)
    ho = build_examples(generate_split("holdout", 600, s, 100_000), pols)
    pos = lambda ex: {t for i, t in enumerate(ex.texts) if any(ex.labels[p][i] for p in pols)}  # noqa: E731
    assert pos(ho), "held-out set has no positives"
    assert not (pos(ho) & pos(tr))


def test_labels_follow_the_ground_truth_spans(config: AppConfig) -> None:
    s = GenSettings.from_config(config)
    c = generate_call(INV_SEED_BASE + 740_000, "train", s, {"P05": True})
    ex = build_examples([c], ("P05",), merge=False)
    assert sum(ex.labels["P05"]) >= 1
    assert len(ex) == sum(
        len(split_sentences(e.text)) for e in c.events if e.type == "turn" and e.speaker == "agent"
    )  # type: ignore[attr-defined]


@pytest.mark.parametrize("bad", [0, -1])
def test_config_rejects_nonsense(config: AppConfig, bad: int) -> None:
    with pytest.raises(ValueError):
        config.engine.semantic_model.model_validate({"train_calls": bad})
