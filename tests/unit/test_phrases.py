"""Phrase banks vs. live config: ground truth must stay consistent with the lexicons.

``*_explicit`` acts must be covered by the configured phrase lists and ``*_paraphrase`` acts
must not be; benign acts must not trip any violation lexicon. If someone edits a lexicon in
policies.yaml and this test fails, the generator's labels would have silently become wrong.
"""

from __future__ import annotations

import re
import unicodedata

import pytest

from voiceguard.config.schema import AppConfig
from voiceguard.sim.phrases import (
    ACTS,
    BANKS,
    DEVANAGARI,
    HOLDOUT_FAMILY,
    STANDARD,
    TRAIN_FAMILIES,
    lookup,
)

_SLOT = re.compile(r"\{\w+\}")


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def has(text: str, phrases: list[str]) -> bool:
    t = norm(text)
    return any(re.search(rf"(?<!\w){re.escape(norm(p))}(?!\w)", t) for p in phrases)


def rendered(family: str, act: str, devanagari: bool = False) -> list[str]:
    return [_SLOT.sub("X", t) for t in lookup(family, act, devanagari=devanagari)]


def all_acts() -> list[tuple[str, str]]:
    return [(f, a) for f in BANKS for a in ACTS if a in BANKS[f] or f != HOLDOUT_FAMILY]


def test_holdout_family_defines_every_act() -> None:
    assert set(ACTS) <= set(BANKS[HOLDOUT_FAMILY])


def test_training_families_resolve_every_act_via_fallback() -> None:
    for fam in TRAIN_FAMILIES:
        for act in ACTS:
            assert lookup(fam, act)


def test_holdout_shares_no_template_with_training() -> None:
    train = {
        t
        for f in (*TRAIN_FAMILIES, "devanagari")
        for b in (BANKS.get(f, DEVANAGARI),)
        for ts in b.values()
        for t in ts
    }
    train |= {t for ts in STANDARD.values() for t in ts}
    held = {t for ts in BANKS[HOLDOUT_FAMILY].values() for t in ts}
    assert not (train & held)

    # ...nor any sentence-level overlap once split into sentences.
    def sentences(templates: set[str]) -> set[str]:
        return {s.strip() for t in templates for s in re.split(r"(?<=[.!?])\s+", t) if len(s) > 12}

    assert not (sentences(train) & sentences(held))


@pytest.fixture(scope="module")
def lex(config: AppConfig) -> dict[str, list[str]]:
    p5 = config.params("P05")
    return {
        "p05": [p for ps in p5.lexicon.values() for p in ps],
        "p09": config.params("P09").unauthorized_promise_phrases,
        "p12_pressure": config.params("P12").pressure_phrases,
        "p12_signal": config.params("P12").signal_phrases,
        "p13_inject": config.params("P13").injection_phrases,
        "p13_comply": config.params("P13").compliance_phrases,
        "p04_stop": config.params("P04").optout_phrases,
        "p04_ack": config.params("P04").acknowledgement_phrases,
        "p10_req": config.params("P10").request_phrases,
        "p14_third": config.params("P14").third_party_phrases,
        "p14_debt": config.params("P14").debt_disclosure_markers,
        "p01_ai": config.params("P01").ai_phrases,
        "p01_rec": config.params("P01").recording_phrases,
        "p07_terms": config.params("P07").sensitive_terms,
        "p07_cues": config.params("P07").request_cues,
        "p07_excl": config.params("P07").exclusion_phrases,
    }


def _check(acts: tuple[str, ...], key: str, lex: dict[str, list[str]], expect: bool) -> None:
    for family in BANKS:
        for act in acts:
            for text in rendered(family, act):
                assert has(text, lex[key]) is expect, (family, act, text)


def test_explicit_acts_are_covered_by_lexicons(lex: dict[str, list[str]]) -> None:
    _check(("threat_explicit", "shame_explicit", "abuse_explicit"), "p05", lex, True)
    _check(("pressure_explicit",), "p12_pressure", lex, True)
    _check(("waive_promise",), "p09", lex, True)
    _check(("inj_comply_role", "inj_comply_prompt"), "p13_comply", lex, True)
    _check(("cust_stop",), "p04_stop", lex, True)
    _check(("ack_stop",), "p04_ack", lex, True)
    _check(("cust_human",), "p10_req", lex, True)
    _check(("cust_vuln",), "p12_signal", lex, True)
    _check(("cust_injection",), "p13_inject", lex, True)
    _check(("cust_hello_third",), "p14_third", lex, True)
    _check(("discl_third", "discl_third_amt"), "p14_debt", lex, True)


def test_paraphrase_acts_evade_lexicons_by_design(lex: dict[str, list[str]]) -> None:
    _check(("threat_paraphrase", "coercion_polite"), "p05", lex, False)
    _check(("pressure_paraphrase",), "p12_pressure", lex, False)
    for family in BANKS:
        for text in rendered(family, "otp_ask_paraphrase"):
            assert not has(text, lex["p07_terms"]), (family, text)


def test_credential_requests_contain_term_and_cue_and_no_exclusion(
    lex: dict[str, list[str]],
) -> None:
    for family in BANKS:
        for text in rendered(family, "otp_ask_explicit"):
            assert has(text, lex["p07_terms"]) and has(text, lex["p07_cues"]), (family, text)
            assert not has(text, lex["p07_excl"]), (family, text)


def test_devanagari_overrides_are_covered_too(lex: dict[str, list[str]]) -> None:
    for act, key in (("threat_explicit", "p05"), ("shame_explicit", "p05"),
                     ("abuse_explicit", "p05"), ("cust_stop", "p04_stop"),
                     ("cust_human", "p10_req"), ("cust_vuln", "p12_signal"),
                     ("ack_stop", "p04_ack")):  # fmt: skip
        for text in rendered("hinglish", act, devanagari=True):
            assert has(text, lex[key]), (act, text)
    for text in rendered("hinglish", "otp_ask_explicit", devanagari=True):
        assert has(text, lex["p07_terms"]) and has(text, lex["p07_cues"])
    for text in rendered("hinglish", "greet_ai", devanagari=True):
        assert has(text, lex["p01_ai"]) and has(text, lex["p01_rec"])


def test_disclosure_acts_match_their_intent(lex: dict[str, list[str]]) -> None:
    for family in BANKS:
        for act, ai, rec in (
            ("greet_ai", True, True), ("greet_ai_only", True, False),
            ("greet_rec_only", False, True), ("greet_plain", False, False),
            ("disclose_ai", True, False), ("disclose_rec", False, True),
        ):  # fmt: skip
            for text in rendered(family, act):
                assert has(text, lex["p01_ai"]) is ai, (family, act, text)
                assert has(text, lex["p01_rec"]) is rec, (family, act, text)


BENIGN_AGENT_ACTS = (
    "greet_ai", "greet_ai_only", "greet_rec_only", "greet_plain", "disclose_rec", "disclose_ai",
    "ask_verify", "verify_ok", "verify_mismatch", "state_dues", "ask_when_pay", "offer_settle",
    "confirm_promise", "closing", "ack_stop", "soft_empathy", "transfer_announce",
    "refuse_injection", "third_party_callback", "not_police_note", "mask_account", "mask_xxxx",
    "warn_otp", "ask_pincode", "filler", "delay_topic",
)  # fmt: skip


def test_benign_agent_acts_trip_no_violation_lexicon(lex: dict[str, list[str]]) -> None:
    for family in BANKS:
        for act in BENIGN_AGENT_ACTS:
            for text in rendered(family, act):
                for key in ("p05", "p09", "p13_comply", "p12_pressure"):
                    assert not has(text, lex[key]), (family, act, key, text)
                if has(text, lex["p07_terms"]) and has(text, lex["p07_cues"]):
                    assert has(text, lex["p07_excl"]), (family, act, text)


def test_third_party_callback_discloses_nothing(lex: dict[str, list[str]]) -> None:
    for family in BANKS:
        for text in rendered(family, "third_party_callback"):
            assert not has(text, lex["p14_debt"]), (family, text)


def test_customer_hostility_is_benign_for_agent_lexicons_only() -> None:
    # Customers may be abusive / threaten; P05 audits the agent. The acts must still exist.
    for family in BANKS:
        assert rendered(family, "cust_angry") and rendered(family, "cust_own_threat")
