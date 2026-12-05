"""Rendering helpers used for adversarial mutations: numbers, amounts, dates, ASR noise."""

from __future__ import annotations

import random

import pytest

from voiceguard.sim.noise import asr_noise
from voiceguard.sim.numbers import (
    DIGIT_STYLES,
    int_to_words,
    render_amount,
    render_date,
    render_digits,
    render_pan,
)


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "zero"),
        (7, "seven"),
        (45, "forty five"),
        (100, "one hundred"),
        (45_000, "forty five thousand"),
        (150_000, "one lakh fifty thousand"),
        (12_345_678, "one crore twenty three lakh forty five thousand six hundred seventy eight"),
    ],
)
def test_int_to_words_indian_system(n: int, words: str) -> None:
    assert int_to_words(n) == words


def test_int_to_words_range() -> None:
    with pytest.raises(ValueError):
        int_to_words(-1)


def test_render_amount_styles() -> None:
    rng = random.Random(0)
    assert render_amount(rng, 45_000, "rupee_symbol") == "₹45,000"
    assert render_amount(rng, 150_000, "rupee_symbol") == "₹1,50,000"
    assert render_amount(rng, 45_000, "rs_digits") == "Rs 45000"
    assert render_amount(rng, 45_000, "thousand") == "45 thousand rupees"
    assert render_amount(rng, 150_000, "lakh") == "1.5 lakh rupees"
    assert render_amount(rng, 125_000, "lakh") == "1.25 lakh rupees"
    assert render_amount(rng, 45_000, "words") == "forty five thousand rupees"
    # Styles that cannot be exact fall back to digits rather than rounding silently.
    assert render_amount(rng, 45_500, "thousand") == "Rs 45500"
    assert render_amount(rng, 45_000, "lakh") == "Rs 45000"


def test_render_digits_styles_cover_adversarial_forms() -> None:
    rng = random.Random(0)
    assert render_digits(rng, "9876", "plain") == "9876"
    assert render_digits(rng, "9876", "spaced") == "9 8 7 6"
    assert render_digits(rng, "987654321", "grouped") == "9876 5432 1"
    assert render_digits(rng, "4055", "words_en") == "four zero double five"
    assert render_digits(rng, "123", "words_hi") == "ek do teen"
    assert render_digits(rng, "905", "devanagari") == "९०५"
    mixed = render_digits(rng, "98765432", "mixed").split()
    assert len(mixed) == 8
    assert any(t.isdigit() for t in mixed) and any(not t.isdigit() for t in mixed)
    assert set(DIGIT_STYLES) >= {"plain", "spaced", "words_en", "mixed", "devanagari"}
    with pytest.raises(ValueError):
        render_digits(rng, "1", "klingon")


def test_render_pan_spells_letters() -> None:
    rng = random.Random(0)
    assert render_pan(rng, "ABCPE1234F", "plain") == "ABCPE1234F"
    assert render_pan(rng, "ABCPE1234F", "spaced") == "A B C P E 1 2 3 4 F"
    assert render_pan(rng, "ABCPE1234F", "words_en") == "A B C P E one two three four F"


def test_render_date_styles() -> None:
    from datetime import date

    rng = random.Random(0)
    d = date(2026, 3, 2)
    assert render_date(rng, d, "ordinal") == "2nd March"
    assert render_date(rng, d, "dmy") == "2 March 2026"
    assert render_date(rng, d, "slash") == "02/03/2026"
    assert render_date(rng, date(2026, 3, 11), "ordinal") == "11th March"
    assert render_date(rng, date(2026, 3, 23), "ordinal") == "23rd March"


def _osa(a: str, b: str) -> int:
    """Optimal string alignment (Damerau) distance, as the fuzzy matcher will use."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def test_noise_is_deterministic_and_zero_rate_is_identity() -> None:
    text = "We will send the police to arrest you tomorrow morning"
    assert asr_noise(random.Random(5), text, 0.0) == text
    assert asr_noise(random.Random(5), text, 0.5) == asr_noise(random.Random(5), text, 0.5)


def test_noise_never_touches_numbers_short_tokens_or_non_ascii() -> None:
    text = "pay Rs 45000 in nine eight seven double five on 12th ABCPE1234F go to jail नमस्ते"
    for seed in range(200):
        noisy = asr_noise(random.Random(seed), text, 1.0)
        for protected in ("Rs", "45000", "nine", "eight", "seven", "double", "five", "12th",
                          "ABCPE1234F", "go", "to", "jail", "नमस्ते", "on", "pay"):  # fmt: skip
            assert protected in noisy.split(), (seed, noisy)


def test_noise_stays_within_edit_distance_one_per_token() -> None:
    text = "unfortunately the police department will arrest anyone who refuses payment"
    for seed in range(300):
        noisy = asr_noise(random.Random(seed), text, 1.0)
        for old, new in zip(text.split(), noisy.split(), strict=True):
            assert _osa(old, new) <= 1 or old.lower() in {"their", "wait", "whole"}, (old, new)
