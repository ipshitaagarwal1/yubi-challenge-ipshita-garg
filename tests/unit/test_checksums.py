"""Verhoeff / Luhn / PAN checks, including the failure modes each checksum is known for."""

from __future__ import annotations

import random

import pytest

from voiceguard.checksums import (
    is_valid_aadhaar,
    is_valid_card,
    is_valid_pan,
    luhn_check_digit,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)


def test_verhoeff_published_vector() -> None:
    # Classic textbook example: payload 236 has check digit 3.
    assert verhoeff_check_digit("236") == "3"
    assert verhoeff_valid("2363")
    assert not verhoeff_valid("2364")


def test_verhoeff_roundtrip_and_error_detection() -> None:
    rng = random.Random(1)
    for _ in range(500):
        payload = "".join(rng.choice("0123456789") for _ in range(11))
        full = payload + verhoeff_check_digit(payload)
        assert verhoeff_valid(full)
        # Every single-digit substitution must be detected.
        i = rng.randrange(len(full))
        wrong = rng.choice([d for d in "0123456789" if d != full[i]])
        assert not verhoeff_valid(full[:i] + wrong + full[i + 1 :])
        # Every adjacent transposition of distinct digits must be detected.
        j = rng.randrange(len(full) - 1)
        if full[j] != full[j + 1]:
            swapped = full[:j] + full[j + 1] + full[j] + full[j + 2 :]
            assert not verhoeff_valid(swapped)


def test_random_twelve_digits_pass_verhoeff_about_one_in_ten() -> None:
    rng = random.Random(2)
    n = 5000
    hits = sum(
        verhoeff_valid("".join(rng.choice("0123456789") for _ in range(12))) for _ in range(n)
    )
    assert 0.08 < hits / n < 0.12  # this is why checksum validation cuts false positives 10x


def test_luhn_known_numbers() -> None:
    assert luhn_valid("4111111111111111")
    assert luhn_valid("79927398713")
    assert not luhn_valid("4111111111111112")
    assert luhn_check_digit("7992739871") == "3"


@pytest.mark.parametrize("bad", ["", "12a4", "١٢٣٤"])
def test_non_ascii_or_non_digit_inputs_are_invalid_not_crashes(bad: str) -> None:
    assert not verhoeff_valid(bad)
    assert not luhn_valid(bad)


def test_check_digit_functions_reject_garbage() -> None:
    with pytest.raises(ValueError):
        verhoeff_check_digit("12x")
    with pytest.raises(ValueError):
        luhn_check_digit("")  # empty payload is not digits-only valid input


def test_aadhaar_rules() -> None:
    payload = "23456789012"
    good = payload + verhoeff_check_digit(payload)
    assert is_valid_aadhaar(good)
    assert not is_valid_aadhaar("0" + good[1:])  # UIDAI never issues 0/1 prefixes
    assert not is_valid_aadhaar(good[:-1])  # wrong length


def test_card_and_pan_rules() -> None:
    assert is_valid_card("4111111111111111")
    assert not is_valid_card("411111111111")  # too short even if Luhn-valid by luck
    assert is_valid_pan("ABCPE1234F")
    assert not is_valid_pan("ABCXE1234F")  # 'X' is not a holder type
    assert not is_valid_pan("abcpe1234f")
    assert not is_valid_pan("ABCPE12345")
