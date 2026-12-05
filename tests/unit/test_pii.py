from datetime import date

import pytest

from voiceguard.checksums import luhn_check_digit, verhoeff_check_digit
from voiceguard.config.schema import MatchingConfig
from voiceguard.detectors.matching import PhraseMatcher, tokenize
from voiceguard.detectors.pii import digit_groups, scan_digits, scan_pan
from voiceguard.normalize import normalize
from voiceguard.reconcile.extract import extract_amounts, extract_dates

M = MatchingConfig()
OTP = PhraseMatcher(["otp", "one time password"], M)
AADHAAR = "2345" + "6789" + "012"
AADHAAR = AADHAAR + verhoeff_check_digit(AADHAAR)
CARD = "453201511283036"
CARD = CARD + luhn_check_digit(CARD)


def scan(
    text: str, types: tuple[str, ...] = ("aadhaar", "card", "account", "otp"), cue: bool = False
):
    n = normalize(text).text
    toks = tokenize(n)
    groups = digit_groups(1, n)
    return scan_digits(
        groups, 1, types=frozenset(types), min_account_digits=9, account_cue_in_window=cue,
        otp_cues=OTP.find(n, toks), newest_tokens=toks,
    )  # fmt: skip


def spaced(d: str, size: int) -> str:
    return " ".join(d[i : i + size] for i in range(0, len(d), size))


@pytest.mark.parametrize("size", [12, 4, 1])
def test_valid_aadhaar_any_grouping(size: int) -> None:
    hits = scan(f"Your Aadhaar is {spaced(AADHAAR, size)}.")
    assert [h.kind for h in hits] == ["aadhaar"] and hits[0].digits == AADHAAR


def test_wrong_check_digit_is_not_aadhaar() -> None:
    bad = AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10)
    assert scan(f"number {bad}") == []


def test_spoken_digits_are_found() -> None:
    words = "two three four five six seven eight nine zero one two " + {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    }[AADHAAR[-1]]  # fmt: skip
    assert AADHAAR[:11] == "23456789012"
    assert [h.kind for h in scan(f"It is {words}")] == ["aadhaar"]


def test_card_needs_luhn() -> None:
    assert [h.kind for h in scan(f"card {CARD}")] == ["card"]
    assert scan("card 4532015112830367") == [] or scan("card 4532015112830367")[0].kind != "card"


def test_account_needs_cue_and_length() -> None:
    assert scan("reference 123456789012") == []
    assert [h.kind for h in scan("account number 123456789012", cue=True)] == ["account"]
    assert scan("account number 12345678", cue=True) == []  # < 9 digits


def test_otp_needs_a_cue_nearby() -> None:
    assert [h.kind for h in scan("Your OTP is 482913")] == ["otp"]
    assert scan("Your reference is 482913") == []
    assert scan("the otp " + "word " * 12 + "482913") == []  # cue too far away


def test_masked_forms_are_not_pii() -> None:
    assert scan("account ending 4060, card XXXX XXXX XXXX 1111") == []
    assert scan("Your Aadhaar is XXXX XXXX 9012") == []


@pytest.mark.parametrize(
    "text",
    [
        "You owe Rs 123456789012",
        "pay ₹1,23,456",
        "call +91 98765 43210",
        "call on 12/03/2026 or 12 March 2026",
        "the rate is 12.5 percent",
        "amount 123456789012 rupees",
    ],
)
def test_amounts_dates_and_phones_are_not_pii(text: str) -> None:
    assert scan(text, cue=True) == []


def test_own_phone_number_is_excluded() -> None:
    n = normalize("Is this 9876543210?").text
    toks = tokenize(n)
    hits = scan_digits(
        digit_groups(1, n), 1, types=frozenset({"account"}), min_account_digits=9,
        account_cue_in_window=True, otp_cues=[], newest_tokens=toks, own_phone10="9876543210",
    )  # fmt: skip
    assert hits == []


def test_split_across_turns_is_assembled() -> None:
    a, b = AADHAAR[:6], AADHAAR[6:]
    g1 = digit_groups(1, f"first part {a}")
    g2 = digit_groups(3, f"and the rest {b}")
    n = normalize("and the rest x").text
    hits = scan_digits(
        [*g1, *g2], 3, types=frozenset({"aadhaar"}), min_account_digits=9,
        account_cue_in_window=False, otp_cues=[], newest_tokens=tokenize(n),
    )  # fmt: skip
    assert [h.kind for h in hits] == ["aadhaar"]
    assert {p[0] for p in hits[0].parts} == {1, 3}


def pan(text: str):
    n = normalize(text).text
    return scan_pan(1, tokenize(n), n)


def test_pan_whole_and_spelled() -> None:
    assert pan("PAN is ABCPE1234F")[0].digits == "abcpe1234f"
    assert pan("a b c p e one two three four f")[0].digits == "abcpe1234f"
    assert pan("a b c p e 1 2 3 4 f")[0].digits == "abcpe1234f"


def test_pan_ignores_dates_and_words() -> None:
    assert pan("payable by 12 March 2026. I should clarify") == []
    assert pan("abcde 1234 f") == []  # a real-looking word is not a spelled PAN
    assert pan("ABCDE1234F") == []  # holder letter 'D' is not a legal type


def test_amount_and_date_extraction() -> None:
    n = normalize(
        "EMI of Rs 500 was due on 25th February; outstanding 1.5 lakh rupees, 45 thousand rupees"
    ).text
    vals = sorted(a.value for a in extract_amounts(n) if a.marked)
    assert vals == [500, 45000, 150000]
    d = extract_dates(n)[0]
    assert (d.day, d.month, d.year) == (25, 2, None)
    assert d.resolve(date(2026, 2, 20)) == date(2026, 2, 25)
    assert d.resolve(date(2027, 3, 1)) == date(2027, 2, 25)  # nearest year, not the current one


def test_word_amounts_use_the_indian_system() -> None:
    n = normalize("one lakh fifty thousand rupees and forty five thousand five hundred rupees").text
    assert [a.value for a in extract_amounts(n)] == [150000, 45500]


def test_impossible_dates_do_not_resolve() -> None:
    d = extract_dates(normalize("31 February 2026").text)[0]
    assert d.resolve(date(2026, 2, 1)) is None
