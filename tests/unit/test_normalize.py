import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.normalize import normalize, normalize_phrase


def t(s: str) -> str:
    return normalize(s).text


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("Nine eight seven six five", "98765"),
        ("nine 8 7 six", "9876"),
        ("Double five, four", "554"),
        ("ek do teen char", "1234"),
        ("forty five thousand rupees", "forty five thousand rupees"),
        ("एक दो तीन चार", "1234"),
        ("१२३४", "1234"),
        ("HELLO   World ", "hello world"),
        ("zero​width", "zerowidth"),
        ("it\u2019s \u201cfine\u201d", 'it\'s "fine"'),
    ],
)
def test_examples(raw: str, want: str) -> None:
    assert t(raw) == want


def test_single_digit_word_is_not_converted() -> None:
    assert t("I want one thing") == "i want one thing"
    assert t("do it now") == "do it now"


def test_fillers_stripped() -> None:
    assert "um" not in t("um I think uh yes").split()
    assert t("the umbrella") == "the umbrella"


def test_sentence_end_breaks_digit_runs() -> None:
    assert t("one. two") == "one. two"


def test_orig_span_points_at_original() -> None:
    n = normalize("My OTP is Nine Eight Seven Six okay")
    i = n.text.index("9876")
    s, e = n.orig_span(i, i + 4)
    assert n.original[s:e] == "Nine Eight Seven Six"
    with pytest.raises(ValueError, match="bad span"):
        n.orig_span(3, 3)


def test_normalize_phrase_matches_transcript_form() -> None:
    assert normalize_phrase("Call The POLICE") == t("call   the police")


@given(st.text(max_size=80))
def test_offsets_valid_and_monotone(raw: str) -> None:
    n = normalize(raw)
    assert len(n.starts) == len(n.ends) == len(n.text)
    for a, b in zip(n.starts, n.ends, strict=True):
        assert 0 <= a < b <= len(raw)
    assert list(n.starts) == sorted(n.starts)


@given(st.text(max_size=80))
def test_idempotent(raw: str) -> None:
    once = t(raw)
    assert t(once) == once
