import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import MatchingConfig
from voiceguard.detectors.matching import PhraseMatcher, osa_distance, tokenize
from voiceguard.normalize import normalize

CFG = MatchingConfig(fuzzy_exclusions=["policy", "cheaper"])


def find(matcher: PhraseMatcher, text: str) -> list[str]:
    return [m.phrase for m in matcher.find(normalize(text).text)]


@pytest.mark.parametrize(
    ("a", "b", "d"),
    [
        ("abc", "abc", 0),
        ("abc", "abd", 1),
        ("abc", "ab", 1),
        ("abcd", "abdc", 1),
        ("abc", "xyz", 3),
    ],
)
def test_osa(a: str, b: str, d: int) -> None:
    assert osa_distance(a, b, 3) == d


@given(st.text("abcde", max_size=8), st.text("abcde", max_size=8))
def test_osa_symmetric_and_bounded(a: str, b: str) -> None:
    assert osa_distance(a, b, 8) == osa_distance(b, a, 8)
    assert osa_distance(a, b, 8) <= max(len(a), len(b))


def test_exact_and_fuzzy() -> None:
    m = PhraseMatcher({"abuse": ["idiot", "stupid"], "threat": ["arrest you"]}, CFG)
    assert find(m, "You are an idiot") == ["idiot"]
    hit = m.find(normalize("you are stupd").text)
    assert hit
    assert hit[0].fuzzy  # 'stupd' is 5 chars, one deletion from 'stupid'""")
    assert [x.phrase for x in m.find(normalize("we will arest you").text)] == ["arrest you"]
    assert m.find(normalize("we will arest you").text)[0].fuzzy is True


def test_short_words_are_exact_only() -> None:
    m = PhraseMatcher(["jail time"], CFG)
    assert find(m, "jail time") == ["jail time"]
    assert find(m, "jil time") == []  # 'jail' < 5 letters: never fuzzed


def test_exclusions_block_real_words() -> None:
    m = PhraseMatcher(["call the police now"], CFG)
    assert find(m, "call the policy now") == []  # excluded real word
    assert find(m, "call the polcie now") == ["call the police now"]


def test_ambiguous_typo_tries_every_candidate() -> None:
    """'recored' is one edit from both 'record' and 'recorded'; the phrase decides."""
    m = PhraseMatcher(["being recorded", "record keeping"], CFG)
    assert find(m, "this is being recored") == ["being recorded"]
    assert find(m, "for recrod keeping") == ["record keeping"]


def test_shortened_by_noise_still_matches() -> None:
    m = PhraseMatcher(["being recorded"], CFG)
    assert find(m, "call is bing recorded") == ["being recorded"]


def test_danda_is_punctuation_not_part_of_a_word() -> None:
    m = PhraseMatcher(["कॉल मत करो"], CFG)
    assert find(m, "मुझे कॉल मत करो।") == ["कॉल मत करो"]
    assert [t.text for t in tokenize("करो।")] == ["करो"]


def test_offsets_are_into_the_given_text() -> None:
    m = PhraseMatcher(["stop calling"], CFG)
    text = normalize("Please STOP calling me").text
    hit = m.find(text)[0]
    assert text[hit.start : hit.end] == "stop calling"


def test_rare_tokens_flag_garbled_triggers() -> None:
    m = PhraseMatcher({"x": ["arrest you", "jail", "tell your boss"]}, CFG)
    assert m.rare_hits(normalize("ther will be an arest").text)  # 'arest' ~ rare 'arrest'
    assert not m.rare_hits(normalize("good morning to you").text)


def test_multiple_hits_sorted_longest_first() -> None:
    m = PhraseMatcher(["call me", "call me tomorrow"], CFG)
    got = m.find(normalize("call me tomorrow").text)
    assert [h.phrase for h in got] == ["call me tomorrow", "call me"]
