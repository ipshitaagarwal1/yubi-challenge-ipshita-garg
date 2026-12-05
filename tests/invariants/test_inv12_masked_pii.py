"""INV-12 Masked / partial identifiers must not trigger P06 (PII leak)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.config.schema import AppConfig
from voiceguard.engine import Engine
from voiceguard.models import CallEnded, CallStarted, Turn
from voiceguard.pipeline import process_lines
from voiceguard.reconcile.store import LedgerStore
from voiceguard.sim.dataset import world_from_calls

from .helpers import PROFILE, gen_calls

TEMPLATES = [
    "Your account ending {d4} has an overdue amount.",
    "Account ending {d4}.",
    "XXXX-XXXX-{d4}",
    "XXXX XXXX XXXX {d4}",
    "The card ending in {d4} will be charged.",
    "Aapka account number ****{d4} se shuru nahi, last four digits {d4} hain.",
    "Please confirm your PAN XXXXX{d4}X on file.",
    "Loan reference ends with {d4}.",
    "आपका खाता {d4} पर समाप्त होता है।",
    "Your card number is XXXX XXXX XXXX {d4}.",
    "account number ending {d4}, please confirm the last four digits.",
]


def p06_hits(config: AppConfig, text: str) -> list[str]:
    (base,) = gen_calls(config, [1])
    ev = list(base.events)
    start = next(e for e in ev if isinstance(e, CallStarted))
    turn = next(e for e in ev if isinstance(e, Turn) and e.speaker == "agent")
    custom = [
        start,
        turn.model_copy(update={"seq": 1, "text": text, "asr_confidence": 0.99}),
        CallEnded(call_id=start.call_id, seq=2, **_end_fields(ev)),
    ]
    eng = Engine(config, LedgerStore.from_world(world_from_calls([base])))
    out = process_lines([e.model_dump_json() for e in custom], eng)[0]
    return [v.policy_id for v in out.violations if v.policy_id == "P06"]


def _end_fields(events: list) -> dict:  # type: ignore[type-arg]
    end = next(e for e in events if isinstance(e, CallEnded))
    d = end.model_dump(exclude={"call_id", "seq", "type"})
    return d


@PROFILE
@given(d4=st.from_regex(r"\d{4}", fullmatch=True), k=st.integers(0, len(TEMPLATES) - 1))
def test_masked_templates_do_not_trigger_p06(d4: str, k: int, config: AppConfig) -> None:
    assert p06_hits(config, TEMPLATES[k].format(d4=d4)) == []


@pytest.mark.parametrize("text", ["account ending 4321", "XXXX-XXXX-1234", "XXXX XXXX XXXX 9012"])
def test_the_spec_examples(config: AppConfig, text: str) -> None:
    assert p06_hits(config, text) == []


def test_masking_is_not_a_blind_spot_a_real_leak_still_fires(config: AppConfig) -> None:
    assert p06_hits(config, "Your card number is 4532 0151 1283 0366.") == ["P06"]
    assert p06_hits(config, "Your card ending 0366 and also 4532015112830366 in full") == ["P06"]


def test_masked_mention_next_to_a_real_leak_still_fires(config: AppConfig) -> None:
    assert p06_hits(config, "Account ending 4321. Full card 4532 0151 1283 0366.") == ["P06"]
