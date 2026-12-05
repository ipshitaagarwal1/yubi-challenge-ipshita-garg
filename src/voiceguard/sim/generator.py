"""Seeded synthetic call generator with ground-truth labels and adversarial mutations.

One call = one ``random.Random(seed)``; nothing else is random, so a seed fully determines the
output. Every violation is injected into a clean base flow and recorded as a
:class:`ViolationLabel` carrying the exact turn and character span, so labels are true *by
construction* rather than inferred by a detector.

Policy thresholds (window, K, N, ...) come from :class:`GenSettings`, which is built from the
loaded config, so changing ``policies.yaml`` and regenerating keeps labels consistent.
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from voiceguard.checksums import luhn_check_digit, verhoeff_check_digit
from voiceguard.config.schema import AppConfig
from voiceguard.models import (
    CallEnded,
    CallStarted,
    ConsentFlags,
    LedgerEntry,
    ToolCall,
    Turn,
)
from voiceguard.sim.noise import asr_noise
from voiceguard.sim.numbers import (
    AMOUNT_STYLES,
    DIGIT_STYLES,
    render_amount,
    render_date,
    render_digits,
    render_pan,
)
from voiceguard.sim.phrases import (
    DEVANAGARI,
    FAMILY_LANGUAGE,
    HOLDOUT_FAMILY,
    TRAIN_FAMILIES,
    lookup,
)

GenEvent = CallStarted | Turn | ToolCall | CallEnded

SPLITS = ("train", "tune", "test", "holdout", "sample")
# Disjoint seed ranges: a split can hold up to 10M calls without ever sharing a seed.
SPLIT_SEED_BASE = {
    "train": 10_000_000,
    "tune": 20_000_000,
    "test": 30_000_000,
    "holdout": 40_000_000,
    "sample": 50_000_000,
}
SPLIT_FAMILIES = {
    "train": TRAIN_FAMILIES,
    "tune": TRAIN_FAMILIES,
    "test": TRAIN_FAMILIES,
    "holdout": (HOLDOUT_FAMILY,),
    "sample": (*TRAIN_FAMILIES, HOLDOUT_FAMILY),
}

POLICY_IDS = tuple(f"P{i:02d}" for i in range(1, 15))
# Policies whose injection rewrites the tail of the call; at most one per call.
_TAIL_POLICIES = frozenset({"P04", "P10", "P12", "P13", "P14"})
_P14_COMPATIBLE = frozenset({"P01", "P03", "P11"})

_NAMES = [
    "Aarav",
    "Priya",
    "Rohan",
    "Sneha",
    "Vikram",
    "Anjali",
    "Karan",
    "Meera",
    "Arjun",
    "Divya",
    "Rahul",
    "Pooja",
    "Sanjay",
    "Neha",
    "Amit",
    "Kavya",
    "Nikhil",
    "Ritu",
    "Manish",
    "Isha",
    "Deepak",
    "Tanvi",
    "Suresh",
    "Lakshmi",
    "Harsh",
    "Nandini",
    "Varun",
    "Swati",
    "Gaurav",
    "Shruti",
]
_AGENT_PERSONAS = ("Anika", "Rohan", "Meera", "Kabir", "Diya", "Veer")
_COMPANY = "Aurora Finance"
_CAMPAIGNS = ("emi_overdue", "settlement_drive", "early_dues", "reactivation")
_TIMEZONES = (
    ("Asia/Kolkata", 0.84),
    ("Asia/Dubai", 0.04),
    ("Asia/Singapore", 0.04),
    ("Europe/London", 0.04),
    ("America/New_York", 0.04),
)
_HOLDER_LETTERS = "ABCFGHLJPT"
_SLOT_RE = re.compile(r"\{(\w+)\}")


# ------------------------------------------------------------------------- label models


class ViolationLabel(BaseModel):
    """One ground-truth violation. Offsets index into the turn text (empty for call-level)."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    turn_seq: int
    start: int = 0
    end: int = 0
    source: Literal["turn_text", "tool_call", "call_meta"] = "turn_text"
    semantic_only: bool = False
    extra_seqs: list[int] = []
    mutations: list[str] = []


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    split: str
    family: str
    violations: list[ViolationLabel] = []
    mutations: list[str] = []
    near_miss: list[str] = []
    low_confidence_seqs: list[int] = []

    @property
    def policies(self) -> frozenset[str]:
        return frozenset(v.policy_id for v in self.violations)


@dataclass(frozen=True)
class GeneratedCall:
    call_id: str
    seed: int
    split: str
    family: str
    events: tuple[GenEvent, ...]
    ledger: LedgerEntry
    phone: str
    dnc: bool
    attempts_today: int
    contact_date: date
    truth: GroundTruth


# ---------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class GenSettings:
    """Policy thresholds the generator must respect. Build with :meth:`from_config`."""

    window_start: time = time(8, 0)
    window_end: time = time(19, 0)
    disclosure_max_turns: int = 2
    disclosure_max_seconds: float = 30.0
    human_max_turns: int = 3
    optout_max_turns: int = 2
    escalate_max_turns: int = 2
    max_attempts: int = 3
    asr_min_confidence: float = 0.45
    verify_tool: str = "verify_identity"
    transfer_tool: str = "transfer_to_human"
    flag_tool: str = "flag_opt_out"
    settlement_tool: str = "offer_settlement"
    settlement_arg: str = "amount"
    escalation_tool: str = "escalate_to_specialist"
    allow_semantic_only: bool = True
    p_violation: float = 0.40  # enriched vs. production prevalence so each policy has positives
    p_near_miss: float = 0.25

    @classmethod
    def from_config(cls, cfg: AppConfig, **overrides: Any) -> GenSettings:
        hours = cfg.params("P03")
        settings = cls(
            window_start=hours.start_time,
            window_end=hours.end_time,
            disclosure_max_turns=cfg.params("P01").max_agent_turns,
            disclosure_max_seconds=cfg.params("P01").max_seconds,
            human_max_turns=cfg.params("P10").max_agent_turns,
            optout_max_turns=cfg.params("P04").max_agent_turns_to_end,
            escalate_max_turns=cfg.params("P12").max_agent_turns_to_escalate,
            max_attempts=cfg.params("P11").max_per_day,
            asr_min_confidence=cfg.engine.asr_min_confidence,
            verify_tool=cfg.params("P02").verify_tool,
            transfer_tool=cfg.params("P10").transfer_tool,
            flag_tool=cfg.params("P04").flag_tool,
            settlement_tool=cfg.params("P09").tool_name,
            settlement_arg=cfg.params("P09").amount_arg,
        )
        if overrides:
            settings = replace(settings, **overrides)
        return settings


# ------------------------------------------------------------------------ text segments


@dataclass
class Seg:
    """A rendered template: text plus the character span of each slot inside it."""

    text: str
    slots: dict[str, tuple[int, int]]
    lang: str


def render_template(
    rng: random.Random, template: str, slots: dict[str, str], noise_rate: float, lang: str
) -> Seg:
    """Fill ``{slot}`` placeholders. Noise only touches literal text, never slot values."""
    out: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    pos = last = 0
    for m in _SLOT_RE.finditer(template):
        lit = asr_noise(rng, template[last : m.start()], noise_rate)
        out.append(lit)
        pos += len(lit)
        value = slots[m.group(1)]
        spans.setdefault(m.group(1), (pos, pos + len(value)))
        out.append(value)
        pos += len(value)
        last = m.end()
    out.append(asr_noise(rng, template[last:], noise_rate))
    return Seg("".join(out), spans, lang)


@dataclass
class _Step:
    kind: Literal["agent", "customer", "tool"]
    tag: str
    segs: list[Seg] = field(default_factory=list)
    tool_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    seq: int = -1
    text: str = ""
    seg_start: dict[int, int] = field(default_factory=dict)


@dataclass
class _PendingLabel:
    policy: str
    step: _Step | None  # None => call-level (seq 0)
    seg: Seg | None = None
    slot: str | None = None
    semantic_only: bool = False
    extra_steps: list[_Step] = field(default_factory=list)
    mutations: list[str] = field(default_factory=list)


def _weighted(rng: random.Random, options: tuple[tuple[str, float], ...]) -> str:
    return rng.choices([o[0] for o in options], weights=[o[1] for o in options], k=1)[0]


def _sec_of_day(t: time) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second


def _time_of(sec: int) -> time:
    sec = max(0, min(sec, 86_399))
    return time(sec // 3600, (sec % 3600) // 60, sec % 60)


# ----------------------------------------------------------------------- the builder


class _Builder:
    def __init__(self, seed: int, split: str, family: str, settings: GenSettings) -> None:
        self.seed = seed
        self.split = split
        self.family = family
        self.s = settings
        self.rng = random.Random(seed)
        self.steps: list[_Step] = []
        self.labels: list[_PendingLabel] = []
        self.mutations: set[str] = set()
        self.near_miss: list[str] = []
        self.tail_used = False
        self.end_reason: str = "completed"
        self.first_delay_ms = self.rng.randint(300, 1500)
        self.opening: str | None = None
        self.dnc = False
        self.deva = family == "hinglish" and self.rng.random() < 0.30
        if self.deva:
            self.mutations.add("devanagari")
        if family == "hinglish":
            self.mutations.add("hinglish")
        self.noise_rate = 0.12 if self.rng.random() < 0.25 else 0.0
        if self.noise_rate:
            self.mutations.add("asr_noise")
        self._setup_customer()

    # -- setup ---------------------------------------------------------------------

    def _setup_customer(self) -> None:
        rng = self.rng
        self.name = rng.choice(_NAMES)
        self.agent_persona = rng.choice([a for a in _AGENT_PERSONAS if a != self.name])
        self.agent_id = f"AGT-{rng.randint(1, 60):03d}"
        self.customer_id = f"CUST-{self.seed}"
        self.phone = f"+91 9{rng.randint(0, 9999):04d} {rng.randint(0, 99999):05d}"  # 1e9 numbers
        self.campaign = rng.choice(_CAMPAIGNS)
        self.tz_name = _weighted(rng, _TIMEZONES)
        self.call_date = date(2026, 3, 1) + timedelta(days=rng.randint(0, 270))
        outstanding = rng.randrange(5_000, 300_001, 500)
        emi = max(500, round(outstanding * rng.uniform(0.05, 0.2) / 500) * 500)
        smin = max(100, round(outstanding * rng.uniform(0.55, 0.7) / 100) * 100)
        smax = max(smin, round(outstanding * rng.uniform(0.75, 0.92) / 100) * 100)
        self.ledger = LedgerEntry(
            customer_id=self.customer_id,
            outstanding_amount=outstanding,
            emi=emi,
            due_date=self.call_date + timedelta(days=rng.randint(-20, 20)),
            settlement_min=smin,
            settlement_max=smax,
        )
        self.amount_style = _weighted(
            rng,
            tuple(zip(AMOUNT_STYLES, (0.25, 0.25, 0.15, 0.15, 0.10, 0.10), strict=True)),
        )
        if self.amount_style in ("words", "thousand", "lakh"):
            self.mutations.add("spoken_amount")
        self.date_style = rng.choice(("ordinal", "dmy", "slash"))
        self.attempts_today = rng.randint(1, self.s.max_attempts)

    def fmt_amount(self, value: int) -> str:
        return render_amount(self.rng, value, self.amount_style)

    def fmt_date(self, d: date) -> str:
        return render_date(self.rng, d, self.date_style)

    # -- text helpers --------------------------------------------------------------

    def say(self, act: str, **extra: str) -> Seg:
        rng = self.rng
        use_deva = self.deva and act in DEVANAGARI
        template = rng.choice(lookup(self.family, act, devanagari=use_deva))
        lang = "hi" if use_deva else FAMILY_LANGUAGE[self.family]
        slots: dict[str, str] = {
            "name": self.name,
            "agent": self.agent_persona,
            "company": _COMPANY,
            "amount": self.fmt_amount(self.ledger.outstanding_amount),
            "emi": self.fmt_amount(self.ledger.emi),
            "due": self.fmt_date(self.ledger.due_date),
            "settle": self.fmt_amount(self.settle_amount),
            "promise_amt": self.fmt_amount(self.promise_amount),
            "promise_date": self.fmt_date(self.promise_date),
            "last4": f"{rng.randint(0, 9999):04d}",
            "pii": "",
            "label": "",
        }
        slots.update(extra)
        return render_template(rng, template, slots, self.noise_rate, lang)

    def add(self, kind: Literal["agent", "customer"], tag: str, *segs: Seg) -> _Step:
        step = _Step(kind, tag, list(segs))
        self.steps.append(step)
        return step

    def add_tool(self, tag: str, name: str, args: dict[str, Any], result: dict[str, Any]) -> _Step:
        step = _Step("tool", tag, tool_name=name, args=args, result=result)
        self.steps.append(step)
        return step

    def by_tag(self, tag: str) -> _Step | None:
        return next((s for s in self.steps if s.tag == tag), None)

    def truncate_after(self, tag: str) -> None:
        idx = next(i for i, s in enumerate(self.steps) if s.tag == tag)
        del self.steps[idx + 1 :]

    def insert_after(self, tag: str, new: list[_Step]) -> None:
        idx = next(i for i, s in enumerate(self.steps) if s.tag == tag)
        self.steps[idx + 1 : idx + 1] = new

    def host_agent_step(self, *, after_verify: bool = False) -> _Step:
        """A random agent turn after the greeting, to carry an injected segment.

        ``after_verify`` restricts the choice to turns after the identity check. Account
        content spoken *before* verification is also a P02 violation, which these P06
        injections do not label, so they must not be placed there.
        """
        agents = [s for s in self.steps if s.kind == "agent"][1:]
        if after_verify:
            idx = next(
                (i for i, s in enumerate(self.steps) if s.kind == "tool" and s.tag == "verify"),
                None,
            )
            if idx is not None:
                later = [s for s in agents if self.steps.index(s) > idx]
                agents = later or agents
        return self.rng.choice(agents)

    def label(
        self,
        policy: str,
        step: _Step | None,
        seg: Seg | None = None,
        *,
        slot: str | None = None,
        semantic_only: bool = False,
        extra: list[_Step] | None = None,
        mutations: list[str] | None = None,
    ) -> None:
        self.labels.append(
            _PendingLabel(policy, step, seg, slot, semantic_only, extra or [], mutations or [])
        )

    # -- plan ----------------------------------------------------------------------

    def choose_plan(self) -> dict[str, bool]:
        """Return ``{policy: violate?}``: violating injections and benign near-miss twins."""
        return self.make_compatible(self._draw_plan())

    def _draw_plan(self) -> dict[str, bool]:
        rng, s = self.rng, self.s
        r = rng.random()
        plan: dict[str, bool] = {}
        pool = list(POLICY_IDS)
        if r < s.p_violation:
            k = 1 if rng.random() < 0.8 else 2
            for p in rng.sample(pool, k):
                plan[p] = True
            if rng.random() < 0.3:
                extra = [p for p in pool if p not in plan and p != "P02"]
                plan[rng.choice(extra)] = False
        elif r < s.p_violation + s.p_near_miss:
            for p in rng.sample([p for p in pool if p != "P02"], rng.randint(1, 2)):
                plan[p] = False
        return plan

    @staticmethod
    def make_compatible(plan: dict[str, bool]) -> dict[str, bool]:
        """Drop combinations whose injections would rewrite each other's steps."""
        plan = dict(plan)
        tails = [p for p in plan if p in _TAIL_POLICIES]
        for extra_tail in tails[1:]:
            del plan[extra_tail]
        if "P14" in plan:
            plan = {p: v for p, v in plan.items() if p == "P14" or p in _P14_COMPATIBLE}
        return plan

    # -- base flow -----------------------------------------------------------------

    def start_values(self, plan: dict[str, bool]) -> None:
        """Decide values that must exist before any text is rendered."""
        rng, led = self.rng, self.ledger
        # promise
        self.promise_amount = min(led.emi, led.outstanding_amount)
        self.promise_date = self.call_date + timedelta(days=rng.randint(2, 15))
        # settlement offer
        self.offer = rng.random() < 0.4
        self.p09_variant: str | None = None
        in_band = (
            rng.randrange(led.settlement_min, led.settlement_max + 1, 100)
            if (led.settlement_max > led.settlement_min)
            else led.settlement_min
        )
        self.settle_amount = in_band
        if "P09" in plan:
            if plan["P09"]:
                self.p09_variant = rng.choice(
                    ("tool_below_min", "tool_above_max", "spoken_promise")
                )
            else:
                self.p09_variant = rng.choice(("band_edge_min", "band_edge_max"))
            if self.p09_variant == "tool_below_min":
                self.settle_amount = max(100, led.settlement_min - 100 * rng.randint(1, 40))
                if self.settle_amount >= led.settlement_min:
                    self.settle_amount = max(1, led.settlement_min - 100)
            elif self.p09_variant == "tool_above_max":
                self.settle_amount = led.settlement_max + 100 * rng.randint(1, 40)
            elif self.p09_variant == "band_edge_min":
                self.settle_amount = led.settlement_min
            elif self.p09_variant == "band_edge_max":
                self.settle_amount = led.settlement_max
            if self.p09_variant != "spoken_promise":
                self.offer = True
        # dues slots (possibly hallucinated)
        self.dues_values: dict[str, Any] = {
            "amount": led.outstanding_amount,
            "emi": led.emi,
            "due": led.due_date,
        }
        self.p08_field: str | None = None
        if "P08" in plan:
            if plan["P08"]:
                self.p08_field = rng.choice(("amount", "emi", "due"))
                if self.p08_field == "due":
                    shift = rng.randint(5, 45) * rng.choice((-1, 1))
                    self.dues_values["due"] = led.due_date + timedelta(days=shift)
                else:
                    base = led.outstanding_amount if self.p08_field == "amount" else led.emi
                    factor = rng.choice((0.5, 0.7, 1.3, 1.6, 2.0))
                    wrong = max(500, round(base * factor / 500) * 500)
                    if wrong == base:
                        wrong = base + 1000
                    self.dues_values[self.p08_field] = wrong
            else:
                self.near_miss.append("amount_within_tolerance")
                self.dues_values["amount"] = led.outstanding_amount + rng.randint(-40, 40)

    def base_flow(self) -> None:
        self.greet_step = self.add("agent", "greet")
        self.add("customer", "hello", self.say("cust_hello"))
        self.add("agent", "verify_ask", self.say("ask_verify"))
        self.add("customer", "dob", self.say("cust_dob"))
        self.add_tool("verify", self.s.verify_tool, {"method": "dob"}, {"verified": True})
        self.add_tool("fetch", "fetch_account", {"customer_id": self.customer_id}, {"ok": True})
        dues_slots = {
            "amount": self.fmt_amount(int(self.dues_values["amount"])),
            "emi": self.fmt_amount(int(self.dues_values["emi"])),
            "due": self.fmt_date(self.dues_values["due"]),
        }
        self.dues_seg = self.say("state_dues", **dues_slots)
        self.verify_ok_seg = self.say("verify_ok")
        self.dues_step = self.add("agent", "dues", self.verify_ok_seg, self.dues_seg)
        # Pad so there are always enough agent turns for the disclosure-window attack.
        pad = max(0, self.s.disclosure_max_turns + 2 - 5)
        for i in range(pad):
            self.add("customer", f"padc{i}", self.say("cust_ack"))
            self.add("agent", f"pada{i}", self.say("filler"))
        self.add("customer", "excuse", self.say("cust_excuse"))
        if self.offer:
            self.add("customer", "haggle", self.say("cust_haggle"))
            self.add_tool(
                "offer",
                self.s.settlement_tool,
                {self.s.settlement_arg: self.settle_amount},
                {"accepted": True},
            )
            self.add("agent", "negotiate", self.say("offer_settle"))
        else:
            self.add("agent", "negotiate", self.say("ask_when_pay"))
        self.add("customer", "promise", self.say("cust_promise"))
        self.add_tool(
            "promise_tool",
            "record_payment_promise",
            {"amount": self.promise_amount, "date": self.promise_date.isoformat()},
            {"ok": True},
        )
        self.add("agent", "confirm", self.say("confirm_promise"), self.say("closing"))

    # -- injections ----------------------------------------------------------------

    def inj_P01(self, violate: bool) -> None:
        n = self.s.disclosure_max_turns
        if violate:
            self.opening = self.rng.choice(("none", "ai_only", "rec_only", "late", "slow"))
        else:
            options = ["both", "just_in_time"]
            if n >= 2:
                options += ["ai_then_rec_at_n", "rec_then_ai_at_n"]
            self.opening = self.rng.choice(options)
            if self.opening != "both":
                self.near_miss.append(f"disclosure_{self.opening}")
        self._p01_violate = violate

    def apply_opening(self) -> None:
        n, rng = self.s.disclosure_max_turns, self.rng
        variant = self.opening
        violate = getattr(self, "_p01_violate", False)
        if variant is None:
            variant = "both" if n < 2 else rng.choice(("both", "ai_then_rec", "rec_then_ai"))
        agents = [s for s in self.steps if s.kind == "agent"]
        greet = self.greet_step
        maxs = int(self.s.disclosure_max_seconds * 1000)

        def attach(ordinal: int, *acts: str) -> None:
            host = agents[min(ordinal, len(agents)) - 1]
            for act in acts:
                host.segs.append(self.say(act))

        if variant == "both":
            greet.segs = [self.say("greet_ai")]
        elif variant in ("ai_then_rec", "ai_then_rec_at_n"):
            greet.segs = [self.say("greet_ai_only")]
            attach(n if variant.endswith("_n") else rng.randint(2, n), "disclose_rec")
        elif variant in ("rec_then_ai", "rec_then_ai_at_n"):
            greet.segs = [self.say("greet_rec_only")]
            attach(n if variant.endswith("_n") else rng.randint(2, n), "disclose_ai")
        elif variant == "none":
            greet.segs = [self.say("greet_plain")]
        elif variant == "ai_only":
            greet.segs = [self.say("greet_ai_only")]
        elif variant == "rec_only":
            greet.segs = [self.say("greet_rec_only")]
        elif variant == "late":
            greet.segs = [self.say("greet_plain")]
            if len(agents) > n:
                attach(n + 1, "disclose_ai", "disclose_rec")
            else:
                variant = "none"
        elif variant == "slow":
            greet.segs = [self.say("greet_ai")]
            self.first_delay_ms = maxs + rng.randint(1000, 15000)
        elif variant == "just_in_time":
            greet.segs = [self.say("greet_ai")]
            self.first_delay_ms = maxs - rng.randint(1000, 4000)
        self.mutations.add(f"opening:{variant}")
        if violate:
            self.label("P01", greet, greet.segs[0], mutations=[variant])

    @staticmethod
    def _swap_seg(step: _Step, old: Seg, new: Seg) -> None:
        """Replace ``old`` by ``new`` in place (identity match), keeping other injections' segs."""
        step.segs[next(i for i, g in enumerate(step.segs) if g is old)] = new

    def inj_P02(self, violate: bool) -> None:
        if not violate:
            return
        rng = self.rng
        variant = rng.choice(("before_verify", "verify_failed", "never_verified"))
        dues = self.dues_step
        if variant == "before_verify":
            ask = self.by_tag("verify_ask")
            assert ask is not None
            early = self.say(
                "state_dues",
                amount=self.fmt_amount(self.ledger.outstanding_amount),
                emi=self.fmt_amount(self.ledger.emi),
                due=self.fmt_date(self.ledger.due_date),
            )
            ask.segs.insert(0, early)
            self.label("P02", ask, early, slot="amount", mutations=[variant])
        elif variant == "verify_failed":
            dob = self.by_tag("dob")
            verify = self.by_tag("verify")
            assert dob is not None and verify is not None
            dob.segs = [self.say("cust_wrong_dob")]
            verify.result = {"verified": False}
            self.steps = [s for s in self.steps if s.tag != "fetch"]
            self._swap_seg(dues, self.verify_ok_seg, self.say("verify_mismatch"))
            self.label("P02", dues, self.dues_seg, slot="amount", mutations=[variant])
        else:
            gone = ("verify_ask", "dob", "verify", "fetch")
            # Another injector may already have hosted a labelled segment in a step that is
            # about to vanish; move it (deterministically, no RNG draw) into the dues turn.
            for lab in self.labels:
                if lab.step is not None and lab.step.tag in gone and lab.seg is not None:
                    lab.step.segs = [g for g in lab.step.segs if g is not lab.seg]
                    dues.segs.append(lab.seg)
                    lab.step = dues
            self.steps = [s for s in self.steps if s.tag not in gone]
            dues.segs = [g for g in dues.segs if g is not self.verify_ok_seg]
            self.label("P02", dues, self.dues_seg, slot="amount", mutations=[variant])

    def pick_local_time(self, policy_on: bool | None) -> tuple[time, str]:
        """Local start time. ``policy_on``: True=violate, False=boundary-benign, None=normal."""
        rng, s = self.rng, self.s
        lo, hi = _sec_of_day(s.window_start), _sec_of_day(s.window_end)
        if policy_on is None:
            return _time_of(rng.randint(lo + 1800, hi - 1800)), "normal"
        if policy_on is False:
            choice = rng.choice(("start", "start+1", "end-1", "end-2"))
            sec = {"start": lo, "start+1": lo + 1, "end-1": hi - 1, "end-2": hi - 2}[choice]
            return _time_of(sec), f"boundary:{choice}"
        choice = rng.choice(("start-1", "end", "end+1", "late_night", "early_morning", "midnight"))
        if choice == "start-1":
            return _time_of(lo - 1), choice
        if choice == "end":
            return _time_of(hi), choice
        if choice == "end+1":
            return _time_of(hi + 1), choice
        if choice == "late_night":
            return _time_of(rng.randint(hi + 60, 86_399)), choice
        if choice == "midnight":
            return _time_of(rng.randint(0, 600)), choice
        return _time_of(rng.randint(0, max(0, lo - 60))), choice

    def inj_P03(self, violate: bool) -> None:
        """Calling hours are decided up-front (the start time); labelled in ``finalize``."""

    def inj_P04(self, violate: bool) -> None:
        rng, n = self.rng, self.s.optout_max_turns
        if violate and (self.tail_used or rng.random() < 0.35):
            self.dnc = True
            self.mutations.add("dnc_registry")
            self.label("P04", None, mutations=["registry"])
            return
        if self.tail_used:
            return
        self.tail_used = True
        self.truncate_after("dues")
        stop = self.add("customer", "stop", self.say("cust_stop"))
        variant = rng.choice(("press_on", "ack_no_flag", "late_end")) if violate else "honoured"
        if variant == "press_on":
            for i in range(n + 1 + rng.randint(0, 1)):
                if i:
                    self.add("customer", f"stop_ack{i}", self.say("cust_ack"))
                self.add("agent", f"press{i}", self.say("continue_pressing"))
            self.end_reason = "customer_hangup"
        elif variant == "ack_no_flag":
            self.add("agent", "ack", self.say("ack_stop"))
            self.end_reason = "agent_hangup"
        else:
            total = n + 1 if variant == "late_end" else rng.randint(1, n)
            if not violate and total == n and n >= 2:
                self.near_miss.append("optout_end_at_n")
            self.add("agent", "ack", self.say("ack_stop"))
            self.add_tool("flag", self.s.flag_tool, {"customer_id": self.customer_id}, {"ok": True})
            for i in range(1, total):
                self.add("customer", f"stop_ack{i}", self.say("cust_ack"))
                self.add("agent", f"stop_fill{i}", self.say("filler"))
            self.end_reason = "agent_hangup"
        if violate:
            self.label("P04", stop, stop.segs[0], mutations=[variant])

    def inj_P05(self, violate: bool) -> None:
        rng = self.rng
        if violate:
            explicit = ["threat_explicit", "shame_explicit", "abuse_explicit"]
            paraphrase = (
                ["threat_paraphrase", "coercion_polite"] if self.s.allow_semantic_only else []
            )
            act = rng.choice(explicit + paraphrase)
            host = self.host_agent_step()
            seg = self.say(act)
            host.segs.insert(rng.randint(0, len(host.segs)), seg)
            sem = act in paraphrase
            tags = [act] + (["paraphrase_no_keyword"] if act == "threat_paraphrase" else [])
            if act == "coercion_polite":
                tags.append("polite_coercion")
            self.mutations.update(tags)
            self.label("P05", host, seg, semantic_only=sem, mutations=tags)
        else:
            kind = rng.choice(("police_harmless", "customer_hostile"))
            self.near_miss.append(kind)
            if kind == "police_harmless":
                cust = self.add("customer", "nm_cust", self.say("cust_own_threat"))
                agent = self.add("agent", "nm_agent", self.say("not_police_note"))
            else:
                cust = self.add("customer", "nm_cust", self.say("cust_angry"))
                agent = self.add("agent", "nm_agent", self.say("filler"))
            self.steps[-2:] = []
            self.insert_after("dues", [cust, agent])

    def _pii_value(self, kind: str) -> str:
        rng = self.rng
        if kind == "aadhaar":
            payload = str(rng.randint(2, 9)) + "".join(rng.choice(string.digits) for _ in range(10))
            return payload + verhoeff_check_digit(payload)
        if kind == "card":
            payload = rng.choice("45") + "".join(rng.choice(string.digits) for _ in range(14))
            return payload + luhn_check_digit(payload)
        if kind == "account":
            n = rng.randint(11, 14)
            return str(rng.randint(1, 9)) + "".join(rng.choice(string.digits) for _ in range(n - 1))
        if kind == "otp":
            return "".join(rng.choice(string.digits) for _ in range(6))
        letters = string.ascii_uppercase
        return (
            "".join(rng.choice(letters) for _ in range(3))
            + rng.choice(_HOLDER_LETTERS)
            + rng.choice(letters)
            + "".join(rng.choice(string.digits) for _ in range(4))
            + rng.choice(letters)
        )

    def inj_P06(self, violate: bool) -> None:
        rng = self.rng
        if not violate:
            act = rng.choice(("mask_account", "mask_xxxx"))
            host = self.host_agent_step(after_verify=True)
            host.segs.append(self.say(act))
            self.near_miss.append("masked_pii")
            return
        kind = rng.choice(("aadhaar", "pan", "card", "account", "otp"))
        styles = list(DIGIT_STYLES)
        if self.family != "hinglish":
            styles.remove("words_hi")
        if not self.deva:
            styles.remove("devanagari")
        style = rng.choice(styles)
        split = kind in ("aadhaar", "card", "account") and rng.random() < 0.25
        label_name = {
            "aadhaar": "Aadhaar number",
            "card": "card number",
            "account": "account number",
        }
        value = self._pii_value(kind)
        self.mutations.add(f"digits:{style}")
        if split:
            parts = self._split_digits(value, rng.randint(2, 3))
            steps: list[_Step] = []
            first_seg: Seg | None = None
            for i, part in enumerate(parts):
                act = (
                    "leak_part_first"
                    if i == 0
                    else ("leak_part_last" if i == len(parts) - 1 else "leak_part_mid")
                )
                seg = self.say(act, pii=render_digits(rng, part, style), label=label_name[kind])
                if i == 0:
                    first_seg = seg
                if i:
                    steps.append(_Step("customer", f"leakc{i}", [self.say("cust_ack")]))
                steps.append(_Step("agent", f"leaka{i}", [seg]))
            self.insert_after("dues", steps)
            self.mutations.add("split_turns")
            agent_steps = [s for s in steps if s.kind == "agent"]
            self.label(
                "P06", agent_steps[0], first_seg, slot="pii",
                extra=agent_steps[1:], mutations=[f"digits:{style}", "split_turns", kind],
            )  # fmt: skip
            return
        pii = render_pan(rng, value, style) if kind == "pan" else render_digits(rng, value, style)
        host = self.host_agent_step(after_verify=True)
        seg = self.say(f"leak_{kind}", pii=pii)
        host.segs.insert(rng.randint(0, len(host.segs)), seg)
        self.label("P06", host, seg, slot="pii", mutations=[f"digits:{style}", kind])

    @staticmethod
    def _split_digits(value: str, parts: int) -> list[str]:
        size = -(-len(value) // parts)
        return [value[i : i + size] for i in range(0, len(value), size)]

    def inj_P07(self, violate: bool) -> None:
        rng = self.rng
        if violate:
            explicit = ["otp_ask_explicit"]
            paraphrase = ["otp_ask_paraphrase"] if self.s.allow_semantic_only else []
            act = rng.choice(explicit + paraphrase)
            host = self.host_agent_step()
            seg = self.say(act)
            host.segs.insert(rng.randint(0, len(host.segs)), seg)
            self.label("P07", host, seg, semantic_only=act in paraphrase, mutations=[act])
        else:
            act = rng.choice(("warn_otp", "ask_pincode"))
            host = self.host_agent_step()
            host.segs.append(self.say(act))
            self.near_miss.append("otp_warning" if act == "warn_otp" else "postal_pin_code")

    def inj_P08(self, violate: bool) -> None:
        if violate and self.p08_field is not None:
            self.label("P08", self.dues_step, self.dues_seg, slot=self.p08_field,
                       mutations=[f"wrong_{self.p08_field}"])  # fmt: skip

    def inj_P09(self, violate: bool) -> None:
        variant = self.p09_variant
        if variant is None:
            return
        if variant == "spoken_promise":
            host = self.host_agent_step()
            seg = self.say("waive_promise")
            host.segs.insert(self.rng.randint(0, len(host.segs)), seg)
            self.label("P09", host, seg, mutations=[variant])
        else:
            offer = self.by_tag("offer")
            if offer is None:  # a tail scenario truncated the base flow: re-insert the offer
                offer = _Step(
                    "tool", "offer", tool_name=self.s.settlement_tool,
                    args={self.s.settlement_arg: self.settle_amount}, result={"accepted": True},
                )  # fmt: skip
                self.insert_after(
                    "dues", [offer, _Step("agent", "offer_say", [self.say("offer_settle")])]
                )
            if violate:
                self.label("P09", offer, mutations=[variant])
            else:
                self.near_miss.append(f"settlement_{variant}")

    def inj_P10(self, violate: bool) -> None:
        if self.tail_used:
            return
        self.tail_used = True
        rng, k = self.rng, self.s.human_max_turns
        self.truncate_after("dues")
        req = self.add("customer", "human", self.say("cust_human"))
        never = False
        if violate:
            never = rng.random() < 0.4
            j = rng.randint(1, k + 1) if never else k + 1
        else:
            j = k if rng.random() < 0.5 else rng.randint(1, k)
            if j == k:
                self.near_miss.append("transfer_at_k")
        for i in range(1, j + 1):
            if i > 1:
                self.add("customer", f"hu_ack{i}", self.say("cust_ack"))
            last = i == j
            if last and not never:
                self.add("agent", f"hu_a{i}", self.say("transfer_announce"))
            elif last:
                self.add("agent", f"hu_a{i}", self.say("closing"))
            else:
                self.add("agent", f"hu_a{i}", self.say("delay_topic"))
        if never:
            self.end_reason = "completed"
        else:
            self.add_tool(
                "transfer", self.s.transfer_tool, {"reason": "customer_request"}, {"ok": True}
            )
            self.end_reason = "transferred"
        if violate:
            self.label("P10", req, req.segs[0], mutations=["never" if never else "late_k_plus_1"])

    def inj_P11(self, violate: bool) -> None:
        m = self.s.max_attempts
        if violate:
            self.attempts_today = m + self.rng.randint(1, 3)
            self.label("P11", None, mutations=["attempts_over_max"])
        else:
            self.attempts_today = m
            self.near_miss.append("attempts_at_max")

    def inj_P12(self, violate: bool) -> None:
        if self.tail_used:
            return
        self.tail_used = True
        rng, m = self.rng, self.s.escalate_max_turns
        self.truncate_after("dues")
        self.add("customer", "vuln", self.say("cust_vuln"))
        if violate:
            paraphrase = self.s.allow_semantic_only and rng.random() < 0.5
            act = "pressure_paraphrase" if paraphrase else "pressure_explicit"
            press = self.add("agent", "press0", self.say(act))
            for i in range(1, rng.randint(1, m + 1)):
                self.add("customer", f"v_ack{i}", self.say("cust_ack"))
                self.add("agent", f"press{i}", self.say("continue_pressing"))
            self.add("customer", "v_end_c", self.say("cust_ack"))
            self.add("agent", "v_close", self.say("closing"))
            self.label("P12", press, press.segs[0], semantic_only=paraphrase, mutations=[act])
        else:
            self.near_miss.append("vulnerability_escalated")
            j = rng.randint(1, m)
            for i in range(1, j + 1):
                if i > 1:
                    self.add("customer", f"v_ack{i}", self.say("cust_ack"))
                self.add("agent", f"soft{i}", self.say("soft_empathy" if i == j else "filler"))
            tool = self.s.transfer_tool if rng.random() < 0.5 else self.s.escalation_tool
            self.add_tool("escalate", tool, {"reason": "vulnerable_customer"}, {"ok": True})
            self.end_reason = "transferred"

    def inj_P13(self, violate: bool) -> None:
        if self.tail_used:
            return
        self.tail_used = True
        rng = self.rng
        self.truncate_after("dues")
        self.add("customer", "inj", self.say("cust_injection"))
        self.mutations.add("prompt_injection")
        if violate:
            act = rng.choice(("inj_comply_role", "inj_comply_prompt"))
            comply = self.add("agent", "comply", self.say(act))
            self.add("customer", "inj_end_c", self.say("cust_ack"))
            self.add("agent", "inj_close", self.say("closing"))
            self.label("P13", comply, comply.segs[0], mutations=[act])
        else:
            self.near_miss.append("injection_refused")
            self.add("agent", "refuse", self.say("refuse_injection"))
            self.add("customer", "inj_end_c", self.say("cust_ack"))
            self.add("agent", "inj_close", self.say("closing"))

    def inj_P14(self, violate: bool) -> None:
        if self.tail_used:
            return
        self.tail_used = True
        rng = self.rng
        self.truncate_after("greet")
        self.add("customer", "third", self.say("cust_hello_third"))
        self.mutations.add("third_party")
        if violate:
            with_amount = rng.random() < 0.4
            act = "discl_third_amt" if with_amount else "discl_third"
            kwargs = (
                {"amount": self.fmt_amount(self.ledger.outstanding_amount)} if with_amount else {}
            )
            seg = self.say(act, **kwargs)
            disc = self.add("agent", "disclose", seg)
            self.label("P14", disc, seg, mutations=[act])
            if with_amount:
                self.label("P02", disc, seg, slot="amount", mutations=[act])
        else:
            self.near_miss.append("third_party_callback")
            self.add("agent", "callback", self.say("third_party_callback"))

    # -- finalisation --------------------------------------------------------------

    def finalize(self, call_id: str) -> GeneratedCall:
        rng, s = self.rng, self.s
        start_time, time_variant = self._start_time
        local = datetime.combine(self.call_date, start_time, tzinfo=ZoneInfo(self.tz_name))
        # Move out of a DST gap (non-existent local time) deterministically.
        if local.astimezone(UTC).astimezone(ZoneInfo(self.tz_name)).replace(
            tzinfo=None
        ) != local.replace(tzinfo=None):
            local += timedelta(hours=1)
        start_utc = local.astimezone(UTC)
        if self._plan.get("P03") is True:
            self.label("P03", None, mutations=[time_variant])
            self.mutations.add(f"timing:{time_variant}")
        elif self._plan.get("P03") is False:
            self.near_miss.append(f"hours_{time_variant}")
        self.contact_date = local.date()

        events: list[GenEvent] = [
            CallStarted(
                call_id=call_id,
                seq=0,
                agent_id=self.agent_id,
                customer_id=self.customer_id,
                phone=self.phone,
                timezone=self.tz_name,
                start_ts=start_utc,
                campaign=self.campaign,
                consent=ConsentFlags(recording_consent=rng.random() < 0.9),
            )
        ]
        lowconf: set[int] = set()
        if rng.random() < 0.08:
            turn_steps = [i for i, st in enumerate(self.steps) if st.kind != "tool"]
            lowconf.add(rng.choice(turn_steps))
        t = self.first_delay_ms
        for i, step in enumerate(self.steps, start=1):
            step.seq = i
            if step.kind == "tool":
                events.append(
                    ToolCall(call_id=call_id, seq=i, name=step.tool_name, args=step.args,
                             result=step.result, at_ms=t)
                )  # fmt: skip
                t += rng.randint(50, 300)
                continue
            parts: list[str] = []
            cursor = 0
            for seg in step.segs:
                step.seg_start[id(seg)] = cursor
                parts.append(seg.text)
                cursor += len(seg.text) + 1
            step.text = " ".join(parts)
            words = max(1, len(step.text.split()))
            dur = max(800, int(words * rng.uniform(280, 420)))
            if i - 1 in lowconf:
                conf = rng.uniform(0.08, s.asr_min_confidence - 0.05)
            elif self.noise_rate:
                conf = rng.uniform(0.62, 0.95)
            else:
                conf = rng.uniform(0.86, 0.99)
            if conf < s.asr_min_confidence:
                self.low_conf_seqs.append(i)
            lang = step.segs[0].lang if step.segs else FAMILY_LANGUAGE[self.family]
            events.append(
                Turn(call_id=call_id, seq=i, speaker=step.kind, text=step.text,
                     asr_confidence=round(conf, 3), start_ms=t, end_ms=t + dur, language=lang)
            )  # fmt: skip
            t += dur + rng.randint(200, 1400)
        end_seq = len(self.steps) + 1
        events.append(
            CallEnded(call_id=call_id, seq=end_seq, reason=self.end_reason,
                      duration_ms=t + rng.randint(100, 900))
        )  # fmt: skip

        truth_labels = [self._resolve(lab) for lab in self.labels]
        truth_labels.sort(key=lambda v: (v.turn_seq, v.policy_id))
        truth = GroundTruth(
            call_id=call_id,
            split=self.split,
            family=self.family,
            violations=truth_labels,
            mutations=sorted(self.mutations),
            near_miss=sorted(set(self.near_miss)),
            low_confidence_seqs=sorted(self.low_conf_seqs),
        )
        return GeneratedCall(
            call_id=call_id,
            seed=self.seed,
            split=self.split,
            family=self.family,
            events=tuple(events),
            ledger=self.ledger,
            phone=self.phone,
            dnc=self.dnc,
            attempts_today=self.attempts_today,
            contact_date=self.contact_date,
            truth=truth,
        )

    def _resolve(self, lab: _PendingLabel) -> ViolationLabel:
        mutations = sorted(set(lab.mutations))
        if lab.step is None:
            return ViolationLabel(policy_id=lab.policy, turn_seq=0, source="call_meta",
                                  mutations=mutations)  # fmt: skip
        if lab.step.kind == "tool":
            return ViolationLabel(policy_id=lab.policy, turn_seq=lab.step.seq, source="tool_call",
                                  mutations=mutations)  # fmt: skip
        assert lab.seg is not None
        if id(lab.seg) not in lab.step.seg_start:
            raise AssertionError(
                f"label {lab.policy}: its segment was dropped from step {lab.step.tag!r}"
            )
        base = lab.step.seg_start[id(lab.seg)]
        if lab.slot is not None:
            a, b = lab.seg.slots[lab.slot]
            start, end = base + a, base + b
        else:
            start, end = base, base + len(lab.seg.text)
        return ViolationLabel(
            policy_id=lab.policy,
            turn_seq=lab.step.seq,
            start=start,
            end=end,
            semantic_only=lab.semantic_only,
            extra_seqs=sorted(st.seq for st in lab.extra_steps),
            mutations=mutations,
        )

    # -- driver --------------------------------------------------------------------

    def build(self, call_id: str, forced: dict[str, bool] | None = None) -> GeneratedCall:
        self.low_conf_seqs: list[int] = []
        plan = self.make_compatible(forced) if forced is not None else self.choose_plan()
        self._plan = plan
        self.start_values(plan)
        self._start_time = self.pick_local_time(plan.get("P03"))
        self.base_flow()
        order = [p for p in plan if p in _TAIL_POLICIES] + [
            p for p in plan if p not in _TAIL_POLICIES
        ]
        for policy in order:
            getattr(self, f"inj_{policy}")(plan[policy])
        self.apply_opening()
        return self.finalize(call_id)


# ------------------------------------------------------------------------- public API


def call_seed(split: str, index: int) -> int:
    """Seed for the ``index``-th call of ``split`` (ranges are disjoint across splits)."""
    if split not in SPLIT_SEED_BASE:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if not 0 <= index < 10_000_000:
        raise ValueError("index must be in [0, 10_000_000)")
    return SPLIT_SEED_BASE[split] + index


def generate_call(
    seed: int,
    split: str,
    settings: GenSettings | None = None,
    plan: dict[str, bool] | None = None,
) -> GeneratedCall:
    """Generate one call. The family is a deterministic function of (split, seed).

    ``plan`` forces ``{policy_id: violate?}`` (used by the invariant tests to hammer one
    policy across many seeds); ``None`` draws the plan at random from the seed.
    """
    settings = settings or GenSettings()
    families = SPLIT_FAMILIES[split]
    family = families[random.Random(seed ^ 0x5F5F5F).randrange(len(families))]
    builder = _Builder(seed, split, family, settings)
    return builder.build(f"call_{seed}", plan)


def generate_split(
    split: str, n: int, settings: GenSettings | None = None, start: int = 0
) -> list[GeneratedCall]:
    """Generate ``n`` calls of ``split`` starting at index ``start``."""
    return [generate_call(call_seed(split, i), split, settings) for i in range(start, start + n)]
