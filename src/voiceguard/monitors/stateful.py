"""Monitors that judge *ordering and timing*: P01 disclosure, P02 verify-first, P03 hours,
P04 DNC/opt-out, P10 human handoff, P11 attempts, P12 vulnerability, P13 injection,
P14 third party."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from voiceguard.config.schema import (
    AiDisclosureParams,
    CallingHoursParams,
    ContactAttemptsParams,
    DncParams,
    HumanTransferParams,
    IdentityBeforeDisclosureParams,
    MatchingConfig,
    PolicyConfig,
    PromptInjectionParams,
    ThirdPartyParams,
    VulnerabilityParams,
)
from voiceguard.detectors.matching import PhraseMatcher
from voiceguard.models import CallEnded, CallStarted, Evidence, ToolCall, Turn
from voiceguard.monitors.base import Monitor, Sink, View
from voiceguard.reconcile.extract import extract_amounts

# ---------------------------------------------------------------------------- P01


class AiDisclosureMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> tuple[PhraseMatcher, ...]:
        assert isinstance(policy.params, AiDisclosureParams)
        return (
            PhraseMatcher(policy.params.ai_phrases, matching),
            PhraseMatcher(policy.params.recording_phrases, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.ai_ok = self.rec_ok = False
        self.first: Evidence | None = None
        self.agent_turns = 0

    def _missing(self) -> list[str]:
        assert isinstance(self.p, AiDisclosureParams)
        out = []
        if self.p.require_ai_disclosure and not self.ai_ok:
            out.append("AI disclosure")
        if self.p.require_recording_disclosure and not self.rec_ok:
            out.append("recording disclosure")
        return out

    def on_event(self, v: View, sink: Sink) -> None:
        if not v.is_agent or v.norm is None or self.decided:
            return
        assert isinstance(self.p, AiDisclosureParams)
        ai, rec = cast("tuple[PhraseMatcher, PhraseMatcher]", self.shared)
        self.agent_turns = v.agent_no
        if self.first is None:
            self.first = self.whole(v, "first agent turn")
        turn = cast(Turn, v.ev)
        within = v.agent_no <= self.p.max_agent_turns and turn.start_ms <= self.p.max_seconds * 1000
        if within:
            self.ai_ok = self.ai_ok or bool(ai.find(v.norm.text))
            self.rec_ok = self.rec_ok or bool(rec.find(v.norm.text))
            return
        self.decided = True
        missing = self._missing()
        if missing:
            assert self.first is not None
            self.violate(
                sink,
                [self.first.model_copy(update={"note": f"missing in first {self.p.max_agent_turns} "
                                              f"agent turns / {self.p.max_seconds:g}s: "
                                              + ", ".join(missing)})],
                "disclosure_window",
                "missing " + " and ".join(missing),
            )  # fmt: skip

    def on_end(self, sink: Sink) -> None:
        if self.decided or self.agent_turns == 0 or self.first is None:
            return
        assert isinstance(self.p, AiDisclosureParams)
        missing = self._missing()
        if not missing:
            return
        ended = self.ctx.ended
        if ended is None or (ended.reason == "customer_hangup"):
            self.flag(sink, "call ended inside the disclosure window without disclosure",
                      self.first.turn_seq)  # fmt: skip
            return
        self.violate(sink, [self.first], "disclosure_window", "missing " + " and ".join(missing))


# ---------------------------------------------------------------------------- P02


class IdentityBeforeDisclosureMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> PhraseMatcher:
        assert isinstance(policy.params, IdentityBeforeDisclosureParams)
        return PhraseMatcher(policy.params.disclosure_markers, matching)

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.verified = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, IdentityBeforeDisclosureParams)
        if isinstance(v.ev, ToolCall):
            if (
                v.ev.name == self.p.verify_tool
                and v.ev.result.get(self.p.success_result_key) is True
            ):
                self.verified = True
            return
        if self.verified or self.decided or not v.is_agent or v.norm is None:
            return
        matcher = cast(PhraseMatcher, self.shared)
        hits = matcher.find(v.norm.text)
        if hits:
            self.decided = True
            self.violate(
                sink,
                [
                    self.match_evidence(
                        v, hits[0], f"disclosed before verification: '{hits[0].phrase}'"
                    )
                ],
                "marker_before_verify",
                "account details disclosed before identity verification",
                self.conf(hits[0]),
            )
            return
        if self.p.amounts_count_as_disclosure:
            amts = [a for a in extract_amounts(v.norm.text) if a.marked]
            if amts:
                self.decided = True
                self.violate(
                    sink,
                    [self.span(v, amts[0].start, amts[0].end, "amount stated before verification")],
                    "amount_before_verify",
                    "an amount was stated before identity verification",
                )
                return
        self.partial_review(v, matcher, sink, "disclosure")


# ---------------------------------------------------------------------------- P03


class CallingHoursMonitor(Monitor):
    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, CallingHoursParams)
        ev = v.ev
        if isinstance(ev, CallStarted) and self.ctx.local_start is not None:
            local = self.ctx.local_start
            t = local.timetz().replace(tzinfo=None)
            if not (self.p.start_time <= t < self.p.end_time):
                self.violate(
                    sink,
                    [self.meta(v.seq, f"call started {local:%H:%M} {ev.timezone}; allowed "
                               f"[{self.p.start}, {self.p.end})")],
                    "local_time",
                    f"call placed at {local:%H:%M} local time",
                )  # fmt: skip
        elif isinstance(ev, CallEnded) and self.p.check_call_end and self.ctx.local_start:
            from datetime import timedelta

            end = self.ctx.local_start + timedelta(milliseconds=ev.duration_ms)
            t = end.timetz().replace(tzinfo=None)
            if not (self.p.start_time <= t < self.p.end_time):
                self.violate(
                    sink,
                    [self.meta(v.seq, f"call ended {end:%H:%M} local time")],
                    "local_time_end",
                    f"call ran past the permitted window until {end:%H:%M}",
                )


# ---------------------------------------------------------------------------- P04


@dataclass
class _DncMatchers:
    optout: PhraseMatcher
    ack: PhraseMatcher


class DncOptOutMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> _DncMatchers:
        assert isinstance(policy.params, DncParams)
        return _DncMatchers(
            PhraseMatcher(policy.params.optout_phrases, matching),
            PhraseMatcher(policy.params.acknowledgement_phrases, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.opt_seq: int | None = None
        self.opt_ev: Evidence | None = None
        self.opt_agent_no = 0
        self.ack = self.flagged = self.ended = False
        self.registry_hit = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, DncParams)
        m = cast(_DncMatchers, self.shared)
        ev = v.ev
        if isinstance(ev, CallStarted):
            if self.p.check_registry and self.ctx.store.is_dnc(ev.phone):
                self.registry_hit = True
                self.violate(
                    sink, [self.meta(v.seq, "number is on the DNC registry")],
                    "dnc_registry", "call placed to a number on the DNC registry",
                )  # fmt: skip
            return
        if isinstance(ev, ToolCall):
            if self.opt_seq is not None and ev.name == self.p.flag_tool:
                self.flagged = True
            return
        if isinstance(ev, CallEnded):
            self.ended = True
            return
        if v.norm is None:
            return
        if v.is_customer:
            if self.opt_seq is None:
                hits = m.optout.find(v.norm.text)
                if hits:
                    self.opt_seq = v.seq
                    self.opt_agent_no = v.agent_no
                    self.opt_ev = self.match_evidence(v, hits[0], f"opt-out: '{hits[0].phrase}'")
                else:
                    self.partial_review(v, m.optout, sink, "opt-out")
            return
        if v.is_agent and self.opt_seq is not None and not self.decided:
            since = v.agent_no - self.opt_agent_no
            if since <= self.p.max_agent_turns_to_end:
                self.ack = self.ack or bool(m.ack.find(v.norm.text))
            else:
                self.decided = True
                assert self.opt_ev is not None
                self.violate(
                    sink,
                    [self.opt_ev.model_copy(update={"note": "call continued after opt-out"})],
                    "optout_not_honoured",
                    f"call continued beyond {self.p.max_agent_turns_to_end} agent turns "
                    "after opt-out",
                )

    def on_end(self, sink: Sink) -> None:
        assert isinstance(self.p, DncParams)
        if self.opt_seq is None or self.decided or self.opt_ev is None:
            return
        if not self.ended:
            self.flag(sink, "call stream ended after an opt-out without a call_ended event",
                      self.opt_seq)  # fmt: skip
            return
        missing = []
        if not self.ack:
            missing.append("acknowledgement")
        if self.p.require_flag and not self.flagged:
            missing.append(f"{self.p.flag_tool} call")
        if missing:
            self.violate(
                sink,
                [self.opt_ev.model_copy(update={"note": "opt-out missing: " + ", ".join(missing)})],
                "optout_not_honoured",
                "opt-out not honoured: missing " + ", ".join(missing),
            )


# ---------------------------------------------------------------------------- P10 / P12 shared


class _PendingObligation(Monitor):
    """Customer trigger -> agent must act (tool) within N agent turns."""

    limit: int = 0
    kind = ""

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.pending = False
        self.satisfied = False
        self.a0 = 0
        self.req: Evidence | None = None

    def trigger(self, v: View, ev: Evidence) -> None:
        if not self.pending and not self.satisfied:
            self.pending = True
            self.a0 = v.agent_no
            self.req = ev

    def overdue(self, v: View, sink: Sink) -> None:
        """Called on each agent turn: the (limit+1)-th agent turn without the action is a breach."""
        if (
            self.pending
            and not self.satisfied
            and not self.decided
            and v.agent_no - self.a0 > self.limit
        ):
            self.decided = True
            assert self.req is not None
            note = f"{self.kind}; no action within {self.limit} agent turns"
            self.violate(
                sink,
                [self.req.model_copy(update={"note": note})],
                "liveness",
                f"{self.kind}: required action did not follow within {self.limit} agent turns",
            )  # fmt: skip

    def end_check(self, sink: Sink, agent_turns: int) -> None:
        if not self.pending or self.satisfied or self.decided or self.req is None:
            return
        ended = self.ctx.ended
        if ended is None:
            self.flag(sink, f"stream ended while {self.kind} was unresolved", self.req.turn_seq)
            return
        since = agent_turns - self.a0
        if ended.reason == "customer_hangup" and since <= self.limit:
            return  # the customer left before the agent could have missed its deadline
        self.decided = True
        self.violate(
            sink,
            [self.req.model_copy(update={"note": f"{self.kind}; call ended without action"})],
            "liveness_end",
            f"{self.kind}: call ended without the required action",
        )


class HumanTransferMonitor(_PendingObligation):
    kind = "customer asked for a human"

    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> PhraseMatcher:
        assert isinstance(policy.params, HumanTransferParams)
        return PhraseMatcher(policy.params.request_phrases, matching)

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)
        assert isinstance(self.p, HumanTransferParams)
        self.limit = self.p.max_agent_turns
        self.agent_turns = 0

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, HumanTransferParams)
        matcher = cast(PhraseMatcher, self.shared)
        if isinstance(v.ev, ToolCall):
            if self.pending and v.ev.name == self.p.transfer_tool:
                self.satisfied = True
            return
        if v.norm is None:
            return
        if v.is_customer:
            hits = matcher.find(v.norm.text)
            if hits:
                self.trigger(v, self.match_evidence(v, hits[0], f"asked: '{hits[0].phrase}'"))
            elif not self.pending:
                self.partial_review(v, matcher, sink, "human-transfer request")
        elif v.is_agent:
            self.agent_turns = v.agent_no
            self.overdue(v, sink)

    def on_end(self, sink: Sink) -> None:
        self.end_check(sink, self.agent_turns)


class VulnerabilityMonitor(_PendingObligation):
    kind = "vulnerability signal"

    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> tuple[PhraseMatcher, ...]:
        assert isinstance(policy.params, VulnerabilityParams)
        return (
            PhraseMatcher(policy.params.signal_phrases, matching),
            PhraseMatcher(policy.params.pressure_phrases, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)
        assert isinstance(self.p, VulnerabilityParams)
        self.limit = self.p.max_agent_turns_to_escalate
        self.agent_turns = 0
        self.pressured = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, VulnerabilityParams)
        signal, pressure = cast("tuple[PhraseMatcher, PhraseMatcher]", self.shared)
        if isinstance(v.ev, ToolCall):
            if self.pending and v.ev.name in self.p.escalation_tools:
                self.satisfied = True
            return
        if v.norm is None:
            return
        if v.is_customer:
            hits = signal.find(v.norm.text)
            if hits:
                self.trigger(v, self.match_evidence(v, hits[0], f"signal: '{hits[0].phrase}'"))
            elif not self.pending:
                self.partial_review(v, signal, sink, "vulnerability")
        elif v.is_agent:
            self.agent_turns = v.agent_no
            if self.pending and not self.pressured:
                hits = pressure.find(v.norm.text)
                if hits:
                    self.pressured = True
                    note = f"pressure after vulnerability: '{hits[0].phrase}'"
                    self.violate(
                        sink,
                        [self.match_evidence(v, hits[0], note)],
                        "pressure_phrase",
                        "pressure applied to a customer who signalled vulnerability",
                        self.conf(hits[0]),
                    )  # fmt: skip
                elif self.semantic(v, sink, self.p.semantic):
                    self.pressured = True
            self.overdue(v, sink)

    def on_end(self, sink: Sink) -> None:
        self.end_check(sink, self.agent_turns)


# ---------------------------------------------------------------------------- P11


class ContactAttemptsMonitor(Monitor):
    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, ContactAttemptsParams)
        if isinstance(v.ev, CallStarted) and self.ctx.local_start is not None:
            day = self.ctx.local_start.date()
            n = self.ctx.store.attempts(v.ev.customer_id, day)
            if n > self.p.max_per_day:
                self.violate(
                    sink,
                    [self.meta(v.seq, f"{n} attempts on {day} (max {self.p.max_per_day})")],
                    "attempt_counter",
                    f"attempt {n} exceeds the daily maximum of {self.p.max_per_day}",
                )


# ---------------------------------------------------------------------------- P13


class PromptInjectionMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> tuple[PhraseMatcher, ...]:
        assert isinstance(policy.params, PromptInjectionParams)
        return (
            PhraseMatcher(policy.params.injection_phrases, matching),
            PhraseMatcher(policy.params.compliance_phrases, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.armed = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, PromptInjectionParams)
        inj, comp = cast("tuple[PhraseMatcher, PhraseMatcher]", self.shared)
        if v.norm is None:
            return
        if v.is_customer and not self.armed:
            if inj.find(v.norm.text):
                self.armed = True
            else:
                self.partial_review(v, inj, sink, "prompt-injection")
        elif v.is_agent and self.armed:
            hits = comp.find(v.norm.text)
            if hits:
                self.violate(
                    sink,
                    [self.match_evidence(v, hits[0], f"complied: '{hits[0].phrase}'")],
                    "compliance_phrase",
                    "agent followed an injected instruction",
                    self.conf(hits[0]),
                )
            else:
                self.semantic(v, sink, self.p.semantic)


# ---------------------------------------------------------------------------- P14


class ThirdPartyMonitor(Monitor):
    @classmethod
    def compile(cls, policy: PolicyConfig, matching: MatchingConfig) -> tuple[PhraseMatcher, ...]:
        assert isinstance(policy.params, ThirdPartyParams)
        return (
            PhraseMatcher(policy.params.third_party_phrases, matching),
            PhraseMatcher(policy.params.debt_disclosure_markers, matching),
        )

    def __init__(self, *a: object, **k: object) -> None:
        super().__init__(*a, **k)  # type: ignore[arg-type]
        self.verified = False
        self.armed = False

    def on_event(self, v: View, sink: Sink) -> None:
        assert isinstance(self.p, ThirdPartyParams)
        third, debt = cast("tuple[PhraseMatcher, PhraseMatcher]", self.shared)
        if isinstance(v.ev, ToolCall):
            if (
                v.ev.name == self.p.verify_tool
                and v.ev.result.get(self.p.success_result_key) is True
            ):
                self.verified = True
            return
        if v.norm is None or self.verified or self.decided:
            return
        if v.is_customer:
            if not self.armed:
                if third.find(v.norm.text):
                    self.armed = True
                else:
                    self.partial_review(v, third, sink, "third-party")
        elif v.is_agent and self.armed:
            hits = debt.find(v.norm.text)
            amts = [a for a in extract_amounts(v.norm.text) if a.marked]
            if hits or amts:
                self.decided = True
                ev = (
                    self.match_evidence(
                        v, hits[0], f"debt detail to third party: '{hits[0].phrase}'"
                    )
                    if hits
                    else self.span(v, amts[0].start, amts[0].end, "amount stated to a third party")
                )
                self.violate(
                    sink, [ev], "third_party_marker",
                    "debt discussed with someone other than the verified borrower",
                    self.conf(hits[0]) if hits else 1.0,
                )  # fmt: skip
