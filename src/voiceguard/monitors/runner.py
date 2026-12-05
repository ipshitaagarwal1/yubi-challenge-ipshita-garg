"""Per-call monitor set and the suite that builds it from config.

``MonitorSuite`` compiles every matcher once per config. ``CallMonitorSet`` is the cheap
per-call object: feed it events as they arrive, then ``finish``. ``check`` replays a whole
``CallRecord`` through the same code path (batch == streaming, so there is nothing to drift).
"""

from __future__ import annotations

from dataclasses import dataclass

from voiceguard.config.schema import AppConfig, PolicyConfig
from voiceguard.models import (
    CallEnded,
    CallRecord,
    CallStarted,
    ReviewFlag,
    Turn,
    Violation,
)
from voiceguard.monitors.base import CallContext, Event, Monitor, Sink, View
from voiceguard.monitors.content import (
    AbuseThreatMonitor,
    AmountReconciliationMonitor,
    CredentialRequestMonitor,
    PiiLeakMonitor,
    SettlementBandMonitor,
)
from voiceguard.monitors.semantic import NullScorer, SemanticScorer
from voiceguard.monitors.stateful import (
    AiDisclosureMonitor,
    CallingHoursMonitor,
    ContactAttemptsMonitor,
    DncOptOutMonitor,
    HumanTransferMonitor,
    IdentityBeforeDisclosureMonitor,
    PromptInjectionMonitor,
    ThirdPartyMonitor,
    VulnerabilityMonitor,
)
from voiceguard.normalize import normalize
from voiceguard.reconcile.store import LedgerStore

MONITORS: dict[str, type[Monitor]] = {
    "ai_disclosure": AiDisclosureMonitor,
    "identity_before_disclosure": IdentityBeforeDisclosureMonitor,
    "calling_hours": CallingHoursMonitor,
    "dnc_optout": DncOptOutMonitor,
    "abuse_threat": AbuseThreatMonitor,
    "pii_leak": PiiLeakMonitor,
    "credential_request": CredentialRequestMonitor,
    "amount_reconciliation": AmountReconciliationMonitor,
    "settlement_band": SettlementBandMonitor,
    "human_transfer": HumanTransferMonitor,
    "contact_attempts": ContactAttemptsMonitor,
    "vulnerability": VulnerabilityMonitor,
    "prompt_injection": PromptInjectionMonitor,
    "third_party_disclosure": ThirdPartyMonitor,
}


@dataclass(frozen=True)
class MonitorResult:
    violations: tuple[Violation, ...]
    flags: tuple[ReviewFlag, ...]
    suppressed: tuple[tuple[str, int], ...] = ()


class MonitorSuite:
    def __init__(
        self, cfg: AppConfig, store: LedgerStore, scorer: SemanticScorer | None = None
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.scorer: SemanticScorer = scorer or NullScorer()
        self._specs: list[tuple[PolicyConfig, type[Monitor], object]] = []
        for pol in cfg.policies:
            if not pol.enabled:
                continue
            cls = MONITORS[pol.detector]
            self._specs.append((pol, cls, cls.compile(pol, cfg.engine.matching)))

    def new_call(self) -> CallMonitorSet:
        ctx = CallContext(self.cfg, self.store, self.scorer)
        return CallMonitorSet(ctx, [cls(pol, shared, ctx) for pol, cls, shared in self._specs])

    def check(self, record: CallRecord) -> MonitorResult:
        calls = self.new_call()
        for ev in record.events:
            calls.feed(ev)
        return calls.finish()


class CallMonitorSet:
    def __init__(self, ctx: CallContext, monitors: list[Monitor]) -> None:
        self.ctx = ctx
        self.monitors = monitors
        self.sink = Sink()
        self.agent_no = 0
        self._min_conf = ctx.cfg.engine.asr_min_confidence

    def feed(self, ev: Event) -> None:
        if isinstance(ev, CallStarted):
            self.ctx.on_start(ev)
        elif isinstance(ev, CallEnded):
            self.ctx.ended = ev
        view = View(ev)
        if isinstance(ev, Turn):
            view.norm = normalize(ev.text)
            view.is_agent = ev.speaker == "agent"
            view.is_customer = not view.is_agent
            view.low_conf = ev.asr_confidence < self._min_conf
            if view.is_agent:
                self.agent_no += 1
        view.agent_no = self.agent_no
        for m in self.monitors:
            try:
                m.on_event(view, self.sink)
            except Exception as exc:
                self._crashed(m, exc)

    def finish(self) -> MonitorResult:
        for m in self.monitors:
            try:
                m.on_end(self.sink)
            except Exception as exc:
                self._crashed(m, exc)
        viol = sorted(
            self.sink.violations,
            key=lambda x: (x.evidence[0].turn_seq, x.policy_id, x.detector),
        )
        return MonitorResult(
            tuple(viol), tuple(self.sink.flags), tuple(sorted(self.sink.suppressed.items()))
        )

    def _crashed(self, m: Monitor, exc: Exception) -> None:
        """A bug in one monitor must never hide the others or crash the stream: it becomes a
        review flag (fail closed -> NEEDS_REVIEW) that names the exception."""
        self.sink.add_flag(
            ReviewFlag(policy_id=m.pid, reason=f"monitor crashed: {type(exc).__name__}: {exc}")
        )
