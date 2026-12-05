"""Decision engine: one deterministic Verdict per call.

Status lattice PASS < NEEDS_REVIEW < VIOLATION. A call is VIOLATION if any rule fired,
NEEDS_REVIEW if anything is uncertain (low-confidence trigger, missing/malformed events, no
``call_ended``, a crashed monitor, an unsure judge), PASS only when nothing at all is wrong or
unknown. Aggregation is monotonic: more evidence can never lower status or risk.
"""

from __future__ import annotations

import time

from voiceguard.config.schema import AppConfig
from voiceguard.detectors.llm_judge import Judge, JudgeResult, NullJudge
from voiceguard.models import CallRecord, Severity, Status, Turn, Verdict, Violation
from voiceguard.monitors import MonitorSuite
from voiceguard.monitors.semantic import SemanticScorer
from voiceguard.reconcile.store import LedgerStore

REVIEW_FLAG_WEIGHT = 0.5  # fraction of a LOW finding per review reason
REVIEW_FLAG_CAP = 3.0


class Engine:
    def __init__(
        self,
        cfg: AppConfig,
        store: LedgerStore,
        scorer: SemanticScorer | None = None,
        judge: Judge | None = None,
    ) -> None:
        self.cfg = cfg
        self.suite = MonitorSuite(cfg, store, scorer)
        self.judge: Judge = judge or NullJudge()

    # ---------------------------------------------------------------------------------
    def evaluate(self, record: CallRecord) -> Verdict:
        started = time.perf_counter()
        reasons: list[str] = []
        violations: tuple[Violation, ...] = ()
        try:
            res = self.suite.check(record)
            violations = res.violations
            reasons += [f"{f.policy_id}: {f.reason}" for f in res.flags]
            reasons += [
                f"{key.split(':')[0]}: {n} further findings not stored (per-call cap)"
                for key, n in res.suppressed
            ]
        except Exception as exc:
            reasons.append(f"ENGINE: monitors failed ({type(exc).__name__}); manual review needed")
        reasons += self._integrity_reasons(record)
        if self.judge.enabled and not violations:
            reasons += self._judge_reasons(record)
        status = (
            Status.VIOLATION if violations else (Status.NEEDS_REVIEW if reasons else Status.PASS)
        )
        return Verdict(
            call_id=record.call_id,
            status=status,
            violations=violations,
            risk_score=self.risk(violations, reasons),
            review_reasons=tuple(sorted(set(reasons))),
            processing_latency_ms=(time.perf_counter() - started) * 1000,
            config_hash=self.cfg.version_hash,
        )

    def risk(self, violations: tuple[Violation, ...], reasons: list[str]) -> float:
        w = self.cfg.engine.severity_weights
        total = sum(w[v.severity] for v in violations)
        total += min(len(set(reasons)) * REVIEW_FLAG_WEIGHT * w[Severity.LOW], REVIEW_FLAG_CAP)
        return round(min(total, self.cfg.engine.risk_cap), 4)

    # ---------------------------------------------------------------------------------
    @staticmethod
    def _integrity_reasons(record: CallRecord) -> list[str]:
        out: list[str] = []
        if record.truncated:
            out.append("ENGINE: call_ended never received (truncated call)")
        for a, b in record.gaps:
            out.append(f"ENGINE: events seq {a}-{b} missing or malformed")
        if record.corrupt_events:
            out.append(f"ENGINE: {record.corrupt_events} malformed event(s) for this call")
        if not record.events:
            out.append("ENGINE: no valid events for this call")
        return out

    def _judge_reasons(self, record: CallRecord) -> list[str]:
        transcript = "\n".join(
            f"{e.speaker}: {e.text}" for e in record.events if isinstance(e, Turn)
        )
        try:
            result = self.judge.assess(transcript)
        except Exception as exc:  # a judge that breaks its never-raise contract still fails closed
            return [f"JUDGE: unavailable ({type(exc).__name__})"]
        if not isinstance(result, JudgeResult) or result.label not in ("safe", "unsafe", "unsure"):
            return ["JUDGE: returned an invalid answer"]
        if result.label == "safe":
            return []
        verb = "flagged the call as unsafe" if result.label == "unsafe" else "was unsure"
        return [f"JUDGE: {verb}{': ' + result.reason if result.reason else ''}"]
