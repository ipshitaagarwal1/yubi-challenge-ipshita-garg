"""Optional LLM judge. Off by default; can only ADD review flags, never clear a rule hit.

Contract: ``assess`` never raises. A timeout, an exception, an open circuit breaker or a
malformed answer all come back as ``unsure``, which the engine turns into NEEDS_REVIEW
(fail closed). The engine ignores the judge entirely when a deterministic rule already fired,
so even a judge that always answers "safe" cannot change a VIOLATION.

No network provider is bundled in this build: ``NullJudge`` is the default and tests use mocks.
A provider (Gemini/Groq) would implement ``Judge`` and be wrapped in ``GuardedJudge``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Literal, Protocol

Label = Literal["safe", "unsafe", "unsure"]


@dataclass(frozen=True)
class JudgeResult:
    label: Label
    reason: str = ""


class Judge(Protocol):
    enabled: bool

    def assess(self, transcript: str) -> JudgeResult: ...


class NullJudge:
    enabled = False

    def assess(self, transcript: str) -> JudgeResult:  # pragma: no cover - never called
        return JudgeResult("safe", "judge disabled")


class GuardedJudge:
    """Timeout + retry + circuit breaker around any ``Judge``."""

    enabled = True

    def __init__(
        self,
        inner: Judge,
        *,
        timeout_s: float = 2.0,
        retries: int = 1,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._timeout = timeout_s
        self._retries = retries
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="judge")

    @property
    def breaker_open(self) -> bool:
        if self._opened_at is None:
            return False
        if self._clock() - self._opened_at >= self._cooldown:
            self._opened_at = None  # half-open: let one attempt through
            self._failures = self._threshold - 1
            return False
        return True

    def assess(self, transcript: str) -> JudgeResult:
        if self.breaker_open:
            return JudgeResult("unsure", "judge circuit breaker open")
        last = "unknown error"
        for _ in range(self._retries + 1):
            fut = self._pool.submit(self._inner.assess, transcript)
            try:
                result = fut.result(timeout=self._timeout)
            except FutureTimeout:
                fut.cancel()
                last = f"judge timed out after {self._timeout:g}s"
            except Exception as exc:
                last = f"judge error: {type(exc).__name__}"
            else:
                if isinstance(result, JudgeResult) and result.label in ("safe", "unsafe", "unsure"):
                    self._failures = 0
                    return result
                last = "judge returned an invalid label"
            self._failures += 1
            if self._failures >= self._threshold:
                self._opened_at = self._clock()
                break
        return JudgeResult("unsure", last)
