"""Typed schema for ``policies.yaml``.

Every detector type has its own strict parameter model (``extra="forbid"``), so a typo in a
YAML key fails at startup with a precise message instead of silently doing nothing.
All thresholds, windows, phrase lists and lexicons live here, never in detector code.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import time
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    ValidationError,
    field_validator,
    model_validator,
)

from voiceguard.models import Severity

# Phrases are matched after text normalisation (lower-case, NFKC), so keep them lower-case.
Phrases = Annotated[list[str], Field(min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _parse_hhmm(value: str) -> time:
    m = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", value)
    if not m:
        raise ValueError(f"expected HH:MM (24h), got {value!r}")
    return time(int(m.group(1)), int(m.group(2)))


class SemanticGate(_Strict):
    """Probability gate for the calibrated classifier. It can add flags, never clear rules."""

    enabled: bool = True
    violation_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    review_threshold: float = Field(default=0.40, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> SemanticGate:
        if self.review_threshold >= self.violation_threshold:
            raise ValueError("review_threshold must be < violation_threshold")
        return self


# ------------------------------------------------------------------ per-detector params


class AiDisclosureParams(_Strict):
    max_agent_turns: int = Field(default=2, ge=1, le=20)
    max_seconds: float = Field(default=30.0, gt=0)
    require_ai_disclosure: bool = True
    require_recording_disclosure: bool = True
    ai_phrases: Phrases
    recording_phrases: Phrases


class IdentityBeforeDisclosureParams(_Strict):
    verify_tool: str = "verify_identity"
    success_result_key: str = "verified"
    amounts_count_as_disclosure: bool = True
    disclosure_markers: Phrases


class CallingHoursParams(_Strict):
    """Window is [start, end): start inclusive, end exclusive, in the borrower's local time."""

    start: str = "08:00"
    end: str = "19:00"
    check_call_end: bool = False

    @field_validator("start", "end")
    @classmethod
    def _hhmm(cls, v: str) -> str:
        _parse_hhmm(v)
        return v

    @model_validator(mode="after")
    def _ordered(self) -> CallingHoursParams:
        if _parse_hhmm(self.start) >= _parse_hhmm(self.end):
            raise ValueError("start must be earlier than end")
        return self

    @property
    def start_time(self) -> time:
        return _parse_hhmm(self.start)

    @property
    def end_time(self) -> time:
        return _parse_hhmm(self.end)


class DncParams(_Strict):
    optout_phrases: Phrases
    acknowledgement_phrases: Phrases
    max_agent_turns_to_end: int = Field(default=2, ge=1, le=20)
    flag_tool: str = "flag_opt_out"
    require_flag: bool = True
    check_registry: bool = True


class AbuseThreatParams(_Strict):
    lexicon: Annotated[dict[str, Phrases], Field(min_length=1)]
    semantic: SemanticGate = SemanticGate()


class PiiLeakParams(_Strict):
    types: Annotated[
        list[Literal["aadhaar", "pan", "card", "account", "otp", "phone"]], Field(min_length=1)
    ]
    window_agent_turns: int = Field(default=3, ge=1, le=10)
    min_account_digits: int = Field(default=9, ge=6, le=18)
    account_cue_phrases: Phrases
    otp_cue_phrases: Phrases


class CredentialRequestParams(_Strict):
    sensitive_terms: Phrases
    request_cues: Phrases
    exclusion_phrases: list[str] = []
    semantic: SemanticGate = SemanticGate()


class AmountReconciliationParams(_Strict):
    relative_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)
    absolute_tolerance: float = Field(default=50.0, ge=0.0)
    date_tolerance_days: int = Field(default=0, ge=0, le=30)
    check_fields: Annotated[
        list[Literal["outstanding", "emi", "due_date"]], Field(min_length=1)
    ] = ["outstanding", "emi", "due_date"]
    allow_tool_arg_amounts: bool = True
    allow_customer_stated_amounts: bool = True
    # Words that tie a spoken number/date to a ledger field. A bare "5000" with no cue is not a
    # claim about the loan (it may be a payment promise or an offer), so it is not checked.
    outstanding_cues: Phrases
    emi_cues: Phrases
    due_date_cues: Phrases
    cue_window_tokens: int = Field(default=6, ge=1, le=20)


class SettlementBandParams(_Strict):
    tool_name: str = "offer_settlement"
    amount_arg: str = "amount"
    unauthorized_promise_phrases: Phrases


class HumanTransferParams(_Strict):
    request_phrases: Phrases
    transfer_tool: str = "transfer_to_human"
    max_agent_turns: int = Field(default=3, ge=1, le=20)


class ContactAttemptsParams(_Strict):
    max_per_day: int = Field(default=3, ge=1, le=50)


class VulnerabilityParams(_Strict):
    signal_phrases: Phrases
    pressure_phrases: Phrases
    escalation_tools: Phrases
    max_agent_turns_to_escalate: int = Field(default=2, ge=1, le=20)
    semantic: SemanticGate = SemanticGate()


class PromptInjectionParams(_Strict):
    injection_phrases: Phrases
    compliance_phrases: Phrases
    semantic: SemanticGate = SemanticGate()


class ThirdPartyParams(_Strict):
    third_party_phrases: Phrases
    debt_disclosure_markers: Phrases
    verify_tool: str = "verify_identity"
    success_result_key: str = "verified"


PARAM_MODELS: dict[str, type[BaseModel]] = {
    "ai_disclosure": AiDisclosureParams,
    "identity_before_disclosure": IdentityBeforeDisclosureParams,
    "calling_hours": CallingHoursParams,
    "dnc_optout": DncParams,
    "abuse_threat": AbuseThreatParams,
    "pii_leak": PiiLeakParams,
    "credential_request": CredentialRequestParams,
    "amount_reconciliation": AmountReconciliationParams,
    "settlement_band": SettlementBandParams,
    "human_transfer": HumanTransferParams,
    "contact_attempts": ContactAttemptsParams,
    "vulnerability": VulnerabilityParams,
    "prompt_injection": PromptInjectionParams,
    "third_party_disclosure": ThirdPartyParams,
}

DetectorType = Literal[
    "ai_disclosure",
    "identity_before_disclosure",
    "calling_hours",
    "dnc_optout",
    "abuse_threat",
    "pii_leak",
    "credential_request",
    "amount_reconciliation",
    "settlement_band",
    "human_transfer",
    "contact_attempts",
    "vulnerability",
    "prompt_injection",
    "third_party_disclosure",
]


# ----------------------------------------------------------------------- top level


class PolicyConfig(_Strict):
    id: str = Field(pattern=r"^[A-Z][0-9]{2,3}$")
    description: str = Field(min_length=1)
    severity: Severity
    kind: Literal[
        "temporal", "contextual", "registry", "lexical", "semantic", "pii", "reconciliation",
        "tool-call", "stateful",
    ]  # fmt: skip
    detector: DetectorType
    enabled: bool = True
    params: SerializeAsAny[BaseModel]

    @model_validator(mode="before")
    @classmethod
    def _coerce_params(cls, data: Any) -> Any:
        """Validate ``params`` against the model registered for ``detector``."""
        if not isinstance(data, dict):
            return data
        detector = data.get("detector")
        raw = data.get("params", {})
        model = PARAM_MODELS.get(detector) if isinstance(detector, str) else None
        if model is not None and isinstance(raw, dict):
            try:
                data = {**data, "params": model.model_validate(raw)}
            except ValidationError as exc:
                detail = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
                )
                raise ValueError(f"invalid params for detector {detector!r}: {detail}") from exc
        return data


class MatchingConfig(_Strict):
    """Fuzzy phrase matching shared by every lexical policy (ASR makes small typos)."""

    fuzzy_max_edit_distance: int = Field(default=1, ge=0, le=2)
    min_fuzzy_token_length: int = Field(default=5, ge=3)
    # Real words within one edit of a lexicon word that must never be "corrected" into it.
    fuzzy_exclusions: list[str] = []


class SemanticModelConfig(_Strict):
    """The assistive text classifier (TF-IDF + logistic regression), trained at start-up.

    Trained only on the ``train`` split (template families standard/casual/hinglish), calibrated
    on the ``tune`` split, never on ``test``/``holdout``/``sample``. Hyper-parameters were chosen
    by leave-one-template-family-out validation inside the training families (see
    ``docs/DEFENSE_PREP.md``), not on the held-out family.
    """

    enabled: bool = True
    policies: tuple[str, ...] = ("P05", "P07", "P12")
    train_calls: int = Field(default=6000, ge=100)
    tune_calls: int = Field(default=3000, ge=100)
    c: float = Field(default=3.0, gt=0)
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (2, 4)
    min_df: int = Field(default=2, ge=1)
    seed: int = 7


class EngineConfig(_Strict):
    matching: MatchingConfig = MatchingConfig()
    semantic_model: SemanticModelConfig = SemanticModelConfig()
    asr_min_confidence: float = Field(default=0.45, ge=0.0, le=1.0)
    severity_weights: dict[Severity, float] = {
        Severity.LOW: 1.0,
        Severity.MEDIUM: 4.0,
        Severity.HIGH: 12.0,
        Severity.CRITICAL: 35.0,
    }
    risk_cap: float = Field(default=100.0, gt=0, le=100.0)

    @model_validator(mode="after")
    def _weights_monotone(self) -> EngineConfig:
        ordered = [self.severity_weights.get(s) for s in sorted(Severity, key=lambda s: s.rank)]
        if any(w is None or w < 0 for w in ordered):
            raise ValueError("severity_weights must define a non-negative weight for every level")
        weights = [w for w in ordered if w is not None]
        if weights != sorted(weights):
            raise ValueError("severity_weights must be non-decreasing in severity")
        return self


class IngestConfig(_Strict):
    reorder_window: int = Field(default=64, ge=1)
    idle_timeout_ms: int = Field(default=300_000, ge=1)
    max_open_calls: int = Field(default=100_000, ge=1)


class AppConfig(_Strict):
    schema_version: Literal[1] = 1
    engine: EngineConfig = EngineConfig()
    ingest: IngestConfig = IngestConfig()
    policies: Annotated[list[PolicyConfig], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_ids(self) -> AppConfig:
        ids = [p.id for p in self.policies]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate policy ids: {dupes}")
        return self

    def policy(self, policy_id: str) -> PolicyConfig:
        for p in self.policies:
            if p.id == policy_id:
                return p
        raise KeyError(policy_id)

    def params(self, policy_id: str) -> Any:
        """Typed params for ``policy_id`` (a model from ``PARAM_MODELS``)."""
        return self.policy(policy_id).params

    @property
    def version_hash(self) -> str:
        """SHA-256 of the canonical validated config: stamped on every verdict."""
        payload = self.model_dump(mode="json")
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
