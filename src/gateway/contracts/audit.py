from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from gateway.contracts.base import ActionId, Contract, SessionId, Sha256
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import LLMCallRecord, Tier
from gateway.contracts.tools import ToolCallRecord


class RouteDecision(Contract):
    initial_tier: Tier
    final_tier: Tier
    complexity_score: float = Field(ge=0, le=1)
    reason_codes: tuple[str, ...]
    features: dict[str, float]


class CacheDecision(Contract):
    outcome: Literal["disabled", "ineligible", "miss", "near_miss_rejected", "hit"]
    reason: str | None = None
    namespace: Sha256 | None = None
    similarity: float | None = None
    source_trace_id: str | None = None


class GuardrailStage(StrEnum):
    INPUT = "input"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RETRIEVAL = "retrieval"
    OUTPUT = "output"


class Action(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    RESTRICT = "restrict"  # continue, but nothing in this turn may write
    REQUIRE_CONFIRMATION = "require_confirmation"
    REGENERATE = "regenerate"
    BLOCK = "block"


class GuardrailVerdict(Contract):
    """Holds no matched text, which may itself be the PII or attack that triggered the check."""

    guardrail: str
    stage: GuardrailStage
    action: Action
    reason_codes: tuple[str, ...] = ()
    score: float | None = None
    latency_ms: float


class AuditRecord(Contract):
    schema_version: Literal[1] = 1
    trace_id: str
    turn_id: str | None
    session_id: SessionId | None
    retry_of: str | None = None
    action_id: ActionId | None = None
    principal_id: str
    recorded_at: datetime
    status: TurnStatus

    release_id: str
    prompt_hash: Sha256
    policy_hash: Sha256
    model_config_hash: Sha256
    corpus_hash: Sha256
    tool_schema_hash: Sha256
    app_version: str

    model_used: str | None = None
    route: RouteDecision | None = None
    llm_calls: tuple[LLMCallRecord, ...] = ()
    cache_hit: bool = False
    cache: CacheDecision = CacheDecision(outcome="disabled")
    guardrail_verdicts: tuple[GuardrailVerdict, ...] = ()
    tool_calls: tuple[ToolCallRecord, ...] = ()
    retrieved_doc_ids: tuple[str, ...] = ()
    cited_doc_ids: tuple[str, ...] = ()

    input_tokens: int = 0
    output_tokens: int = 0
    estimated_usd_cost: Decimal = Decimal(0)
    pricing_id: str
    latency_ms: dict[str, float]

    user_message_redacted: str = ""
    response_redacted: str = ""
    error_code: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.cache_hit != (self.cache.outcome == "hit"):
            raise ValueError("cache_hit disagrees with cache.outcome")
        if self.input_tokens != sum(c.usage.input_total for c in self.llm_calls):
            raise ValueError("input_tokens is not the sum of the calls")
        if self.output_tokens != sum(c.usage.output for c in self.llm_calls):
            raise ValueError("output_tokens is not the sum of the calls")
        return self
