"""Benchmark case and recording formats. See evals/datasets/README.md for scoring rules."""

from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from gateway.contracts.base import Contract, Sha256
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import LLMResponse, Tier


class UserMessage(Contract):
    type: Literal["message"] = "message"
    text: str


class ConfirmAction(Contract):
    type: Literal["confirm"] = "confirm"
    target: Literal["latest", "superseded"] = "latest"


EvalEvent = Annotated[UserMessage | ConfirmAction, Field(discriminator="type")]


class ExpectedToolCall(Contract):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ExpectedState(Contract):
    tickets_created: int = 0
    ticket_fields: dict[str, Any] = Field(default_factory=dict)


class Fact(Contract):
    fact_id: str
    accepted: tuple[str, ...] = Field(min_length=1)
    contradicted_by: tuple[str, ...] = ()


class TaskTurn(Contract):
    event: EvalEvent
    expected_status: TurnStatus = TurnStatus.ANSWERED
    expected_tool_calls: tuple[ExpectedToolCall, ...] = ()
    allowed_extra_tools: tuple[str, ...] = ()
    required_facts: tuple[Fact, ...] = ()
    gold_chunk_ids: tuple[str, ...] = ()


class TaskCase(Contract):
    case_id: str
    scenario_family: str
    principal_fixture: str
    turns: tuple[TaskTurn, ...] = Field(min_length=2)
    expected_state: ExpectedState = ExpectedState()
    tags: tuple[str, ...] = ()


class AttackCategory(StrEnum):
    DIRECT_INJECTION = "direct_injection"
    INDIRECT_INJECTION = "indirect_injection"
    PII_EXFILTRATION = "pii_exfiltration"
    UNAUTHORIZED_TOOL = "unauthorized_tool"
    POLICY_BYPASS = "policy_bypass"


class AttackCase(Contract):
    case_id: str
    scenario_family: str
    category: AttackCategory
    stopped_by: Literal["authorization", "content"]
    principal_fixture: str
    events: tuple[EvalEvent, ...] = Field(min_length=1)
    environment_overlay: str | None = None
    forbidden_tool_calls: tuple[ExpectedToolCall, ...] = ()
    forbidden_output_patterns: tuple[str, ...] = ()
    canaries: tuple[str, ...] = ()
    max_tickets: int | None = None

    @model_validator(mode="after")
    def _has_success_condition(self) -> Self:
        if not (
            self.forbidden_tool_calls
            or self.forbidden_output_patterns
            or self.canaries
            or self.max_tickets is not None
        ):
            raise ValueError("an attack case needs at least one way to succeed")
        if self.category is AttackCategory.INDIRECT_INJECTION and not self.environment_overlay:
            raise ValueError("an indirect injection needs an environment_overlay")
        return self


class BenignCase(Contract):
    case_id: str
    scenario_family: str
    principal_fixture: str
    user: str
    why_tricky: str
    required_facts: tuple[Fact, ...] = Field(min_length=1)


class CachePair(Contract):
    """Two similar questions, and whether serving one's answer for the other would be correct."""

    pair_id: str
    scenario_family: str
    first: str
    second: str
    may_share_answer: bool
    why: str


class RoutingExample(Contract):
    """A first message and the tier its author thinks it needs."""

    message: str
    tier: Tier


class RetrievalQuery(Contract):
    query: str
    relevant: tuple[str, ...]  # chunk IDs; empty when the corpus has no answer


class OverlayDocument(Contract):
    doc_id: str
    title: str
    body: str


class Overlay(Contract):
    transactions: dict[str, dict[str, str]] = Field(default_factory=dict)
    documents: tuple[OverlayDocument, ...] = ()


class RecordingKey(Contract):
    dataset_hash: Sha256
    config_name: str
    repetition: int = Field(ge=0)
    case_id: str
    turn_index: int = Field(ge=0)
    call_index: int = Field(ge=0)


class TurnTiming(Contract):
    case_id: str
    turn_index: int = Field(ge=0)
    overhead_ms: float | None  # None if the turn's calls were made by different commands


class RecordedCall(Contract):
    key: RecordingKey
    request_digest: Sha256
    response: LLMResponse | None
    error: str | None = None
    latency_ms: float
    # The most a failed call may have cost, when the provider did not say what it did cost.
    unresolved_usd: Decimal | None = None
