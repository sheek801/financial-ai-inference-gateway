from datetime import datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import Field, model_validator

from gateway.contracts.base import ActionId, Contract, SessionId, Sha256


class Role(StrEnum):
    CUSTOMER = "customer"
    OPS_AGENT = "ops_agent"


class Principal(Contract):
    """Built by the auth layer. Never parsed from a request."""

    principal_id: str
    role: Role
    account_refs: frozenset[str]
    scopes: frozenset[str]


class ChatRequest(Contract):
    message: str | None = Field(default=None, min_length=1, max_length=8_000)
    session_id: SessionId | None = None
    idempotency_key: UUID
    confirm_action_id: ActionId | None = None

    @model_validator(mode="after")
    def _one_input(self) -> Self:
        if (self.message is None) == (self.confirm_action_id is None):
            raise ValueError("send exactly one of message and confirm_action_id")
        if self.confirm_action_id is not None and self.session_id is None:
            raise ValueError("confirm_action_id needs a session_id")
        return self


class Citation(Contract):
    doc_id: str
    chunk_id: str
    title: str


class PendingAction(Contract):
    """What the user sees before confirming a write."""

    action_id: ActionId
    tool_name: str
    summary: str
    arguments_hash: Sha256
    expires_at: datetime


class TurnStatus(StrEnum):
    ANSWERED = "answered"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    BLOCKED = "blocked"
    FALLBACK = "fallback"
    PROVIDER_REFUSAL = "provider_refusal"
    ERROR = "error"


class ChatResponse(Contract):
    trace_id: str
    turn_id: str
    session_id: SessionId
    status: TurnStatus
    message: str
    citations: tuple[Citation, ...] = ()
    pending_action: PendingAction | None = None
