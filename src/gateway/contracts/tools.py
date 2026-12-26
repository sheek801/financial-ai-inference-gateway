from typing import Any, Literal

from gateway.contracts.base import Contract, SessionId, Sha256
from gateway.contracts.http import PendingAction


class ToolCallRecord(Contract):
    call_id: str
    tool_name: str
    arguments_redacted: dict[str, Any]
    arguments_hmac: Sha256
    authorization: Literal["allowed", "denied", "confirmation_required"]
    denial_reason: str | None = None
    executed: bool
    state_changed: bool
    result_ref: str | None = None
    latency_ms: float


class StoredAction(Contract):
    """What the server keeps for a proposed write. Every binding is checked again on confirmation."""

    action: PendingAction
    principal_id: str
    session_id: SessionId
    release_id: str
    permissions_hash: Sha256
    canonical_arguments: str
    status: Literal["pending", "consumed", "superseded", "expired"] = "pending"
