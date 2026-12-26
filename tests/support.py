"""Helpers for driving the gateway with a scripted model."""

import itertools
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from gateway.contracts.http import ChatRequest, ChatResponse, Principal
from gateway.contracts.llm import (
    LLMRequest,
    LLMResponse,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from gateway.runtime.service import ChatService

USAGE = TokenUsage(uncached_input=1000, output=100)
_call_ids = itertools.count()


def say(text: str, stop_reason: str = "end_turn") -> LLMResponse:
    return LLMResponse(content=(TextBlock(text=text),), stop_reason=stop_reason, usage=USAGE)


def use(*calls: tuple[str, dict[str, Any]]) -> LLMResponse:
    blocks = tuple(ToolUseBlock(id=f"toolu_{next(_call_ids)}", name=n, input=a) for n, a in calls)
    return LLMResponse(content=blocks, stop_reason="tool_use", usage=USAGE)


def script(*responses: LLMResponse) -> Callable[[LLMRequest], LLMResponse]:
    queue: Iterable[LLMResponse] = iter(responses)
    return lambda _: next(queue)  # type: ignore[call-overload]


def tool_results(request: LLMRequest) -> list[str]:
    return [b.content for m in request.messages for b in m.content if isinstance(b, ToolResultBlock)]


def ask(
    service: ChatService, who: Principal, message: str, session: str | None = None, **kw: Any
) -> ChatResponse:
    return service.handle(
        who, ChatRequest(message=message, session_id=session, idempotency_key=kw.get("key", uuid.uuid4()))
    )


def confirm(service: ChatService, who: Principal, response: ChatResponse, **kw: Any) -> ChatResponse:
    assert response.pending_action is not None
    return service.handle(
        who,
        ChatRequest(
            confirm_action_id=response.pending_action.action_id,
            session_id=response.session_id,
            idempotency_key=kw.get("key", uuid.uuid4()),
        ),
    )


TICKET = (
    "create_escalation_ticket",
    {"account_ref": "acct_alchk1", "reason_code": "merchant_dispute", "transaction_id": "txn_al0003"},
)
