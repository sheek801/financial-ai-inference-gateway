"""The session graph. Its state is checkpointed, so everything in it must already be sanitized."""

import operator
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RunnableConfig

from gateway.contracts.audit import Action, GuardrailStage, GuardrailVerdict
from gateway.contracts.http import Citation, Principal, TurnStatus
from gateway.contracts.llm import Block, Message, TextBlock, ToolUseBlock
from gateway.errors import GatewayError
from gateway.governance.audit import TurnTrace
from gateway.guardrails.pii import redact
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import Chunk
from gateway.runtime.agent import LoopContext, Outcome, run_loop, user_message
from gateway.tools.executor import TurnTools, redact_strings

FALLBACK_REPLY = (
    "I couldn't complete that request. Please try rephrasing it, or ask me to open a ticket for a specialist."
)
REFUSAL_REPLY = (
    "I can't help with that request. I can help with transactions, disputes, fees, and bank policies."
)
_CITATION = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+)\]")


@dataclass
class TurnContext:
    """Everything a turn needs. Passed as runtime context, which LangGraph does not persist."""

    principal: Principal
    index: Bm25Index
    tools: TurnTools
    loop: LoopContext
    trace: TurnTrace
    customer_context: str
    status: TurnStatus = TurnStatus.ERROR
    reply: str = ""
    citations: tuple[Citation, ...] = ()
    chunks: list[Chunk] = field(default_factory=list)


class SessionState(TypedDict, total=False):
    history: Annotated[list[dict[str, Any]], operator.add]
    message: str


def _guarded(name: str, node: Any) -> Any:
    """LangGraph writes a failed node's exception to the checkpoint, so keep input out of the exception."""

    def run(state: SessionState, runtime: Runtime[TurnContext]) -> dict[str, Any]:
        try:
            with runtime.context.trace.stage(name):
                return node(state, runtime.context)
        except GatewayError:
            raise
        except Exception as error:
            raise GatewayError(f"internal_{type(error).__name__}", 500) from None

    return run


def _retrieve(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    ctx.chunks = ctx.index.search(state["message"], ctx.principal.role)
    ctx.trace.retrieved_doc_ids = tuple(dict.fromkeys(c.doc_id for c in ctx.chunks))
    return {}


def _clean(message: Message) -> Message:
    if message.role != "assistant":
        return message

    def clean(block: Block) -> Block:
        if isinstance(block, TextBlock):
            return TextBlock(text=redact(block.text)[0])
        if isinstance(block, ToolUseBlock):
            return block.model_copy(update={"input": redact_strings(block.input)})
        return block

    return Message(role="assistant", content=tuple(clean(b) for b in message.content))


def find_citations(reply: str, chunks: Sequence[Chunk]) -> tuple[Citation, ...]:
    known = {c.chunk_id: c for c in chunks}
    cited = dict.fromkeys(i for i in _CITATION.findall(reply) if i in known)
    return tuple(Citation(doc_id=known[i].doc_id, chunk_id=i, title=known[i].title) for i in cited)


def _turn(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    history = [Message.model_validate(m) for m in state.get("history", [])]
    context = None if history else ctx.customer_context
    asked = user_message(state["message"], ctx.chunks, context)
    outcome: Outcome
    try:
        outcome, raw = run_loop([*history, asked], ctx.loop)
    finally:
        ctx.trace.llm_calls.extend(ctx.loop.calls)
    added = [_clean(m) for m in raw]

    if outcome == "refused":
        ctx.status, ctx.reply = TurnStatus.PROVIDER_REFUSAL, REFUSAL_REPLY
        return {}  # keeping the message would make later turns fail the same way
    if outcome == "limit":
        ctx.status, ctx.reply = TurnStatus.FALLBACK, FALLBACK_REPLY
        added.append(Message(role="assistant", content=(TextBlock(text=FALLBACK_REPLY),)))
    else:
        ctx.reply = added[-1].text
        ctx.citations = find_citations(ctx.reply, ctx.chunks)
        ctx.status = TurnStatus.AWAITING_CONFIRMATION if ctx.tools.staged else TurnStatus.ANSWERED
        leaked = redact(raw[-1].text)[1]
        ctx.trace.verdicts.append(
            GuardrailVerdict(
                guardrail="pii",
                stage=GuardrailStage.OUTPUT,
                action=Action.REDACT if leaked else Action.ALLOW,
                reason_codes=tuple(k.value for k in leaked),
                latency_ms=0.0,
            )
        )
    return {"history": [m.model_dump(mode="json") for m in (asked, *added)]}


class SessionGraph:
    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        graph = StateGraph(SessionState, context_schema=TurnContext)
        graph.add_node("retrieve", _guarded("retrieve", _retrieve))
        graph.add_node("turn", _guarded("turn", _turn))
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "turn")
        graph.add_edge("turn", END)
        self._graph = graph.compile(checkpointer=SqliteSaver(self._conn))

    @staticmethod
    def _config(session_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": session_id}}

    def run(self, session_id: str, message: str, ctx: TurnContext) -> None:
        self._graph.invoke({"message": message}, self._config(session_id), context=ctx)

    def append_exchange(self, session_id: str, user: str, assistant: str) -> None:
        messages = [
            Message(role="user", content=(TextBlock(text=user),)),
            Message(role="assistant", content=(TextBlock(text=assistant),)),
        ]
        self._graph.update_state(
            self._config(session_id),
            {"history": [m.model_dump(mode="json") for m in messages]},
            as_node="turn",
        )

    def history(self, session_id: str) -> list[Message]:
        values = self._graph.get_state(self._config(session_id)).values
        return [Message.model_validate(m) for m in values.get("history", [])]

    def close(self) -> None:
        self._conn.close()
