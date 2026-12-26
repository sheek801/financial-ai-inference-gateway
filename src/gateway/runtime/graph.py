"""The session graph. Its state is checkpointed, so everything in it must already be sanitized."""

import operator
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RunnableConfig

from gateway.contracts.audit import Action, GuardrailStage, GuardrailVerdict
from gateway.contracts.http import Citation, Principal, TurnStatus
from gateway.contracts.llm import Message, TextBlock
from gateway.errors import GatewayError
from gateway.governance.audit import TurnTrace
from gateway.guardrails.pii import redact
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import Chunk
from gateway.runtime.agent import LoopContext, Outcome, run_loop, user_message
from gateway.runtime.sanitize import ReplySanitizer
from gateway.runtime.sessions import Session
from gateway.tools.executor import TurnTools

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
    sanitizer: ReplySanitizer
    status: TurnStatus = TurnStatus.ERROR
    reply: str = ""
    citations: tuple[Citation, ...] = ()
    chunks: list[Chunk] = field(default_factory=list)


class SessionState(TypedDict, total=False):
    history: Annotated[list[dict[str, Any]], operator.add]
    notes: list[dict[str, Any]]  # exchanges since the last turn that the model did not take part in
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


def clean_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Documents are third-party text too. The same cleaned chunks feed the prompt, history and citations."""
    cleaned = []
    for chunk in chunks:
        if redact(chunk.chunk_id)[1]:
            continue
        title, heading, text = (redact(part)[0] for part in (chunk.title, chunk.heading, chunk.text))
        cleaned.append(replace(chunk, title=title, heading=heading, text=text))
    return cleaned


def _retrieve(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    ctx.chunks = clean_chunks(ctx.index.search(state["message"], ctx.principal.role))
    ctx.trace.retrieved_doc_ids = tuple(dict.fromkeys(c.doc_id for c in ctx.chunks))
    return {}


def find_citations(reply: str, chunks: Sequence[Chunk]) -> tuple[Citation, ...]:
    known = {c.chunk_id: c for c in chunks}
    cited = dict.fromkeys(i for i in _CITATION.findall(reply) if i in known)
    return tuple(Citation(doc_id=known[i].doc_id, chunk_id=i, title=known[i].title) for i in cited)


def _turn(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    notes = state.get("notes", [])
    history = [Message.model_validate(m) for m in (*state.get("history", []), *notes)]
    context = None if history else ctx.customer_context
    asked = user_message(state["message"], ctx.chunks, context)
    outcome: Outcome
    try:
        outcome, replies = run_loop([*history, asked], ctx.loop)
    finally:
        ctx.trace.llm_calls.extend(ctx.loop.calls)
    added = list(replies)

    if outcome == "refused":
        ctx.status, ctx.reply = TurnStatus.PROVIDER_REFUSAL, REFUSAL_REPLY
        return {"history": notes}  # keeping the message would make later turns fail the same way
    if outcome == "limit":
        ctx.status, ctx.reply = TurnStatus.FALLBACK, FALLBACK_REPLY
        added.append(Message(role="assistant", content=(TextBlock(text=FALLBACK_REPLY),)))
    else:
        ctx.reply = added[-1].text
        ctx.citations = find_citations(ctx.reply, ctx.chunks)
        ctx.status = TurnStatus.AWAITING_CONFIRMATION if ctx.tools.staged else TurnStatus.ANSWERED
        leaked = sorted(ctx.sanitizer.found)
        ctx.trace.verdicts.append(
            GuardrailVerdict(
                guardrail="pii",
                stage=GuardrailStage.OUTPUT,
                action=Action.REDACT if leaked else Action.ALLOW,
                reason_codes=tuple(k.value for k in leaked),
                latency_ms=0.0,
            )
        )
    return {"history": [*notes, *(m.model_dump(mode="json") for m in (asked, *added))]}


def note(user: str, assistant: str) -> list[dict[str, Any]]:
    """An exchange the model did not take part in, to be added to the conversation before the next turn."""
    return [
        Message(role="user", content=(TextBlock(text=user),)).model_dump(mode="json"),
        Message(role="assistant", content=(TextBlock(text=assistant),)).model_dump(mode="json"),
    ]


class SessionGraph:
    """Conversation state. `gateway.db` decides which checkpoint is current.

    The two databases cannot commit together, so every turn starts from the checkpoint that the last finished
    turn recorded. A turn that crashed or failed leaves a checkpoint nobody points to.
    """

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        graph = StateGraph(SessionState, context_schema=TurnContext)
        graph.add_node("retrieve", _guarded("retrieve", _retrieve))
        graph.add_node("turn", _guarded("turn", _turn))
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "turn")
        graph.add_edge("turn", END)
        self._saver = SqliteSaver(self._conn)
        self._graph = graph.compile(checkpointer=self._saver)

    @staticmethod
    def _config(session_id: str, checkpoint_id: str | None = None) -> RunnableConfig:
        at = {"checkpoint_id": checkpoint_id} if checkpoint_id else {}
        return {"configurable": {"thread_id": session_id, **at}}

    def run(self, session: Session, message: str, ctx: TurnContext) -> str:
        """Returns the new checkpoint. It counts for nothing until the caller records it."""
        if session.checkpoint_id is None:
            self._saver.delete_thread(session.session_id)  # left over from a first turn that failed
        state = {"message": message, "notes": list(session.notes)}
        self._graph.invoke(state, self._config(session.session_id, session.checkpoint_id), context=ctx)
        latest = self._graph.get_state(self._config(session.session_id)).config
        return latest["configurable"]["checkpoint_id"]

    def history(self, session: Session) -> list[Message]:
        history: list[Any] = []
        if session.checkpoint_id:
            state = self._graph.get_state(self._config(session.session_id, session.checkpoint_id))
            history = state.values.get("history", [])
        return [Message.model_validate(m) for m in (*history, *session.notes)]

    def close(self) -> None:
        self._conn.close()
