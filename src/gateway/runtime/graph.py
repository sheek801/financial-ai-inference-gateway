"""The session graph. Its state is checkpointed, so everything in it must already be sanitized."""

import json
import operator
import sqlite3
import time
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
from gateway.guardrails.output import CITATION, SEARCH_RESULTS, Evidence, OutputGuard, correction
from gateway.guardrails.pii import redact
from gateway.guardrails.turn import TurnGuard
from gateway.retrieval.corpus import Chunk
from gateway.retrieval.hybrid import HybridIndex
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


@dataclass
class TurnContext:
    """Everything a turn needs. Passed as runtime context, which LangGraph does not persist."""

    principal: Principal
    index: HybridIndex
    guard: TurnGuard
    output_guard: OutputGuard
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


def _screen(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    if ctx.guard.admit_message(state["message"]):
        return {}
    ctx.status, ctx.reply = TurnStatus.BLOCKED, REFUSAL_REPLY
    return {"history": state.get("notes", [])}  # the message itself is never kept


def _retrieve(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    found = clean_chunks(ctx.index.search(state["message"], ctx.principal.role))
    ctx.chunks = [c for c in found if not ctx.guard.withholds(c.full_text, "document")]
    ctx.trace.retrieved_doc_ids = tuple(dict.fromkeys(c.doc_id for c in ctx.chunks))
    return {}


def _shown_chunks(history: Sequence[Message], chunks: Sequence[Chunk]) -> dict[str, str]:
    """Titles by chunk ID. A follow-up may cite something the model was shown in an earlier turn."""
    titles = {}
    for message in history:
        for block in message.content:
            if (
                message.role == "user"
                and isinstance(block, TextBlock)
                and block.text.startswith(SEARCH_RESULTS)
            ):
                found = json.loads(block.text[len(SEARCH_RESULTS) :])
                titles.update({c["chunk_id"]: c["title"] for c in found})
    return titles | {c.chunk_id: c.title for c in chunks}


def find_citations(reply: str, titles: dict[str, str]) -> tuple[Citation, ...]:
    cited = dict.fromkeys(i for i in CITATION.findall(reply) if i in titles)
    return tuple(Citation(doc_id=i.partition("#")[0], chunk_id=i, title=titles[i]) for i in cited)


def _problems(ctx: TurnContext, shown: Sequence[Message], reply: str, *, last_try: bool) -> tuple[str, ...]:
    """Check a draft against what the model was shown."""
    started = time.perf_counter()
    pending = ctx.tools.staged is not None
    problems = ctx.output_guard.check(reply, Evidence.collect(shown), action_pending=pending)
    action = Action.ALLOW if not problems else Action.BLOCK if last_try else Action.REGENERATE
    ctx.trace.verdicts.append(
        GuardrailVerdict(
            guardrail="output_checks",
            stage=GuardrailStage.OUTPUT,
            action=action,
            reason_codes=problems,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    )
    return problems


def _draft(shown: list[Message], ctx: TurnContext) -> tuple[Outcome, list[Message]]:
    """Run the agent, and give it one chance to rewrite a reply that fails the output checks.

    A rejected draft is dropped before the retry, so the model never sees it again. The tool results before it
    stay, and so does our correction, because the approved reply was written in answer to it.
    """
    outcome, added = run_loop(shown, ctx.loop)
    if outcome != "answered" or not _problems(ctx, [*shown, *added[:-1]], added[-1].text, last_try=False):
        return outcome, list(added)
    codes = ctx.trace.verdicts[-1].reason_codes
    kept = [*added[:-1], Message(role="user", content=(TextBlock(text=correction(codes)),))]
    ctx.loop.purpose = "regeneration"
    outcome, more = run_loop([*shown, *kept], ctx.loop)
    if outcome == "answered" and _problems(
        ctx, [*shown, *kept[:-1], *more[:-1]], more[-1].text, last_try=True
    ):
        outcome, more = "limit", more[:-1]
    # Without an approved answer there is nothing for the correction to explain.
    return outcome, [*(kept if outcome == "answered" else kept[:-1]), *more]


def _turn(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    notes = state.get("notes", [])
    history = [Message.model_validate(m) for m in (*state.get("history", []), *notes)]
    context = None if state.get("history") else ctx.customer_context
    asked = user_message(state["message"], ctx.chunks, context)
    try:
        outcome, added = _draft([*history, asked], ctx)
    finally:
        ctx.trace.llm_calls.extend(ctx.loop.calls)

    if outcome == "refused":
        ctx.status, ctx.reply = TurnStatus.PROVIDER_REFUSAL, REFUSAL_REPLY
        return {"history": notes}  # keeping the message would make later turns fail the same way
    if outcome == "limit" or ctx.loop.deadline.remaining() <= 0:
        if outcome == "answered":
            added.pop()
        ctx.status, ctx.reply = TurnStatus.FALLBACK, FALLBACK_REPLY
        added.append(Message(role="assistant", content=(TextBlock(text=FALLBACK_REPLY),)))
    else:
        ctx.reply = added[-1].text
        ctx.citations = find_citations(ctx.reply, _shown_chunks(history, ctx.chunks))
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


def _unless_blocked(_: SessionState, runtime: Runtime[TurnContext]) -> str:
    return END if runtime.context.status is TurnStatus.BLOCKED else "retrieve"


class SessionGraph:
    """Conversation state. `gateway.db` decides which checkpoint is current.

    The two databases cannot commit together, so every turn starts from the checkpoint that the last finished
    turn recorded. A turn that crashed or failed leaves a checkpoint nobody points to.
    """

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        graph = StateGraph(SessionState, context_schema=TurnContext)
        graph.add_node("screen", _guarded("screen", _screen))
        graph.add_node("retrieve", _guarded("retrieve", _retrieve))
        graph.add_node("turn", _guarded("turn", _turn))
        graph.add_edge(START, "screen")
        graph.add_conditional_edges("screen", _unless_blocked, ["retrieve", END])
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
