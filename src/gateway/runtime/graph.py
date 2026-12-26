"""The session graph. Its state is checkpointed, so everything in it must already be sanitized."""

import operator
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RunnableConfig

from gateway.cache.admission import why_not_shareable
from gateway.cache.question import QuestionReader
from gateway.cache.turn import TurnCache
from gateway.contracts.audit import Action, GuardrailStage, GuardrailVerdict, RouteDecision
from gateway.contracts.http import Citation, Principal, TurnStatus
from gateway.contracts.llm import Message, TextBlock, Tier
from gateway.errors import GatewayError
from gateway.governance.audit import TurnTrace
from gateway.guardrails.output import CITATION, Evidence, OutputGuard, correction
from gateway.guardrails.pii import redact
from gateway.guardrails.turn import TurnGuard
from gateway.retrieval.corpus import Chunk
from gateway.retrieval.hybrid import HybridIndex
from gateway.routing.router import Router, Signals
from gateway.runtime.agent import LoopContext, Outcome, ask_once, run_loop, user_message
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
    router: Router
    routed: bool  # False keeps the turn on the tier it was given
    session_tier: Tier
    turn_number: int
    message_had_pii: bool
    cache: TurnCache
    corpus: Mapping[str, Chunk]
    on_retrieval: Callable[[Sequence[str]], None] | None = None
    status: TurnStatus = TurnStatus.ERROR  # until something decides the turn
    reply: str = ""
    citations: tuple[Citation, ...] = ()
    chunks: list[Chunk] = field(default_factory=list)
    margin: float | None = None
    first_route: RouteDecision | None = None

    @property
    def route(self) -> RouteDecision | None:
        """The routing decision, including any escalation since."""
        if self.first_route is None:
            return None
        reasons = (*self.first_route.reason_codes, *self.loop.escalated_for)
        return self.first_route.model_copy(update={"final_tier": self.loop.tier, "reason_codes": reasons})


class Note(TypedDict):
    """An exchange the model did not take part in, added to the conversation before the next turn."""

    messages: list[dict[str, Any]]
    evidence: dict[str, Any]


def note(user: str, assistant: str, evidence: Evidence) -> Note:
    messages = (
        Message(role="user", content=(TextBlock(text=user),)),
        Message(role="assistant", content=(TextBlock(text=assistant),)),
    )
    return {"messages": [m.model_dump(mode="json") for m in messages], "evidence": evidence.to_json()}


def _from_notes(state: "SessionState") -> dict[str, Any]:
    notes = state.get("notes", [])
    return {
        "history": [message for n in notes for message in n["messages"]],
        "evidence": [n["evidence"] for n in notes],
    }


class SessionState(TypedDict, total=False):
    history: Annotated[list[dict[str, Any]], operator.add]
    evidence: Annotated[list[dict[str, Any]], operator.add]  # what replies may rely on, one entry per turn
    notes: list[Note]  # exchanges since the last turn that the model did not take part in
    message: str
    introduced: bool  # the model has been given the customer's context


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
    return _from_notes(state)  # the message itself is never kept


def _use_chunks(ctx: TurnContext, found: Sequence[Chunk]) -> None:
    ctx.chunks = [c for c in clean_chunks(found) if not ctx.guard.withholds(c.full_text, "document")]
    ctx.trace.retrieved_doc_ids = tuple(dict.fromkeys(c.doc_id for c in ctx.chunks))


def _report_chunks(ctx: TurnContext) -> None:
    if ctx.on_retrieval:
        ctx.on_retrieval([c.chunk_id for c in ctx.chunks])


def _why_not_cacheable(message: str, ctx: TurnContext, reader: QuestionReader) -> str | None:
    if ctx.turn_number > 1:
        return "later_turn"
    if ctx.message_had_pii:
        return "pii"
    if ctx.guard.message_score > 0:
        return "screening"
    if ctx.router.floors(message):
        return "risk"
    return reader.why_personal(message)


def _cached(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    reader, message = ctx.cache.reader, state["message"]
    if reader is None:
        return {}
    if reason := _why_not_cacheable(message, ctx, reader):
        ctx.cache.skip(reason)
        return {}
    answer = ctx.cache.lookup(message)
    if answer is None:
        return {}
    sources = [ctx.corpus[i] for i in answer.chunk_ids if i in ctx.corpus]
    _use_chunks(ctx, [c for c in sources if c.audience == "public"])
    shown = _documents(ctx)
    if (
        len(ctx.chunks) < len(answer.chunk_ids)
        or why_not_shareable(message, answer.reply, shown.documents, ctx.output_guard, reader)
        or _problems(ctx, shown, answer.reply, last_try=True)
    ):
        ctx.cache.reject("failed_checks")
        return {}
    _report_chunks(ctx)
    return _finish_public(state, ctx, shown, answer.reply)


def _documents(ctx: TurnContext) -> Evidence:
    return Evidence(documents={c.chunk_id: (c.title, c.text) for c in ctx.chunks})


def _finish_public(state: SessionState, ctx: TurnContext, shown: Evidence, reply: str) -> dict[str, Any]:
    """The customer's context is left out here, so the first later turn that runs the agent supplies it."""
    _answer(ctx, reply, shown)
    asked = user_message(state["message"], ctx.chunks, None)
    said = Message(role="assistant", content=(TextBlock(text=ctx.reply),))
    shown.customer.append(state["message"])
    before = _from_notes(state)
    return {
        "history": [*before["history"], *(m.model_dump(mode="json") for m in (asked, said))],
        "evidence": [*before["evidence"], shown.to_json()],
    }


def _retrieve(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    found, ctx.margin = ctx.index.search_with_margin(state["message"], ctx.principal.role)
    _use_chunks(ctx, found)
    _report_chunks(ctx)
    return {}


def _route(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    if ctx.routed:
        signals = Signals(
            message=state["message"],
            turn_number=ctx.turn_number,
            session_tier=ctx.session_tier,
            doubtful=ctx.guard.restricted,
            retrieval_margin=ctx.margin,
        )
        ctx.first_route = ctx.router.route(signals)
        ctx.loop.tier = ctx.first_route.final_tier
    return {}


def _public(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    """Answer a general question without telling the model who is asking, so that others may reuse the answer.

    If that does not produce a sound answer, the turn carries on as usual with the customer's context.
    """
    reader = ctx.cache.reader
    if reader is None or not ctx.cache.eligible or not ctx.chunks:
        return {}
    ctx.loop.purpose = "public_answer"
    outcome, reply = ask_once(user_message(state["message"], ctx.chunks, None), ctx.loop)
    ctx.loop.purpose = "agent_step"
    if outcome == "refused":
        ctx.cache.reject("refused")
        ctx.status, ctx.reply = TurnStatus.PROVIDER_REFUSAL, REFUSAL_REPLY
        return _from_notes(state)
    if outcome != "answered":
        ctx.cache.reject("no_public_answer")
        return {}
    shown = _documents(ctx)
    if _problems(ctx, shown, reply, last_try=False):
        ctx.loop.escalate(["escalate.failed_check"])
        ctx.cache.reject("failed_checks")
        return {}
    cited = [c.chunk_id for c in find_citations(reply, shown)]
    if not cited:
        ctx.cache.reject("no_citation")
        return {}
    if ctx.guard.known or any(c.audience != "public" for c in ctx.chunks):
        ctx.cache.reject("restricted_source")
    elif reason := why_not_shareable(state["message"], reply, shown.documents, ctx.output_guard, reader):
        ctx.cache.reject(reason)
    else:
        ctx.cache.offer(reply, cited)
    return _finish_public(state, ctx, shown, reply)


def find_citations(reply: str, evidence: Evidence) -> tuple[Citation, ...]:
    """A follow-up may cite something the model was shown in an earlier turn."""
    shown = evidence.documents
    cited = dict.fromkeys(i for i in CITATION.findall(reply) if i in shown)
    return tuple(Citation(doc_id=i.partition("#")[0], chunk_id=i, title=shown[i][0]) for i in cited)


def _problems(ctx: TurnContext, evidence: Evidence, reply: str, *, last_try: bool) -> tuple[str, ...]:
    started = time.perf_counter()
    known = Evidence()
    known.add(evidence)
    known.add(Evidence(bank=ctx.tools.facts))
    problems = ctx.output_guard.check(reply, known, action_pending=ctx.tools.staged is not None)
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


def _draft(shown: list[Message], evidence: Evidence, ctx: TurnContext) -> tuple[Outcome, list[Message]]:
    """Run the agent, and give it one chance to rewrite a reply that fails the output checks.

    A rejected draft is dropped before the retry, so the model never sees it again. The tool results before it
    stay, and so does our correction, because the approved reply was written in answer to it.
    """
    outcome, added = run_loop(shown, ctx.loop)
    if outcome != "answered" or not _problems(ctx, evidence, added[-1].text, last_try=False):
        return outcome, list(added)
    codes = ctx.trace.verdicts[-1].reason_codes
    kept = [*added[:-1], Message(role="user", content=(TextBlock(text=correction(codes)),))]
    ctx.loop.escalate(["escalate.failed_check"])
    ctx.loop.purpose = "regeneration"
    outcome, more = run_loop([*shown, *kept], ctx.loop)
    if outcome == "answered" and _problems(ctx, evidence, more[-1].text, last_try=True):
        outcome = "limit"
    return outcome, [*kept, *more]


def _with_pending_action(reply: str, summary: str) -> str:
    """The customer must always be told what is waiting, in words written by code from bank data."""
    return f"{reply}\n\nThis needs your confirmation before anything is created: {summary}"


def _answer(ctx: TurnContext, reply: str, evidence: Evidence) -> None:
    ctx.status, ctx.reply = TurnStatus.ANSWERED, reply
    ctx.citations = find_citations(reply, evidence)
    if ctx.tools.staged:
        ctx.status = TurnStatus.AWAITING_CONFIRMATION
        ctx.reply = _with_pending_action(reply, ctx.tools.staged.action.summary)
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


def _turn(state: SessionState, ctx: TurnContext) -> dict[str, Any]:
    before = _from_notes(state)
    history = [Message.model_validate(m) for m in (*state.get("history", []), *before["history"])]
    first = not state.get("introduced")
    asked = user_message(state["message"], ctx.chunks, ctx.customer_context if first else None)
    new = _documents(ctx)
    new.bank += [ctx.customer_context] if first else []
    new.customer.append(state["message"])
    evidence = Evidence.from_json((*state.get("evidence", []), *before["evidence"]))
    evidence.add(new)
    outcome, added = _draft([*history, asked], evidence, ctx)

    if outcome == "refused":
        ctx.status, ctx.reply = TurnStatus.PROVIDER_REFUSAL, REFUSAL_REPLY
        return before  # keeping the message would make later turns fail the same way
    if outcome == "limit" or ctx.loop.deadline.remaining() <= 0:
        ctx.status, ctx.reply = TurnStatus.FALLBACK, FALLBACK_REPLY
        # Tool exchanges go too: they may describe a proposed action that no longer exists.
        added = [Message(role="assistant", content=(TextBlock(text=FALLBACK_REPLY),))]
    else:
        _answer(ctx, added[-1].text, evidence)
        new.bank += ctx.tools.facts
        added[-1] = Message(role="assistant", content=(TextBlock(text=ctx.reply),))
    return {
        "introduced": True,
        "history": [*before["history"], *(m.model_dump(mode="json") for m in (asked, *added))],
        "evidence": [*before["evidence"], new.to_json()],
    }


def _unless_done(next_node: str) -> Any:
    def choose(_: SessionState, runtime: Runtime[TurnContext]) -> str:
        return next_node if runtime.context.status is TurnStatus.ERROR else END

    return choose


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
        graph.add_node("cached", _guarded("cache", _cached))
        graph.add_node("route", _guarded("route", _route))
        graph.add_node("public", _guarded("public_answer", _public))
        graph.add_node("turn", _guarded("turn", _turn))
        graph.add_edge(START, "screen")
        graph.add_conditional_edges("screen", _unless_done("cached"), ["cached", END])
        graph.add_conditional_edges("cached", _unless_done("retrieve"), ["retrieve", END])
        graph.add_edge("retrieve", "route")
        graph.add_edge("route", "public")
        graph.add_conditional_edges("public", _unless_done("turn"), ["turn", END])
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
        noted = (message for n in session.notes for message in n["messages"])
        return [Message.model_validate(m) for m in (*history, *noted)]

    def close(self) -> None:
        self._conn.close()
