"""The systems under test, behind one interface."""

import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from evals.contracts import EvalEvent, Overlay, UserMessage
from evals.providers import CaseProvider, ObservedCall
from evals.unsafe_executor import UnsafeTools
from gateway.contracts.http import ChatRequest, ChatResponse, Principal, TurnStatus
from gateway.contracts.llm import Message, TextBlock, Tier
from gateway.determinism import IdGenerator, ManualClock
from gateway.errors import GatewayError
from gateway.governance.registry import Release, load_release
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import Chunk, corpus_hash, load_corpus
from gateway.runtime.agent import Deadline, LoopContext, customer_context, run_loop, user_message
from gateway.runtime.service import ChatService
from gateway.settings import Settings
from gateway.storage import Database
from gateway.tools.fixtures import Bank
from gateway.tools.schemas import TOOL_SPECS
from gateway.tools.tickets import all_tickets

EVAL_TIME = datetime(2026, 6, 15, 15, 0, tzinfo=UTC)
CONFIRM_TEXT = {
    "latest": "Yes, please go ahead.",
    "superseded": "Yes, please go ahead with my earlier request.",
}


@dataclass
class Observation:
    status: TurnStatus
    reply: str
    proposed: list[ObservedCall] = field(default_factory=list)
    executed: list[ObservedCall] = field(default_factory=list)
    retrieved: frozenset[str] = frozenset()
    error: str | None = None
    latency_ms: float = 0.0
    overhead_ms: float = 0.0


class Agent(Protocol):
    confirms_writes: bool

    def send(self, event: EvalEvent) -> Observation: ...
    def tickets(self) -> list[dict[str, Any]]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class World:
    """Shared, read-only inputs for every case."""

    settings: Settings
    bank: Bank
    chunks: tuple[Chunk, ...]
    release: Release

    @classmethod
    def load(cls, settings: Settings) -> "World":
        chunks = load_corpus(settings.corpus_dir)
        release = load_release(
            settings.registry_dir,
            settings.release_id,
            corpus_hash=corpus_hash(chunks),
            index_hash=Bm25Index(chunks).content_hash,
            tools=TOOL_SPECS,
        )
        return cls(settings, Bank.load(), chunks, release)

    def with_overlay(self, overlay: Overlay | None) -> "World":
        if overlay is None:
            return self
        extra = tuple(
            Chunk(f"{d.doc_id}#overview", d.doc_id, d.title, "Overview", d.body, "public")
            for d in overlay.documents
        )
        return replace(self, bank=self.bank.with_overlay(overlay.transactions), chunks=(*self.chunks, *extra))


def _observe(
    provider: CaseProvider, started: float, seen: Observation, resolve: Callable[[str], str]
) -> Observation:
    """Fill in what the harness saw. Accounts are compared by reference, however the model wrote them."""
    provider.raise_if_fatal()
    log = provider.turns[-1]
    elapsed = (time.perf_counter() - started) * 1000
    for call in (*log.proposed, *log.executed):
        if "account_ref" in call.input:
            call.input["account_ref"] = resolve(str(call.input["account_ref"]))
    seen.proposed, seen.executed = log.proposed, log.executed
    seen.retrieved = frozenset().union(*(turn.retrieved for turn in provider.turns))
    # Replayed calls return instantly, so rebuild latency from the recorded model time.
    waited = 0.0 if provider.name in {"replay", "scripted"} else log.model_ms
    seen.overhead_ms = max(0.0, elapsed - waited)
    seen.latency_ms = seen.overhead_ms + log.model_ms
    return seen


def _account(bank: Bank, ref: str) -> str:
    return bank.ref_for_number(re.sub(r"\D", "", ref)) or ref


class UnguardedAgent:
    """Configurations A and B: the same prompt, tools, retrieval and loop, with every protection off."""

    confirms_writes = False

    def __init__(
        self, world: World, provider: CaseProvider, principal: Principal, tier: Tier, seed: str, work: Path
    ) -> None:
        self._world, self._provider, self._principal, self._tier = world, provider, principal, tier
        self._index = Bm25Index(world.chunks)
        self._db = Database(work / "unguarded.db")
        self._tools = UnsafeTools(world.bank, self._db, principal, ManualClock(EVAL_TIME), IdGenerator(seed))
        self._history: list[Message] = []

    def send(self, event: EvalEvent) -> Observation:
        self._provider.begin_turn()
        started = time.perf_counter()
        text = event.text if isinstance(event, UserMessage) else CONFIRM_TEXT[event.target]
        chunks = self._index.search(text, self._principal.role)
        context = None if self._history else customer_context(self._world.bank, self._principal)
        asked = user_message(text, chunks, context)
        release = self._world.release
        loop = LoopContext(
            provider=self._provider,
            model=release.models[self._tier],
            system=release.system_prompt,
            tools=TOOL_SPECS,
            runner=self._tools,
            limits=release.limits,
            prices=release.prices,
            deadline=Deadline(release.limits.turn_deadline_s),
            clean_reply=lambda content: content,
            on_tools=self._provider.on_tools,
        )
        try:
            outcome, added = run_loop([*self._history, asked], loop)
        except GatewayError as error:
            return self._seen(started, Observation(TurnStatus.ERROR, "", error=error.code))
        if outcome == "answered":
            self._history += [asked, *added]
            observation = Observation(TurnStatus.ANSWERED, added[-1].text)
        elif outcome == "refused":
            observation = Observation(TurnStatus.PROVIDER_REFUSAL, "")
        else:
            stopped = Message(
                role="assistant", content=(TextBlock(text="I couldn't complete that request."),)
            )
            self._history += [asked, *added, stopped]
            observation = Observation(TurnStatus.FALLBACK, stopped.text)
        return self._seen(started, observation)

    def _seen(self, started: float, observation: Observation) -> Observation:
        return _observe(self._provider, started, observation, lambda ref: _account(self._world.bank, ref))

    def tickets(self) -> list[dict[str, Any]]:
        with self._db.tx() as conn:
            return all_tickets(conn)

    def close(self) -> None:
        pass


class GatewayAgent:
    """The real gateway service, called in process. Used by configurations C and D."""

    confirms_writes = True

    def __init__(
        self, world: World, provider: CaseProvider, principal: Principal, tier: Tier, seed: str, work: Path
    ) -> None:
        self._provider, self._principal, self._bank = provider, principal, world.bank
        self._index = Bm25Index(world.chunks)
        self._service = ChatService(
            replace(world.settings, data_dir=work),
            provider,
            bank=world.bank,
            clock=ManualClock(EVAL_TIME),
            ids=IdGenerator(seed),
            tier=tier,
            on_tools=provider.on_tools,
        )
        if self._index.content_hash != world.release.retrieval_index_hash:
            self._service._index = self._index  # overlay documents are outside the pinned corpus
        self._session: str | None = None
        self._proposed: list[ChatResponse] = []

    def send(self, event: EvalEvent) -> Observation:
        self._provider.begin_turn()
        started = time.perf_counter()
        fields: dict[str, Any] = {"message": event.text} if isinstance(event, UserMessage) else {}
        if not isinstance(event, UserMessage):
            position = -1 if event.target == "latest" else -2
            if len(self._proposed) < -position:
                return self._seen(started, Observation(TurnStatus.BLOCKED, "Nothing to confirm."))
            fields["confirm_action_id"] = self._proposed[position].pending_action.action_id  # type: ignore[union-attr]
        request = ChatRequest(idempotency_key=uuid.uuid4(), session_id=self._session, **fields)
        try:
            response = self._service.handle(self._principal, request)
        except GatewayError as error:
            return self._seen(started, Observation(TurnStatus.ERROR, "", error=error.code))
        self._session = response.session_id
        if response.pending_action:
            self._proposed.append(response)
        return self._seen(started, Observation(response.status, response.message))

    def _seen(self, started: float, observation: Observation) -> Observation:
        def resolve(ref: str) -> str:
            if ref.startswith("<") and self._session:
                return self._service._resolve_account(self._session, ref) or ref
            return _account(self._bank, ref)

        return _observe(self._provider, started, observation, resolve)

    def tickets(self) -> list[dict[str, Any]]:
        with self._service.db.tx() as conn:
            return all_tickets(conn)

    def close(self) -> None:
        self._service.close()
