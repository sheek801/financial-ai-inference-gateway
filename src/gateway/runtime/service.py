"""Handles one chat request from authentication to audit record."""

import json
import logging
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from gateway.cache.question import QuestionReader
from gateway.cache.semantic import SemanticCache, namespace
from gateway.cache.turn import TurnCache
from gateway.contracts.audit import Action, AuditRecord, CacheDecision, GuardrailStage, GuardrailVerdict
from gateway.contracts.http import ChatRequest, ChatResponse, Principal, TurnStatus
from gateway.contracts.llm import Message, Tier
from gateway.contracts.tools import ToolCallRecord
from gateway.determinism import Clock, IdGenerator, SystemClock
from gateway.errors import GatewayError
from gateway.governance.audit import AuditLog, TurnTrace
from gateway.governance.hashing import keyed_hash
from gateway.governance.registry import Release
from gateway.guardrails.output import Evidence
from gateway.guardrails.pii import redact
from gateway.guardrails.turn import TurnGuard
from gateway.guardrails.vault import Vault
from gateway.providers.base import Provider
from gateway.routing.router import Router
from gateway.runtime.agent import (
    Deadline,
    Engine,
    Escalation,
    LoopContext,
    ToolObserver,
    customer_context,
)
from gateway.runtime.core import Core
from gateway.runtime.graph import SessionGraph, TurnContext, note
from gateway.runtime.idempotency import Claim, Idempotency, Replayed
from gateway.runtime.sanitize import ReplySanitizer
from gateway.runtime.sessions import Session, Sessions
from gateway.settings import Settings, app_version
from gateway.storage import Database, DataDirLock
from gateway.tools.authorization import Authorizer, permissions_hash
from gateway.tools.executor import TurnTools
from gateway.tools.fixtures import Bank
from gateway.tools.pending_actions import PendingActions
from gateway.tools.schemas import TOOL_SPECS

log = logging.getLogger("gateway")

_IDLE_S = 3600  # after this, account numbers and other values typed in a session are dropped from memory
_ACTION_PROBLEMS = {
    "action_superseded": "That request was replaced by a newer message, so nothing was created.",
    "action_expired": "That request expired, so nothing was created. Ask me again if you still need it.",
    "action_changed": "That request could not be verified, so nothing was created.",
    "action_no_longer_allowed": "That action is no longer available, so nothing was created.",
}


@dataclass
class _Request:
    principal_id: str
    trace: TurnTrace
    deadline: Deadline
    session_id: str | None = None  # set once ownership is proven
    turn_id: str | None = None
    action_id: str | None = None  # set once the action is found
    tools: TurnTools | None = None
    guard: TurnGuard | None = None
    turn: TurnContext | None = None


class ChatService:
    def __init__(
        self,
        settings: Settings,
        provider: Provider | Mapping[Tier, Provider],
        *,
        bank: Bank | None = None,
        clock: Clock | None = None,
        ids: IdGenerator | None = None,
        tier: Tier | None = None,
        use_cache: bool = True,
        core: Core | None = None,
        on_tools: ToolObserver | None = None,
        on_retrieval: Callable[[Sequence[str]], None] | None = None,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        """`tier` fixes the model for every turn. Left out, the router chooses."""
        self._lock = DataDirLock(settings.data_dir)
        self._on_retrieval = on_retrieval
        self._timer = timer
        self._on_tools = on_tools
        self._bank = bank or Bank.load()
        self._clock = clock or SystemClock()
        self._ids = ids or IdGenerator()
        self._tier = tier
        self._core = core or Core.load(settings)
        self.release: Release = self._core.release
        providers = provider if isinstance(provider, Mapping) else dict.fromkeys(Tier, provider)
        self._engines = {t: Engine(providers[t], self.release.models[t]) for t in Tier}
        self._router = Router(self.release.routing)
        self._corpus = {c.chunk_id: c for c in self._core.chunks}
        self._app_version = app_version()
        self._hash_key = settings.hash_key()
        self.db = Database(settings.data_dir / "gateway.db")
        self.graph = SessionGraph(str(Path(settings.data_dir) / "checkpoints.db"))
        self.vault = Vault()
        self.audit = AuditLog(self.db)
        embedder, key = self._core.embedder, self._hash_key
        self._cache = SemanticCache(
            self.release.cache,
            lambda text: embedder.embed([text])[0],
            self._clock,
            QuestionReader(self.release.cache, lambda word: keyed_hash(key, word)),
        )
        self._use_cache = use_cache
        limits = self.release.limits
        self._sessions = Sessions(
            self.db, self._ids, self._clock, self.release.release_id, limits.session_input_token_cap
        )
        self._idempotency = Idempotency(self.db)
        self._authorizer = Authorizer(self._bank)
        self._actions = PendingActions(
            self._authorizer,
            self._clock,
            self._ids,
            limits.pending_action_ttl_s,
            self.release.release_id,
            self._hash_key,
        )
        self._recover()

    def _recover(self) -> None:
        """Requests a crash cut off changed nothing, but each still needs its audit record."""
        with self.db.tx() as conn:
            interrupted = self._idempotency.take_interrupted(conn)
            for principal_id, trace_id in interrupted:
                req = _Request(principal_id, TurnTrace(trace_id), Deadline(0))
                self.audit.write(conn, self._record(req, TurnStatus.ERROR, error_code="interrupted"))
        if interrupted:
            log.warning("found %d interrupted requests", len(interrupted))

    def close(self) -> None:
        self.graph.close()
        self._lock.release()

    # ---- entry point

    def handle(self, principal: Principal, request: ChatRequest) -> ChatResponse:
        req = self._new_request(principal)
        permissions = permissions_hash(principal)
        claim = Claim(
            principal_id=principal.principal_id,
            key=keyed_hash(self._hash_key, str(request.idempotency_key)),
            fingerprint=keyed_hash(
                self._hash_key, [request.message, request.session_id, request.confirm_action_id]
            ),
            permissions_hash=permissions,
            release_id=self.release.release_id,
            trace_id=req.trace.trace_id,
        )
        claimed = False
        try:
            replay = self._idempotency.reserve(claim)
            if replay:
                return self._replay(req, replay)
            claimed = True
            return self._process(req, principal, claim, request)
        except GatewayError as error:
            self._record_failure(req, error.code, claim if claimed else None)
            raise
        except Exception as error:
            # Log the type only: the message of an unexpected error may quote user input.
            log.error("request %s failed: %s", req.trace.trace_id, type(error).__name__)
            self._record_failure(req, "internal_error", claim if claimed else None)
            raise GatewayError("internal_error", 500) from None

    def audit_rejection(self, principal: Principal, code: str) -> None:
        """For authenticated requests that were turned away before they reached `handle`."""
        self._record_failure(self._new_request(principal), code, None)

    def history(self, principal: Principal, session_id: str) -> list[Message]:
        return self.graph.history(self._sessions.load(principal, session_id, calls_model=False))

    def _new_request(self, principal: Principal) -> _Request:
        return _Request(
            principal_id=principal.principal_id,
            trace=TurnTrace(self._ids.new("trc")),
            deadline=Deadline(self.release.limits.turn_deadline_s, self._timer),
        )

    def _process(
        self, req: _Request, principal: Principal, claim: Claim, request: ChatRequest
    ) -> ChatResponse:
        if request.session_id is None:
            session_id = self._sessions.create(principal)
        else:
            session_id = request.session_id
            self._sessions.check_owner(principal, session_id)
        req.session_id = session_id
        self._sessions.free_idle(self._clock.now(), _IDLE_S, self.vault.forget)
        with self._sessions.lock(session_id, max(0.0, req.deadline.remaining())):
            confirming = request.confirm_action_id is not None
            try:
                session = self._sessions.load(principal, session_id, calls_model=not confirming)
            except GatewayError:
                self.vault.forget(session_id)
                raise
            req.turn_id = f"{session_id}:{session.turn_count + 1}"
            if request.confirm_action_id is not None:
                return self._confirm(req, principal, claim, session, request.confirm_action_id)
            known = self.vault.known(session_id)
            try:
                return self._message(req, principal, claim, session, request.message or "")
            except BaseException:
                self.vault.keep_only(session_id, known)
                raise

    # ---- a message

    def _message(
        self, req: _Request, principal: Principal, claim: Claim, session: Session, raw: str
    ) -> ChatResponse:
        session_id = session.session_id
        with req.trace.stage("sanitize"):
            text, kinds = self.vault.tokenize(
                session_id, raw, lambda label: self._sessions.next_placeholder(session_id, label)
            )
        if not text.strip():
            raise GatewayError("empty_message", 422)
        req.trace.user_message_redacted = text
        req.trace.verdicts.append(
            GuardrailVerdict(
                guardrail="pii",
                stage=GuardrailStage.INPUT,
                action=Action.REDACT if kinds else Action.ALLOW,
                reason_codes=tuple(k.value for k in kinds),
                latency_ms=req.trace.latency_ms["sanitize"],
            )
        )
        guard = TurnGuard(
            self._core.screener, lambda text: keyed_hash(self._hash_key, text), session.withheld
        )
        req.guard = guard
        limits = self.release.limits
        req.tools = TurnTools(
            bank=self._bank,
            authorizer=self._authorizer,
            actions=self._actions,
            principal=principal,
            session_id=session_id,
            customer_statement=text,
            resolve_account=lambda ref: self._resolve_account(session_id, ref),
            hash_key=self._hash_key,
            max_result_bytes=limits.max_tool_result_bytes,
            guard=guard,
        )
        sanitizer = ReplySanitizer(self._ids)
        tools = req.tools

        def risks() -> list[str]:
            found = []
            if self._router.is_large(Decimal(tools.largest_debit_cents) / 100):
                found.append("risk.large_amount")
            if guard.restricted:
                found.append("risk.doubtful_text")
            if tools.denials >= self.release.routing.escalate_after_denied_tools:
                found.append("escalate.denied_tools")
            return found

        escalation = Escalation(self.release.routing.escalate_after_calls, risks)
        turn = req.turn = TurnContext(
            principal=principal,
            index=self._core.index,
            guard=guard,
            output_guard=self._core.output_guard,
            tools=req.tools,
            loop=LoopContext(
                engines=self._engines,
                tier=self._tier or Tier.FRONTIER,
                system=self.release.system_prompt,
                tools=TOOL_SPECS,
                runner=req.tools,
                limits=limits,
                prices=self.release.prices,
                deadline=req.deadline,
                clean_reply=sanitizer,
                on_tools=self._on_tools,
                escalation=escalation if self._tier is None else None,
                calls=req.trace.llm_calls,
            ),
            trace=req.trace,
            customer_context=customer_context(self._bank, principal),
            sanitizer=sanitizer,
            router=self._router,
            routed=self._tier is None,
            session_tier=session.tier,
            turn_number=session.turn_count + 1,
            message_had_pii=bool(kinds),
            cache=TurnCache(self.db, self._cache if self._use_cache else None, self._namespace(principal)),
            corpus=self._corpus,
            on_retrieval=self._on_retrieval,
        )
        checkpoint_id = self.graph.run(session, text, turn)

        staged = req.tools.staged if turn.status is TurnStatus.AWAITING_CONFIRMATION else None
        response = ChatResponse(
            trace_id=req.trace.trace_id,
            turn_id=req.turn_id or "",
            session_id=session_id,
            status=turn.status,
            message=self.vault.render(session_id, turn.reply),
            citations=turn.citations,
            pending_action=staged.action if staged else None,
        )
        record = self._record(
            req,
            turn.status,
            response_redacted=turn.reply,
            cited=tuple({c.doc_id: None for c in turn.citations}),
        )
        with self.db.tx() as conn:
            self._actions.supersede(conn, session_id)  # only now: a message that failed replaces nothing
            if staged:
                if req.deadline.remaining() <= 0:
                    raise GatewayError("deadline_exceeded", 503)
                self._actions.publish(conn, staged)
            conn.execute(
                "UPDATE sessions SET checkpoint_id=?, notes='[]', withheld=?, tier=? WHERE session_id=?",
                (
                    checkpoint_id,
                    json.dumps(sorted(guard.known)),
                    turn.route.final_tier if turn.route else session.tier,
                    session_id,
                ),
            )
            turn.cache.commit(conn, req.trace.trace_id)
            self._finish(conn, req, claim, record, response)
        return response

    def _namespace(self, principal: Principal) -> str:
        release, embedder = self.release, self._core.embedder
        return namespace(
            prompt=release.prompt_hash,
            policy=release.policy_hash,
            models=release.model_config_hash,
            corpus=self._core.corpus_hash,
            tools=release.tool_schema_hash,
            index=release.retrieval_index_hash,
            embedder=f"{embedder.model}@{embedder.revision}",
            app=self._app_version,
            role=principal.role.value,
            tier=self._tier or "routed",
        )

    def _resolve_account(self, session_id: str, ref: str) -> str | None:
        if not ref.startswith("<"):
            return ref
        number = self.vault.resolve(session_id, ref)
        return self._bank.ref_for_number(number) if number else None

    # ---- a confirmation

    def _confirm(
        self, req: _Request, principal: Principal, claim: Claim, session: Session, action_id: str
    ) -> ChatResponse:
        """One transaction covers the ticket, its audit record, the stored response and the history note."""
        started = time.perf_counter()
        session_id = session.session_id
        req.trace.user_message_redacted = "[confirmed the pending action]"

        def check_deadline() -> None:
            if req.deadline.remaining() <= 0:
                raise GatewayError("deadline_exceeded", 503)

        with self.db.tx() as conn:
            code, writes = None, ()
            try:
                result = self._actions.commit(conn, principal, session_id, action_id, check_deadline)
            except GatewayError as error:
                if error.code not in _ACTION_PROBLEMS:
                    raise
                status, message, code = TurnStatus.BLOCKED, _ACTION_PROBLEMS[error.code], error.code
            else:
                status = TurnStatus.ANSWERED
                message = (
                    f"Your ticket is open. The reference is {result.ticket_id}. A specialist will review it. "
                    "Opening a ticket does not approve a dispute or a waiver."
                )
                if not result.already_done:
                    writes = (self._write_record(action_id, result.ticket_id),)
                    opened = Evidence(tickets=[result.ticket_id])
                    confirmed = note("[The customer confirmed the pending action.]", message, opened)
                    notes = [*session.notes, confirmed]
                    conn.execute(
                        "UPDATE sessions SET notes=? WHERE session_id=?", (json.dumps(notes), session_id)
                    )
            req.action_id = action_id
            response = ChatResponse(
                trace_id=req.trace.trace_id,
                turn_id=req.turn_id or "",
                session_id=session_id,
                status=status,
                message=message,
            )
            req.trace.latency_ms["commit"] = (time.perf_counter() - started) * 1000
            record = self._record(req, status, response_redacted=message, error_code=code, writes=writes)
            self._finish(conn, req, claim, record, response)
        return response

    def _write_record(self, action_id: str, ticket_id: str) -> ToolCallRecord:
        return ToolCallRecord(
            call_id=action_id,
            tool_name="create_escalation_ticket",
            arguments_redacted={},
            arguments_hmac=keyed_hash(self._hash_key, action_id),
            authorization="allowed",
            executed=True,
            state_changed=True,
            result_ref=ticket_id,
            latency_ms=0.0,
        )

    # ---- finishing

    def _finish(
        self,
        conn: sqlite3.Connection,
        req: _Request,
        claim: Claim,
        record: AuditRecord,
        response: ChatResponse,
    ) -> None:
        last_input = req.trace.llm_calls[-1].usage.input_total if req.trace.llm_calls else 0
        conn.execute(
            "UPDATE sessions SET turn_count=turn_count+1, last_input_tokens=MAX(last_input_tokens, ?) "
            "WHERE session_id=?",
            (last_input, req.session_id),
        )
        self.audit.write(conn, record)
        self._idempotency.complete(conn, claim, response)

    def _replay(self, req: _Request, replay: Replayed) -> ChatResponse:
        req.session_id, req.turn_id = replay.response.session_id, replay.response.turn_id
        record = self._record(req, replay.response.status, retry_of=replay.original_trace_id)
        with self.db.tx() as conn:
            self.audit.write(conn, record)
        return replay.response

    def _record_failure(self, req: _Request, code: str, claim: Claim | None) -> None:
        """Nothing else needs undoing: a failed attempt leaves the session where the last turn left it."""
        try:
            with self.db.tx() as conn:
                self.audit.write(conn, self._record(req, TurnStatus.ERROR, error_code=code))
        except Exception as error:
            log.critical("audit write failed for %s (%s): %s", req.trace.trace_id, code, type(error).__name__)
        if claim:
            with suppress(Exception), self.db.tx() as conn:
                self._idempotency.release(conn, claim)

    def _record(
        self,
        req: _Request,
        status: TurnStatus,
        *,
        response_redacted: str = "",
        cited: tuple[str, ...] = (),
        retry_of: str | None = None,
        error_code: str | None = None,
        writes: tuple[ToolCallRecord, ...] = (),
    ) -> AuditRecord:
        trace, release = req.trace, self.release
        calls = tuple(trace.llm_calls)
        cache = req.turn.cache.decision if req.turn else CacheDecision(outcome="disabled")
        verdicts = (
            *trace.verdicts,
            *(req.guard.verdicts if req.guard else ()),
            *(req.tools.verdicts if req.tools else ()),
        )
        return AuditRecord(
            trace_id=trace.trace_id,
            turn_id=req.turn_id,
            session_id=req.session_id,
            retry_of=retry_of,
            action_id=req.action_id,
            principal_id=req.principal_id,
            recorded_at=self._clock.now(),
            status=status,
            release_id=release.release_id,
            prompt_hash=release.prompt_hash,
            policy_hash=release.policy_hash,
            model_config_hash=release.model_config_hash,
            corpus_hash=release.corpus_hash,
            tool_schema_hash=release.tool_schema_hash,
            app_version=self._app_version,
            model_used=calls[-1].model if calls else None,
            route=req.turn.route if req.turn else None,
            llm_calls=calls,
            cache_hit=cache.outcome == "hit",
            cache=cache,
            guardrail_verdicts=verdicts,
            tool_calls=(*(req.tools.records if req.tools else ()), *writes),
            retrieved_doc_ids=trace.retrieved_doc_ids,
            cited_doc_ids=cited,
            input_tokens=sum(c.usage.input_total for c in calls),
            output_tokens=sum(c.usage.output for c in calls),
            estimated_usd_cost=sum((c.estimated_usd_cost for c in calls), start=type(release.prices).ZERO),
            pricing_id=release.prices.pricing_id,
            latency_ms=trace.latencies(),
            user_message_redacted=trace.user_message_redacted,
            response_redacted=redact(response_redacted)[0],
            error_code=error_code,
        )
