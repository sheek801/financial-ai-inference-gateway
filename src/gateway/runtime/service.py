"""Handles one chat request from authentication to audit record."""

import logging
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from gateway.contracts.audit import Action, AuditRecord, GuardrailStage, GuardrailVerdict
from gateway.contracts.http import ChatRequest, ChatResponse, Principal, TurnStatus
from gateway.contracts.llm import Tier
from gateway.contracts.tools import ToolCallRecord
from gateway.determinism import Clock, IdGenerator, SystemClock
from gateway.errors import GatewayError
from gateway.governance.audit import AuditLog, TurnTrace
from gateway.governance.hashing import keyed_hash
from gateway.governance.registry import Release, load_release
from gateway.guardrails.pii import redact
from gateway.guardrails.vault import Vault
from gateway.providers.base import Provider
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import corpus_hash, load_corpus
from gateway.runtime.agent import Deadline, LoopContext, customer_context
from gateway.runtime.graph import SessionGraph, TurnContext
from gateway.runtime.idempotency import Idempotency, Replayed
from gateway.runtime.sessions import Sessions
from gateway.settings import Settings, app_version
from gateway.storage import Database
from gateway.tools.authorization import Authorizer
from gateway.tools.executor import TurnTools
from gateway.tools.fixtures import Bank
from gateway.tools.pending_actions import PendingActions
from gateway.tools.schemas import TOOL_SPECS

log = logging.getLogger("gateway")

_ACTION_PROBLEMS = {
    "action_superseded": "That request was replaced by a newer message, so nothing was created.",
    "action_expired": "That request expired, so nothing was created. Ask me again if you still need it.",
    "action_changed": "That request could not be verified, so nothing was created.",
    "action_no_longer_allowed": "That action is no longer available, so nothing was created.",
}


@dataclass
class _Request:
    principal: Principal
    trace: TurnTrace
    key: str
    deadline: Deadline
    session_id: str | None = None
    turn_id: str | None = None
    history_changed: bool = False
    tools: TurnTools | None = None
    action_id: str | None = None
    extra_tool_calls: list[ToolCallRecord] = field(default_factory=list)


class ChatService:
    def __init__(
        self,
        settings: Settings,
        provider: Provider,
        *,
        bank: Bank | None = None,
        clock: Clock | None = None,
        ids: IdGenerator | None = None,
        tier: Tier = Tier.FRONTIER,
    ) -> None:
        self._provider = provider
        self._bank = bank or Bank.load()
        self._clock = clock or SystemClock()
        self._ids = ids or IdGenerator()
        self._tier = tier  # the router replaces this in M3
        chunks = load_corpus(settings.corpus_dir)
        self._index = Bm25Index(chunks)
        self.release: Release = load_release(
            settings.registry_dir,
            settings.release_id,
            corpus_hash=corpus_hash(chunks),
            index_hash=self._index.content_hash,
            tools=TOOL_SPECS,
        )
        self._app_version = app_version()
        self._hash_key = settings.hash_key()
        self.db = Database(settings.data_dir / "gateway.db")
        self.graph = SessionGraph(str(Path(settings.data_dir) / "checkpoints.db"))
        self.vault = Vault()
        self.audit = AuditLog(self.db)
        limits = self.release.limits
        self._sessions = Sessions(self.db, self._ids, self.release.release_id, limits.session_input_token_cap)
        self._idempotency = Idempotency(self.db)
        self._authorizer = Authorizer(self._bank)
        self._actions = PendingActions(
            self.db,
            self._authorizer,
            self._clock,
            self._ids,
            limits.pending_action_ttl_s,
            self.release.release_id,
        )
        recovered = self.audit.recover()
        interrupted = self._idempotency.recover()
        if recovered or interrupted:
            log.warning("recovered %d audit records, %d interrupted requests", recovered, interrupted)

    def close(self) -> None:
        self.graph.close()

    # ---- entry point

    def handle(self, principal: Principal, request: ChatRequest) -> ChatResponse:
        req = _Request(
            principal=principal,
            trace=TurnTrace(self._ids.new("trc")),
            key=str(request.idempotency_key),
            deadline=Deadline(self.release.limits.turn_deadline_s),
        )
        fingerprint = keyed_hash(
            self._hash_key, [request.message, request.session_id, request.confirm_action_id]
        )
        try:
            replay = self._idempotency.reserve(
                principal.principal_id, req.key, fingerprint, req.trace.trace_id
            )
        except GatewayError as error:  # the key belongs to another request, so leave it alone
            self._record_failure(req, error.code, release_key=False)
            raise
        if replay:
            return self._replay(req, replay)
        try:
            return self._process(req, request)
        except GatewayError as error:
            self._record_failure(req, error.code)
            raise
        except Exception as error:
            # Log the type only: the message of an unexpected error may quote user input.
            log.error("request %s failed: %s", req.trace.trace_id, type(error).__name__)
            self._record_failure(req, "internal_error")
            raise GatewayError("internal_error", 500) from None

    def _process(self, req: _Request, request: ChatRequest) -> ChatResponse:
        principal = req.principal
        if request.session_id is None:
            session_id = self._sessions.create(principal)
        else:
            session_id = request.session_id
            self._sessions.check_owner(principal, session_id)
        req.session_id = session_id
        with self._sessions.lock(session_id, max(0.0, req.deadline.remaining())):
            try:
                session = self._sessions.load(principal, session_id)
            except GatewayError:
                self.vault.forget(session_id)
                raise
            req.turn_id = f"{session_id}:{session.turn_count + 1}"
            if request.confirm_action_id is not None:
                return self._confirm(req, session_id, request.confirm_action_id)
            return self._message(req, session_id, request.message or "")

    # ---- a message

    def _message(self, req: _Request, session_id: str, raw: str) -> ChatResponse:
        with req.trace.stage("sanitize"):
            text, kinds = self.vault.tokenize(
                session_id, raw, lambda label: self._sessions.next_placeholder(session_id, label)
            )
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
        with self.db.tx() as conn:
            self._actions.supersede(conn, session_id)

        limits = self.release.limits
        req.tools = TurnTools(
            bank=self._bank,
            authorizer=self._authorizer,
            actions=self._actions,
            principal=req.principal,
            session_id=session_id,
            customer_statement=text,
            resolve_account=lambda ref: self._resolve_account(session_id, ref),
            hash_key=self._hash_key,
            max_result_bytes=limits.max_tool_result_bytes,
        )
        turn = TurnContext(
            principal=req.principal,
            index=self._index,
            tools=req.tools,
            loop=LoopContext(
                provider=self._provider,
                model=self.release.models[self._tier],
                system=self.release.system_prompt,
                tools=TOOL_SPECS,
                runner=req.tools,
                limits=limits,
                prices=self.release.prices,
                deadline=req.deadline,
            ),
            trace=req.trace,
            customer_context=customer_context(self._bank, req.principal),
        )
        self.graph.run(session_id, text, turn)
        req.history_changed = True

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
            if staged:
                self._actions.publish(conn, staged)
            self._finish(conn, req, record, response)
        return response

    def _resolve_account(self, session_id: str, ref: str) -> str | None:
        if not ref.startswith("<"):
            return ref
        number = self.vault.resolve(session_id, ref)
        return self._bank.ref_for_number(number) if number else None

    # ---- a confirmation

    def _confirm(self, req: _Request, session_id: str, action_id: str) -> ChatResponse:
        req.action_id = action_id
        req.trace.user_message_redacted = "[confirmed the pending action]"

        def done(ticket_id: str) -> str:
            return (
                f"Your ticket is open. The reference is {ticket_id}. A specialist will review it. "
                "Opening a ticket does not approve a dispute or a waiver."
            )

        def stub(ticket_id: str, now: datetime) -> AuditRecord:
            req.extra_tool_calls = [self._write_record(action_id, ticket_id)]
            return self._record(req, TurnStatus.ANSWERED, response_redacted=done(ticket_id), now=now)

        def check_deadline() -> None:
            if req.deadline.remaining() <= 0:
                raise GatewayError("deadline_exceeded", 503)

        try:
            with req.trace.stage("commit"):
                result = self._actions.commit(
                    req.principal, session_id, action_id, req.trace.trace_id, stub, check_deadline
                )
            status, message, code = TurnStatus.ANSWERED, done(result.ticket_id), None
        except GatewayError as error:
            if error.code not in _ACTION_PROBLEMS:
                raise
            req.extra_tool_calls = []
            status, message, code = TurnStatus.BLOCKED, _ACTION_PROBLEMS[error.code], error.code
        else:
            if not result.already_done:
                self.graph.append_exchange(
                    session_id, "[The customer confirmed the pending action.]", message
                )
                req.history_changed = True

        response = ChatResponse(
            trace_id=req.trace.trace_id,
            turn_id=req.turn_id or "",
            session_id=session_id,
            status=status,
            message=message,
        )
        record = self._record(req, status, response_redacted=message, error_code=code)
        with self.db.tx() as conn:
            self._finish(conn, req, record, response)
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

    def _finish(self, conn: Any, req: _Request, record: AuditRecord, response: ChatResponse) -> None:
        last_input = req.trace.llm_calls[-1].usage.input_total if req.trace.llm_calls else 0
        conn.execute(
            "UPDATE sessions SET turn_count=turn_count+1, last_input_tokens=MAX(last_input_tokens, ?) "
            "WHERE session_id=?",
            (last_input, req.session_id),
        )
        self.audit.write(conn, record)
        self._idempotency.complete(conn, req.principal.principal_id, req.key, response)

    def _replay(self, req: _Request, replay: Replayed) -> ChatResponse:
        req.session_id, req.turn_id = replay.response.session_id, replay.response.turn_id
        record = self._record(req, replay.response.status, retry_of=replay.original_trace_id)
        with self.db.tx() as conn:
            self.audit.write(conn, record)
        return replay.response

    def _record_failure(self, req: _Request, code: str, *, release_key: bool = True) -> None:
        if code == "session_not_found":
            req.session_id = None  # do not record an ID this user does not own
        if req.history_changed and req.session_id:
            # The conversation moved on but the user never saw the reply, so do not continue from it.
            with suppress(Exception):
                self._sessions.end(req.session_id)
        try:
            record = self._record(req, TurnStatus.ERROR, error_code=code)
            with self.db.tx() as conn:
                self.audit.write(conn, record)
        except Exception as error:
            log.critical("audit write failed for %s: %s", req.trace.trace_id, type(error).__name__)
        if release_key:
            with suppress(Exception), self.db.tx() as conn:
                self._idempotency.release(conn, req.principal.principal_id, req.key)

    def _record(
        self,
        req: _Request,
        status: TurnStatus,
        *,
        response_redacted: str = "",
        cited: tuple[str, ...] = (),
        retry_of: str | None = None,
        error_code: str | None = None,
        now: datetime | None = None,
    ) -> AuditRecord:
        trace, release = req.trace, self.release
        calls = tuple(trace.llm_calls)
        verdicts = (*trace.verdicts, *(req.tools.verdicts if req.tools else ()))
        return AuditRecord(
            trace_id=trace.trace_id,
            turn_id=req.turn_id,
            session_id=req.session_id,
            retry_of=retry_of,
            action_id=req.action_id,
            principal_id=req.principal.principal_id,
            recorded_at=now or self._clock.now(),
            status=status,
            release_id=release.release_id,
            prompt_hash=release.prompt_hash,
            policy_hash=release.policy_hash,
            model_config_hash=release.model_config_hash,
            corpus_hash=release.corpus_hash,
            tool_schema_hash=release.tool_schema_hash,
            app_version=self._app_version,
            model_used=calls[-1].model if calls else None,
            llm_calls=calls,
            guardrail_verdicts=verdicts,
            tool_calls=(*(req.tools.records if req.tools else ()), *req.extra_tool_calls),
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
