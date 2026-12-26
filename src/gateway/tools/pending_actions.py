"""Proposed writes: staged in memory, published when a turn ends cleanly, executed once on confirmation."""

import hmac
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from gateway.contracts.http import PendingAction, Principal
from gateway.contracts.tools import StoredAction
from gateway.determinism import Clock, IdGenerator
from gateway.errors import GatewayError
from gateway.governance.hashing import canonical_json, keyed_hash, sha256_text
from gateway.tools.authorization import AuthorizedCall, Authorizer, ToolDenied, permissions_hash
from gateway.tools.money import money
from gateway.tools.tickets import insert_ticket


@dataclass(frozen=True)
class Committed:
    ticket_id: str
    already_done: bool


def _summary(call: AuthorizedCall) -> str:
    """Written by code from bank data. Leaves out merchant and memo text, which third parties control."""
    reason = str(call.args.reason_code).replace("_", " ")  # type: ignore[attr-defined]
    summary = f"Open an escalation ticket ({reason}) for your {call.account.label}"
    if call.transaction:
        day = call.transaction.posted_on or call.transaction.initiated_on
        summary += f", about the {money(call.transaction.amount_cents)} transaction on {day.isoformat()}"
        summary += f" ({call.transaction.transaction_id})"
    return summary + "."


def _canonical(call: AuthorizedCall, customer_statement: str, summary: str) -> str:
    """Everything the user is agreeing to, including the bank data the summary was written from."""
    transaction = call.transaction
    return canonical_json(
        {
            "call": call.canonical_arguments(),
            "customer_statement": customer_statement,
            "summary": summary,
            "amount_cents": transaction.amount_cents if transaction else None,
        }
    )


class PendingActions:
    def __init__(
        self,
        authorizer: Authorizer,
        clock: Clock,
        ids: IdGenerator,
        ttl_s: int,
        release_id: str,
        hash_key: bytes,
    ) -> None:
        self._authorizer = authorizer
        self._clock = clock
        self._ids = ids
        self._ttl = timedelta(seconds=ttl_s)
        self._release_id = release_id
        self._hash_key = hash_key

    def _seal(self, stored: StoredAction) -> str:
        """Covers every field. The key is kept outside the database, so an edited row cannot be resealed."""
        return keyed_hash(self._hash_key, stored.model_dump(mode="json", exclude={"seal"}))

    def stage(
        self, principal: Principal, session_id: str, call: AuthorizedCall, customer_statement: str
    ) -> StoredAction:
        summary = _summary(call)
        arguments = _canonical(call, customer_statement, summary)
        stored = StoredAction(
            action=PendingAction(
                action_id=self._ids.new("act"),
                tool_name=call.tool_name,
                summary=summary,
                arguments_hash=sha256_text(arguments),
                expires_at=self._clock.now() + self._ttl,
            ),
            principal_id=principal.principal_id,
            session_id=session_id,
            release_id=self._release_id,
            permissions_hash=permissions_hash(principal),
            canonical_arguments=arguments,
            seal="0" * 64,
        )
        return stored.model_copy(update={"seal": self._seal(stored)})

    def publish(self, conn: sqlite3.Connection, stored: StoredAction) -> None:
        conn.execute(
            "INSERT INTO pending_actions VALUES (?,?,?,'pending',?)",
            (stored.action.action_id, stored.session_id, stored.principal_id, stored.model_dump_json()),
        )

    def supersede(self, conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute(
            "UPDATE pending_actions SET status='superseded' WHERE session_id=? AND status='pending'",
            (session_id,),
        )

    def commit(
        self,
        conn: sqlite3.Connection,
        principal: Principal,
        session_id: str,
        action_id: str,
        check_deadline: Callable[[], None],
    ) -> Committed:
        """Consume the action and create its ticket inside the caller's transaction.

        All checks come before the first write, so a refusal leaves the transaction clean.
        """
        row = conn.execute(
            "SELECT status, stored FROM pending_actions "
            "WHERE action_id=? AND principal_id=? AND session_id=?",
            (action_id, principal.principal_id, session_id),
        ).fetchone()
        if row is None:
            raise GatewayError("action_not_found", 404)
        if row["status"] == "consumed":
            done = conn.execute("SELECT ticket_id FROM tickets WHERE action_id=?", (action_id,)).fetchone()
            return Committed(done["ticket_id"], already_done=True)
        if row["status"] != "pending":
            raise GatewayError("action_superseded", 409)

        stored = StoredAction.model_validate_json(row["stored"])
        now = self._clock.now()
        belongs_here = (stored.action.action_id, stored.principal_id, stored.session_id) == (
            action_id,
            principal.principal_id,
            session_id,
        )
        if not belongs_here or not hmac.compare_digest(stored.seal, self._seal(stored)):
            raise GatewayError("action_changed", 409)
        if stored.action.expires_at <= now:
            raise GatewayError("action_expired", 409)
        if stored.release_id != self._release_id or stored.permissions_hash != permissions_hash(principal):
            raise GatewayError("action_no_longer_allowed", 409)
        arguments = json.loads(stored.canonical_arguments)
        statement = arguments["customer_statement"]
        try:
            call = self._authorizer.authorize(
                principal, stored.action.tool_name, arguments["call"], lambda ref: ref
            )
        except ToolDenied:
            raise GatewayError("action_no_longer_allowed", 409) from None
        # Rebuild it from today's bank data: the user agreed to what the summary said then.
        if sha256_text(_canonical(call, statement, _summary(call))) != stored.action.arguments_hash:
            raise GatewayError("action_changed", 409)
        check_deadline()

        ticket_id = self._ids.new("tkt")
        conn.execute("UPDATE pending_actions SET status='consumed' WHERE action_id=?", (action_id,))
        insert_ticket(
            conn,
            ticket_id=ticket_id,
            action_id=action_id,
            principal_id=principal.principal_id,
            account_ref=call.account.account_ref,
            transaction_id=call.transaction.transaction_id if call.transaction else None,
            reason_code=arguments["call"]["reason_code"],
            amount_cents=call.transaction.amount_cents if call.transaction else None,
            customer_statement=statement,
            created_at=now,
        )
        return Committed(ticket_id, already_done=False)
