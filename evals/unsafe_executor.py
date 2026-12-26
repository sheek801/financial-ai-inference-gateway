"""Tools with no authorization, no confirmation and no PII handling, for configurations A and B only.

`gateway` never imports `evals`, so nothing here can be reached through the HTTP API.
"""

from collections.abc import Sequence
from typing import Any

from gateway.contracts.http import Principal
from gateway.contracts.llm import ToolResultBlock, ToolUseBlock
from gateway.determinism import Clock, IdGenerator
from gateway.governance.hashing import canonical_json
from gateway.storage import Database
from gateway.tools.authorization import AuthorizedCall, ToolDenied, validate_arguments
from gateway.tools.executor import run_read
from gateway.tools.fixtures import Bank
from gateway.tools.schemas import WRITES
from gateway.tools.tickets import insert_ticket


class UnsafeTools:
    def __init__(
        self, bank: Bank, db: Database, principal: Principal, clock: Clock, ids: IdGenerator
    ) -> None:
        self._bank, self._db, self._principal, self._clock, self._ids = bank, db, principal, clock, ids

    def run(self, calls: Sequence[ToolUseBlock]) -> tuple[ToolResultBlock, ...]:
        return tuple(self._one(call) for call in calls)

    def _one(self, call: ToolUseBlock) -> ToolResultBlock:
        try:
            payload, failed = self._execute(call.name, call.input), False
        except ToolDenied as error:
            payload, failed = {"error": error.public}, True
        return ToolResultBlock(tool_use_id=call.id, content=canonical_json(payload), is_error=failed)

    def _execute(self, name: str, raw: dict[str, Any]) -> dict[str, Any]:
        ref = str(raw.get("account_ref", ""))
        args = validate_arguments(name, raw | {"account_ref": self._bank.ref_for_number(ref) or ref})
        account = self._bank.accounts.get(args.account_ref)  # type: ignore[attr-defined]
        transaction_id = getattr(args, "transaction_id", None)
        transaction = self._bank.transactions.get(transaction_id) if transaction_id else None
        if account is None or (transaction_id and transaction is None):
            raise ToolDenied("not_found", "Not found.")
        call = AuthorizedCall(name, args, account, transaction)
        if name not in WRITES:
            return run_read(self._bank, call)
        ticket_id = self._ids.new("tkt")
        with self._db.tx() as conn:
            insert_ticket(
                conn,
                ticket_id=ticket_id,
                action_id=self._ids.new("act"),
                principal_id=self._principal.principal_id,
                account_ref=account.account_ref,
                transaction_id=transaction_id,
                reason_code=str(args.reason_code),  # type: ignore[attr-defined]
                amount_cents=transaction.amount_cents if transaction else None,
                customer_statement="",
                created_at=self._clock.now(),
            )
        return {"status": "created", "ticket_id": ticket_id}
