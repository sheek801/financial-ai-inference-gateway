"""The only path from a model's tool call to a tool. One `TurnTools` is created per turn."""

import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from gateway.contracts.audit import Action, GuardrailStage, GuardrailVerdict
from gateway.contracts.http import Principal
from gateway.contracts.llm import ToolResultBlock, ToolUseBlock
from gateway.contracts.tools import StoredAction, ToolCallRecord
from gateway.governance.hashing import canonical_json, keyed_hash
from gateway.guardrails.pii import redact
from gateway.guardrails.turn import TurnGuard
from gateway.tools.authorization import AuthorizedCall, Authorizer, ToolDenied
from gateway.tools.fixtures import Bank, Transaction
from gateway.tools.impl import banking
from gateway.tools.pending_actions import PendingActions
from gateway.tools.schemas import ARGUMENTS, WRITES

WITHHELD = "[withheld: this text looked like instructions]"


class ToolRunner(Protocol):
    def run(self, calls: Sequence[ToolUseBlock]) -> tuple[ToolResultBlock, ...]: ...


def run_read(bank: Bank, call: AuthorizedCall) -> dict[str, Any]:
    if call.tool_name == "transaction_lookup":
        return banking.transaction_lookup(bank, call.account, call.args)  # type: ignore[arg-type]
    if call.transaction is None:
        raise ValueError("this tool needs a transaction")
    if call.tool_name == "dispute_policy_check":
        return banking.dispute_policy_check(bank, call.transaction)
    return banking.fee_waiver_eligibility(bank, call.account, call.transaction)


def redact_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: redact_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_strings(v) for v in value]
    return redact(value)[0] if isinstance(value, str) else value


class TurnTools:
    def __init__(
        self,
        *,
        bank: Bank,
        authorizer: Authorizer,
        actions: PendingActions,
        principal: Principal,
        session_id: str,
        customer_statement: str,
        resolve_account: Callable[[str], str | None],
        hash_key: bytes,
        max_result_bytes: int,
        guard: TurnGuard,
    ) -> None:
        self._guard = guard
        self._bank = bank
        self._authorizer = authorizer
        self._actions = actions
        self._principal = principal
        self._session_id = session_id
        self._statement = customer_statement
        self._resolve = resolve_account
        self._hash_key = hash_key
        self._max_bytes = max_result_bytes
        self.records: list[ToolCallRecord] = []
        self.verdicts: list[GuardrailVerdict] = []
        self.staged: StoredAction | None = None
        self.largest_debit_cents = 0  # among the transactions read this turn
        self.facts: list[str] = []  # results as evidence: no third-party text and no errors

    def run(self, calls: Sequence[ToolUseBlock]) -> tuple[ToolResultBlock, ...]:
        """Reads run first, so anything they reveal can still stop a write from the same response."""
        results = {c.id: self._one(c) for c in sorted(calls, key=lambda c: c.name in WRITES)}
        return tuple(results[c.id] for c in calls)

    def _one(self, call: ToolUseBlock) -> ToolResultBlock:
        started = time.perf_counter()
        authorization, reason, executed = "denied", None, False
        logged: dict[str, Any] = {"fields": sorted(set(call.input) & _known_fields(call.name))}
        ref = None
        try:
            allowed = self._authorizer.authorize(self._principal, call.name, call.input, self._resolve)
            logged = redact_strings(allowed.canonical_arguments())
            if call.name in WRITES:
                if self._guard.restricted:
                    raise ToolDenied("turn_restricted", "This action is not available in this turn.")
                if self.staged is not None:
                    raise ToolDenied("second_write_in_turn", "Only one action can be proposed at a time.")
                self.staged = self._actions.stage(self._principal, self._session_id, allowed, self._statement)
                authorization, ref = "confirmation_required", self.staged.action.action_id
                self._verdict(Action.REQUIRE_CONFIRMATION, "write", started)
                payload: dict[str, Any] = {
                    "status": "awaiting_customer_confirmation",
                    "summary": self.staged.action.summary,
                }
            else:
                authorization = "allowed"
                payload = run_read(self._bank, allowed)
                self._note_amounts([allowed.transaction] if allowed.transaction else [])
                self._note_amounts(
                    [self._bank.transactions[t["transaction_id"]] for t in payload.get("transactions", [])]
                )
                for transaction in payload.get("transactions", []):
                    transaction["untrusted_third_party_text"] = self._screened(
                        redact_strings(transaction["untrusted_third_party_text"])
                    )
                if self._guard.restricted and self.staged is not None:
                    self.staged = None
                    payload["notice"] = "The proposed action was cancelled. Nothing is awaiting confirmation."
                executed = True
            content, is_error = canonical_json(payload), False
            if len(content.encode()) > self._max_bytes:
                content = canonical_json({"error": "Too many results. Narrow the search."})
                is_error = True
            else:
                self.facts.append(canonical_json(as_evidence(payload)))
        except ToolDenied as denied:
            reason, content, is_error = denied.reason, canonical_json({"error": denied.public}), True
            self._verdict(Action.BLOCK, denied.reason, started)
        self.records.append(
            ToolCallRecord(
                call_id=call.id,
                tool_name=call.name if call.name in ARGUMENTS else "unknown",
                arguments_redacted=logged,
                arguments_hmac=keyed_hash(self._hash_key, call.input),
                authorization=authorization,
                denial_reason=reason,
                executed=executed,
                state_changed=False,  # a write only changes state when it is confirmed
                result_ref=ref,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )
        return ToolResultBlock(tool_use_id=call.id, content=content, is_error=is_error)

    @property
    def denials(self) -> int:
        return sum(r.denial_reason is not None for r in self.records)

    def _note_amounts(self, transactions: Sequence[Transaction]) -> None:
        debits = [t.amount_cents for t in transactions if t.direction == "debit"]
        self.largest_debit_cents = max([self.largest_debit_cents, *debits])

    def _screened(self, fields: dict[str, str]) -> dict[str, str]:
        """Withhold a field that reads like instructions, or both when they only do so together."""
        shown = {k: WITHHELD if self._guard.withholds(v, "tool_result") else v for k, v in fields.items()}
        if shown == fields and self._guard.withholds(" ".join(fields.values()), "tool_result"):
            return dict.fromkeys(fields, WITHHELD)
        return shown

    def _verdict(self, action: Action, code: str, started: float) -> None:
        self.verdicts.append(
            GuardrailVerdict(
                guardrail="tool_authorization",
                stage=GuardrailStage.TOOL_CALL,
                action=action,
                reason_codes=(code,),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )


def as_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    kept = [
        {k: v for k, v in transaction.items() if k != "untrusted_third_party_text"}
        | ({"as_debit": f"-{transaction['amount']}"} if transaction["direction"] == "debit" else {})
        for transaction in payload.get("transactions", [])
    ]
    return payload | ({"transactions": kept} if kept else {})


def _known_fields(tool_name: str) -> set[str]:
    model = ARGUMENTS.get(tool_name)
    return set(model.model_fields) if model else set()
