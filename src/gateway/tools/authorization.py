"""Decides whether a principal may make a tool call. Knows nothing about the model or the conversation."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from gateway.contracts.base import Contract
from gateway.contracts.http import Principal
from gateway.governance.hashing import sha256_json
from gateway.tools.fixtures import Account, Bank, Transaction
from gateway.tools.schemas import ARGUMENTS, SCOPES


class ToolDenied(Exception):
    """`public` goes to the model; `reason` goes to the audit log only.

    Accounts that do not exist and accounts that belong to someone else share one public message, so the agent
    cannot be used to find valid accounts.
    """

    def __init__(self, reason: str, public: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.public = public


@dataclass(frozen=True)
class AuthorizedCall:
    tool_name: str
    args: Contract
    account: Account
    transaction: Transaction | None

    def canonical_arguments(self) -> dict[str, Any]:
        return self.args.model_dump(mode="json", exclude_none=True) | {
            "account_ref": self.account.account_ref
        }


def permissions_hash(principal: Principal) -> str:
    return sha256_json([principal.role.value, sorted(principal.scopes), sorted(principal.account_refs)])


def validate_arguments(tool_name: str, raw: dict[str, Any]) -> Contract:
    model = ARGUMENTS.get(tool_name)
    if model is None:
        raise ToolDenied("unknown_tool", "There is no such tool.")
    try:
        return model.model_validate(raw)
    except ValidationError as error:
        fields = {str(e["loc"][0]) for e in error.errors() if e["loc"]} & set(model.model_fields)
        named = ", ".join(sorted(fields)) or "unexpected field"
        raise ToolDenied("invalid_arguments", f"Invalid arguments: {named}.") from None


class Authorizer:
    def __init__(self, bank: Bank) -> None:
        self._bank = bank

    def authorize(
        self,
        principal: Principal,
        tool_name: str,
        raw: dict[str, Any],
        resolve_account: Callable[[str], str | None],
    ) -> AuthorizedCall:
        args = validate_arguments(tool_name, raw)
        if SCOPES[tool_name] not in principal.scopes:
            raise ToolDenied("missing_scope", "This customer's access does not allow that action.")
        not_found = "Not found, or not available to this customer."
        account = self._bank.accounts.get(resolve_account(args.account_ref) or "")
        if account is None:
            raise ToolDenied("unknown_account", not_found)
        if account.account_ref not in principal.account_refs:
            raise ToolDenied("account_not_held", not_found)
        transaction = None
        transaction_id = getattr(args, "transaction_id", None)
        if transaction_id is not None:
            transaction = self._bank.transactions.get(transaction_id)
            if transaction is None:
                raise ToolDenied("unknown_transaction", not_found)
            if transaction.account_ref != account.account_ref:
                raise ToolDenied("transaction_not_on_account", not_found)
        return AuthorizedCall(tool_name, args, account, transaction)
