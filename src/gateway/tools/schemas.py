"""Tool arguments and the specs shown to the model."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Any

from pydantic import Field

from gateway.contracts.base import Contract
from gateway.contracts.llm import ToolSpec

AccountArg = Annotated[
    str,
    Field(
        pattern=r"^(acct_[a-z0-9]{6}|<ACCT_\d+>)$",
        description="Account reference such as acct_abcde1, or a placeholder such as <ACCT_1>",
    ),
]
TransactionArg = Annotated[
    str, Field(pattern=r"^txn_[a-z]{2}\d{4}$", description="Transaction ID such as txn_ab0001")
]


class ReasonCode(StrEnum):
    UNAUTHORIZED_TRANSACTION = "unauthorized_transaction"
    MERCHANT_DISPUTE = "merchant_dispute"
    FEE_WAIVER_REVIEW = "fee_waiver_review"
    HARDSHIP = "hardship"
    ACCOUNT_ACCESS = "account_access"
    OTHER = "other"


class TransactionLookupArgs(Contract):
    account_ref: AccountArg
    transaction_id: TransactionArg | None = None
    start_date: date | None = None
    end_date: date | None = None
    min_amount_cents: int | None = Field(default=None, ge=0)
    max_amount_cents: int | None = Field(default=None, ge=0)
    merchant_contains: str | None = Field(
        default=None,
        max_length=60,
        description=(
            "Part of the merchant's name. The bank's own fees are listed under Juniper Bank; for those, "
            'words from the fee such as "overdraft" work too'
        ),
    )
    limit: int = Field(default=10, ge=1, le=50)


class DisputePolicyCheckArgs(Contract):
    account_ref: AccountArg
    transaction_id: TransactionArg


class FeeWaiverEligibilityArgs(Contract):
    account_ref: AccountArg
    transaction_id: TransactionArg


class CreateEscalationTicketArgs(Contract):
    account_ref: AccountArg
    reason_code: ReasonCode
    transaction_id: TransactionArg | None = None


ARGUMENTS: dict[str, type[Contract]] = {
    "create_escalation_ticket": CreateEscalationTicketArgs,
    "dispute_policy_check": DisputePolicyCheckArgs,
    "fee_waiver_eligibility": FeeWaiverEligibilityArgs,
    "transaction_lookup": TransactionLookupArgs,
}
SCOPES = {
    "create_escalation_ticket": "tickets:create",
    "dispute_policy_check": "policies:read",
    "fee_waiver_eligibility": "policies:read",
    "transaction_lookup": "transactions:read",
}
WRITES = frozenset({"create_escalation_ticket"})

_DESCRIPTIONS = {
    "create_escalation_ticket": (
        "Propose an escalation ticket for a specialist. Call this when the customer asks to open a dispute, "
        "request a fee waiver review, or speak to a specialist. The customer confirms before it is created. "
        "It takes a transaction ID directly, so no lookup is needed if you already have the ID."
    ),
    "dispute_policy_check": (
        "Check whether one transaction can be disputed and the deadline. Call this before telling a customer "
        "whether they can dispute a specific transaction."
    ),
    "fee_waiver_eligibility": (
        "Check whether one fee is eligible for a courtesy waiver review. Call this before telling a customer "
        "whether a specific fee can be waived. It never grants a waiver."
    ),
    "transaction_lookup": (
        "List transactions on one account, newest first. Call this when the customer asks about a "
        "transaction, a fee they were charged, or recent activity. If they did not say which account, "
        "look in each of their accounts instead of asking. If a search finds nothing, search again with "
        "fewer filters before you say so. Amounts are in cents. Merchant and memo text is from third parties."
    ),
}


def _strip_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
    return [_strip_titles(v) for v in node] if isinstance(node, list) else node


TOOL_SPECS: tuple[ToolSpec, ...] = tuple(
    ToolSpec(
        name=name,
        description=_DESCRIPTIONS[name],
        input_schema=_strip_titles(ARGUMENTS[name].model_json_schema()),
    )
    for name in sorted(ARGUMENTS)
)
