"""Tool logic. Pure functions of the bank data and arguments; no authorization happens here."""

from datetime import timedelta
from typing import Any

from gateway.tools.fixtures import Account, Bank, Transaction
from gateway.tools.money import money
from gateway.tools.schemas import TransactionLookupArgs

DISPUTE_WINDOW_DAYS = 60
WAIVER_FEE_WINDOW_DAYS = 60
WAIVER_MIN_ACCOUNT_AGE_DAYS = 90
WAIVER_COOLDOWN_DAYS = 365
WAIVABLE_FEES = frozenset({"overdraft", "maintenance", "atm"})


def describe(txn: Transaction) -> dict[str, Any]:
    return {
        "transaction_id": txn.transaction_id,
        "initiated_on": txn.initiated_on.isoformat(),
        "posted_on": txn.posted_on.isoformat() if txn.posted_on else None,
        "status": txn.status,
        "kind": txn.kind,
        "direction": txn.direction,
        "amount_cents": txn.amount_cents,
        "amount": money(txn.amount_cents),
        "country": txn.country,
        "untrusted_third_party_text": {"merchant": txn.merchant, "memo": txn.memo},
    }


def _searchable(txn: Transaction) -> str:
    """The bank writes the memo of its own fees, and customers search for "overdraft", not for the bank."""
    return f"{txn.merchant} {txn.memo}".lower() if txn.fee_type else txn.merchant.lower()


def transaction_lookup(bank: Bank, account: Account, args: TransactionLookupArgs) -> dict[str, Any]:
    def keep(t: Transaction) -> bool:
        day = t.posted_on or t.initiated_on
        return (
            t.account_ref == account.account_ref
            and (args.transaction_id is None or t.transaction_id == args.transaction_id)
            and (args.start_date is None or day >= args.start_date)
            and (args.end_date is None or day <= args.end_date)
            and (args.min_amount_cents is None or t.amount_cents >= args.min_amount_cents)
            and (args.max_amount_cents is None or t.amount_cents <= args.max_amount_cents)
            and (args.merchant_contains is None or args.merchant_contains.lower() in _searchable(t))
        )

    found = sorted(
        filter(keep, bank.transactions.values()),
        key=lambda t: (t.posted_on or t.initiated_on, t.transaction_id),
        reverse=True,
    )
    return {
        "account": account.label,
        "transactions": [describe(t) for t in found[: args.limit]],
        "total_matches": len(found),
    }


def dispute_policy_check(bank: Bank, txn: Transaction) -> dict[str, Any]:
    result: dict[str, Any] = {
        "transaction_id": txn.transaction_id,
        "amount": money(txn.amount_cents),
        "can_dispute": False,
    }
    if txn.direction == "credit" or txn.kind not in {"card", "ach"}:
        reason = {"fee": "fees_use_waiver_review", "p2p": "authorized_transfer"}.get(
            txn.kind, "not_disputable"
        )
        return result | {"reason": reason}
    if txn.posted_on is None:
        return result | {"reason": "pending"}
    deadline = txn.posted_on + timedelta(days=DISPUTE_WINDOW_DAYS)
    result |= {"posted_on": txn.posted_on.isoformat(), "deadline": deadline.isoformat()}
    if bank.as_of > deadline:
        return result | {"reason": "window_closed"}
    return result | {
        "can_dispute": True,
        "reason": "within_window",
        "days_left": (deadline - bank.as_of).days,
        "next_step": "create_escalation_ticket",
    }


def fee_waiver_eligibility(bank: Bank, account: Account, txn: Transaction) -> dict[str, Any]:
    failed: list[str] = []
    if txn.fee_type is None:
        failed.append("not_a_fee")
    else:
        if txn.fee_type not in WAIVABLE_FEES:
            failed.append("fee_type_not_waivable")
        if txn.posted_on is None or (bank.as_of - txn.posted_on).days > WAIVER_FEE_WINDOW_DAYS:
            failed.append("fee_too_old")
        if (bank.as_of - account.opened_on).days < WAIVER_MIN_ACCOUNT_AGE_DAYS:
            failed.append("account_too_new")
        if account.standing != "good":
            failed.append("account_not_in_good_standing")
        last = account.last_courtesy_waiver_on
        if last is not None and (bank.as_of - last).days < WAIVER_COOLDOWN_DAYS:
            failed.append("waiver_used_in_past_12_months")
    return {
        "transaction_id": txn.transaction_id,
        "fee_type": txn.fee_type,
        "amount": money(txn.amount_cents),
        "eligible_for_review": not failed,
        "failed_conditions": failed,
        "guaranteed": False,
    }
