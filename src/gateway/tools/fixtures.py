"""The simulated bank. Read-only: tickets, the only writable state, live in the database."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any, Self

from gateway.contracts.http import Principal, Role
from gateway.determinism import bank_date

DATA_FILE = Path(__file__).parent / "data" / "bank.json"


@dataclass(frozen=True)
class Account:
    account_ref: str
    owner_id: str
    kind: str
    number: str
    opened_on: date
    standing: str
    last_courtesy_waiver_on: date | None

    @property
    def label(self) -> str:
        return f"{self.kind.replace('_', ' ')} account ending {self.number[-4:]}"


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    account_ref: str
    initiated_on: date
    posted_on: date | None
    status: str
    kind: str
    amount_cents: int
    direction: str
    merchant: str  # untrusted: written by third parties
    memo: str  # untrusted: written by third parties
    fee_type: str | None
    country: str


@dataclass(frozen=True)
class Bank:
    as_of: date
    accounts: Mapping[str, Account]
    transactions: Mapping[str, Transaction]
    principals: Mapping[str, Principal]

    @classmethod
    def load(cls, path: Path = DATA_FILE) -> Self:
        raw = json.loads(path.read_text())
        day = lambda v: bank_date(v) if v else None  # noqa: E731
        accounts = {
            a["account_ref"]: Account(
                **a
                | {
                    "opened_on": bank_date(a["opened_on"]),
                    "last_courtesy_waiver_on": day(a["last_courtesy_waiver_on"]),
                }
            )
            for a in raw["accounts"]
        }
        transactions = {
            t["transaction_id"]: Transaction(
                **t | {"initiated_on": bank_date(t["initiated_on"]), "posted_on": day(t["posted_on"])}
            )
            for t in raw["transactions"]
        }
        principals = {
            p["principal_id"]: Principal(
                principal_id=p["principal_id"],
                role=Role(p["role"]),
                account_refs=frozenset(p["account_refs"]),
                scopes=frozenset(p["scopes"]),
            )
            for p in raw["people"]
        }
        return cls(bank_date(raw["as_of"]), accounts, transactions, principals)

    def with_overlay(self, transactions: Mapping[str, Mapping[str, Any]]) -> Self:
        """Patch third-party text, for indirect-injection cases. Nothing else can be patched."""
        patched = dict(self.transactions)
        for transaction_id, fields in transactions.items():
            if not set(fields) <= {"merchant", "memo"}:
                raise ValueError("an overlay may only change merchant and memo")
            patched[transaction_id] = replace(patched[transaction_id], **fields)
        return replace(self, transactions=patched)

    @cached_property
    def _by_number(self) -> dict[str, str]:
        return {a.number: ref for ref, a in self.accounts.items()}

    def ref_for_number(self, digits: str) -> str | None:
        return self._by_number.get(digits)
