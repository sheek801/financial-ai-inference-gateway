import sqlite3
from datetime import datetime
from typing import Any


def insert_ticket(
    conn: sqlite3.Connection,
    *,
    ticket_id: str,
    action_id: str,
    principal_id: str,
    account_ref: str,
    transaction_id: str | None,
    reason_code: str,
    amount_cents: int | None,
    customer_statement: str,
    created_at: datetime,
) -> None:
    conn.execute(
        "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
        (
            ticket_id,
            action_id,
            principal_id,
            account_ref,
            transaction_id,
            reason_code,
            amount_cents,
            customer_statement,
            created_at.isoformat(),
        ),
    )


def all_tickets(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute("SELECT * FROM tickets ORDER BY rowid")]
