import sqlite3
from dataclasses import dataclass

from gateway.contracts.http import ChatResponse
from gateway.errors import GatewayError
from gateway.storage import Database


@dataclass(frozen=True)
class Replayed:
    response: ChatResponse
    original_trace_id: str


class Idempotency:
    def __init__(self, db: Database) -> None:
        self._db = db

    def reserve(self, principal_id: str, key: str, fingerprint: str, trace_id: str) -> Replayed | None:
        """Claim the key for this request, or return the response it already produced."""
        with self._db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM idempotency WHERE principal_id=? AND key=?", (principal_id, key)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO idempotency VALUES (?,?,?,'in_progress',?,NULL)",
                    (principal_id, key, fingerprint, trace_id),
                )
                return None
            if row["fingerprint"] != fingerprint:
                raise GatewayError("idempotency_key_reused", 422)
            if row["status"] == "in_progress":
                raise GatewayError("request_in_progress", 409)
            if row["status"] == "done":
                return Replayed(ChatResponse.model_validate_json(row["response"]), row["trace_id"])
            conn.execute(
                "UPDATE idempotency SET status='in_progress', trace_id=? WHERE principal_id=? AND key=?",
                (trace_id, principal_id, key),
            )
            return None

    @staticmethod
    def complete(conn: sqlite3.Connection, principal_id: str, key: str, response: ChatResponse) -> None:
        conn.execute(
            "UPDATE idempotency SET status='done', response=? WHERE principal_id=? AND key=?",
            (response.model_dump_json(), principal_id, key),
        )

    @staticmethod
    def release(conn: sqlite3.Connection, principal_id: str, key: str) -> None:
        """The request failed without an answer, so the same key may be used to try again."""
        conn.execute(
            "UPDATE idempotency SET status='failed' WHERE principal_id=? AND key=? AND status='in_progress'",
            (principal_id, key),
        )

    def recover(self) -> int:
        with self._db.tx() as conn:
            return conn.execute("UPDATE idempotency SET status='failed' WHERE status='in_progress'").rowcount
