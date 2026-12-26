import sqlite3
from dataclasses import dataclass

from gateway.contracts.http import ChatResponse
from gateway.errors import GatewayError
from gateway.storage import Database


@dataclass(frozen=True)
class Replayed:
    response: ChatResponse
    original_trace_id: str


@dataclass(frozen=True)
class Claim:
    """Identifies one attempt at one request. `key` is already hashed: a client can put anything in it."""

    principal_id: str
    key: str
    fingerprint: str
    permissions_hash: str
    release_id: str
    trace_id: str


class Idempotency:
    def __init__(self, db: Database) -> None:
        self._db = db

    def reserve(self, claim: Claim) -> Replayed | None:
        """Claim the key for this attempt, or return the response it already produced."""
        with self._db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM idempotency WHERE principal_id=? AND key=?", (claim.principal_id, claim.key)
            ).fetchone()
            if row is not None:
                if row["fingerprint"] != claim.fingerprint:
                    raise GatewayError("idempotency_key_reused", 422)
                if row["status"] == "in_progress":
                    raise GatewayError("request_in_progress", 409)
                if row["status"] == "done":
                    # A stored answer is still account data: the user must be allowed to see it now.
                    if (row["permissions_hash"], row["release_id"]) != (
                        claim.permissions_hash,
                        claim.release_id,
                    ):
                        raise GatewayError("session_ended", 409)
                    return Replayed(ChatResponse.model_validate_json(row["response"]), row["trace_id"])
            conn.execute(
                "INSERT OR REPLACE INTO idempotency VALUES (?,?,?,'in_progress',?,?,?,NULL)",
                (
                    claim.principal_id,
                    claim.key,
                    claim.fingerprint,
                    claim.trace_id,
                    claim.permissions_hash,
                    claim.release_id,
                ),
            )
            return None

    @staticmethod
    def complete(conn: sqlite3.Connection, claim: Claim, response: ChatResponse) -> None:
        done = conn.execute(
            "UPDATE idempotency SET status='done', response=? "
            "WHERE principal_id=? AND key=? AND trace_id=? AND status='in_progress'",
            (response.model_dump_json(), claim.principal_id, claim.key, claim.trace_id),
        )
        if done.rowcount != 1:
            raise GatewayError("request_superseded", 409)

    @staticmethod
    def release(conn: sqlite3.Connection, claim: Claim) -> None:
        """The attempt failed without an answer, so the same key may be used to try again."""
        conn.execute(
            "UPDATE idempotency SET status='failed' "
            "WHERE principal_id=? AND key=? AND trace_id=? AND status='in_progress'",
            (claim.principal_id, claim.key, claim.trace_id),
        )

    @staticmethod
    def take_interrupted(conn: sqlite3.Connection) -> list[tuple[str, str]]:
        """At startup: release attempts a crash cut off, and return their (principal_id, trace_id)."""
        rows = conn.execute(
            "UPDATE idempotency SET status='failed' WHERE status='in_progress' "
            "RETURNING principal_id, trace_id"
        ).fetchall()
        return [(row["principal_id"], row["trace_id"]) for row in rows]
