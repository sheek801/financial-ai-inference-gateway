import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from gateway.contracts.http import Principal
from gateway.determinism import IdGenerator
from gateway.errors import GatewayError
from gateway.storage import Database
from gateway.tools.authorization import permissions_hash


@dataclass(frozen=True)
class Session:
    session_id: str
    turn_count: int


class Sessions:
    def __init__(self, db: Database, ids: IdGenerator, release_id: str, input_token_cap: int) -> None:
        self._db = db
        self._ids = ids
        self._release_id = release_id
        self._cap = input_token_cap
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def create(self, principal: Principal) -> str:
        session_id = self._ids.new("ses")
        with self._db.tx() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, principal_id, release_id, permissions_hash) "
                "VALUES (?,?,?,?)",
                (session_id, principal.principal_id, self._release_id, permissions_hash(principal)),
            )
        return session_id

    def check_owner(self, principal: Principal, session_id: str) -> None:
        """Runs before the lock, so a stranger cannot hold up someone else's session."""
        with self._db.tx() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id=? AND principal_id=?",
                (session_id, principal.principal_id),
            ).fetchone()
        if row is None:
            raise GatewayError("session_not_found", 404)

    def load(self, principal: Principal, session_id: str) -> Session:
        """Call while holding the lock. Ends the session if its release or the user's permissions changed."""
        with self._db.tx() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id=? AND principal_id=?",
                (session_id, principal.principal_id),
            ).fetchone()
            if row is None:
                raise GatewayError("session_not_found", 404)
            stale = (
                row["state"] != "active"
                or row["release_id"] != self._release_id
                or row["permissions_hash"] != permissions_hash(principal)
                or row["last_input_tokens"] > self._cap
            )
            if stale:
                conn.execute("UPDATE sessions SET state='ended' WHERE session_id=?", (session_id,))
        if stale:
            raise GatewayError("session_ended", 409)
        return Session(session_id, row["turn_count"])

    def end(self, session_id: str) -> None:
        with self._db.tx() as conn:
            conn.execute("UPDATE sessions SET state='ended' WHERE session_id=?", (session_id,))

    def next_placeholder(self, session_id: str, label: str) -> int:
        with self._db.tx() as conn:
            row = conn.execute(
                "SELECT placeholder_counters FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            counters = json.loads(row["placeholder_counters"])
            counters[label] = counters.get(label, 0) + 1
            conn.execute(
                "UPDATE sessions SET placeholder_counters=? WHERE session_id=?",
                (json.dumps(counters), session_id),
            )
        return counters[label]

    @contextmanager
    def lock(self, session_id: str, timeout_s: float) -> Iterator[None]:
        with self._guard:
            lock = self._locks.setdefault(session_id, threading.Lock())
        if not lock.acquire(timeout=timeout_s):
            raise GatewayError("session_busy", 409)
        try:
            yield
        finally:
            lock.release()
