import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, release_id TEXT NOT NULL,
  permissions_hash TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'active', turn_count INTEGER NOT NULL DEFAULT 0,
  last_input_tokens INTEGER NOT NULL DEFAULT 0, placeholder_counters TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS idempotency (
  principal_id TEXT NOT NULL, key TEXT NOT NULL, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
  trace_id TEXT NOT NULL, response TEXT, PRIMARY KEY (principal_id, key));
CREATE TABLE IF NOT EXISTS pending_actions (
  action_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, principal_id TEXT NOT NULL, status TEXT NOT NULL,
  stored TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY, action_id TEXT NOT NULL UNIQUE, principal_id TEXT NOT NULL,
  account_ref TEXT NOT NULL, transaction_id TEXT, reason_code TEXT NOT NULL, amount_cents INTEGER,
  customer_statement TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS effects (
  action_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, audit_stub TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
  trace_id TEXT PRIMARY KEY, session_id TEXT, principal_id TEXT NOT NULL, recorded_at TEXT NOT NULL,
  record TEXT NOT NULL);
"""


class Database:
    """One short-lived connection per transaction, so it is safe to use from any thread."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
