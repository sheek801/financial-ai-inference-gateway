import fcntl
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Raise this whenever a table or the saved conversation format changes.
_VERSION = 4
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, release_id TEXT NOT NULL,
  permissions_hash TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'active', turn_count INTEGER NOT NULL DEFAULT 0,
  last_input_tokens INTEGER NOT NULL DEFAULT 0, placeholder_counters TEXT NOT NULL DEFAULT '{}',
  checkpoint_id TEXT, notes TEXT NOT NULL DEFAULT '[]', withheld TEXT NOT NULL DEFAULT '[]',
  tier TEXT NOT NULL DEFAULT 'small');
CREATE TABLE IF NOT EXISTS idempotency (
  principal_id TEXT NOT NULL, key TEXT NOT NULL, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
  trace_id TEXT NOT NULL, permissions_hash TEXT NOT NULL, release_id TEXT NOT NULL, response TEXT,
  PRIMARY KEY (principal_id, key));
CREATE TABLE IF NOT EXISTS pending_actions (
  action_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, principal_id TEXT NOT NULL, status TEXT NOT NULL,
  stored TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS one_pending_action ON pending_actions (session_id) WHERE status='pending';
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id TEXT PRIMARY KEY, action_id TEXT NOT NULL UNIQUE, principal_id TEXT NOT NULL,
  account_ref TEXT NOT NULL, transaction_id TEXT, reason_code TEXT NOT NULL, amount_cents INTEGER,
  customer_statement TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
  trace_id TEXT PRIMARY KEY, session_id TEXT, principal_id TEXT NOT NULL, recorded_at TEXT NOT NULL,
  record TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cache_entries (
  namespace TEXT NOT NULL, signature TEXT NOT NULL, created_at TEXT NOT NULL, vector BLOB NOT NULL,
  reply TEXT NOT NULL, chunk_ids TEXT NOT NULL, source_trace_id TEXT NOT NULL,
  PRIMARY KEY (namespace, signature));
"""


class Database:
    """One short-lived connection per transaction, so it is safe to use from any thread."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            found = conn.execute("PRAGMA user_version").fetchone()[0]
            used = conn.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
            if used and found != _VERSION:
                raise RuntimeError(
                    f"{path} was created by an older version (format {found}, not {_VERSION}). "
                    f"Move {path.parent} away and start again; there is no migration."
                )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version={_VERSION}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """For queries only. Unlike `tx`, it neither waits for writers nor holds them up."""
        with self._connect() as conn:
            conn.execute("PRAGMA query_only=ON")
            yield conn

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


class DataDirLock:
    """Session locks and the vault live in memory, so two processes must never share a data directory."""

    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(data_dir / "gateway.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._fd)
            raise RuntimeError(f"another gateway is already using {data_dir}") from None

    def release(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
