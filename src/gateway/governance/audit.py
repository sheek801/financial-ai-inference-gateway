"""One record per authenticated request. `python -m gateway.governance.audit out.jsonl` exports them."""

import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from gateway.contracts.audit import AuditRecord, GuardrailVerdict
from gateway.contracts.llm import LLMCallRecord
from gateway.storage import Database


@dataclass
class TurnTrace:
    """Collects what happened during a request. Holds sanitized values only."""

    trace_id: str
    started: float = field(default_factory=time.perf_counter)
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    verdicts: list[GuardrailVerdict] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    retrieved_doc_ids: tuple[str, ...] = ()
    user_message_redacted: str = ""

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        begin = time.perf_counter()
        try:
            yield
        finally:
            self.latency_ms[name] = self.latency_ms.get(name, 0.0) + (time.perf_counter() - begin) * 1000

    def latencies(self) -> dict[str, float]:
        model = sum(c.latency_ms for c in self.llm_calls)
        return self.latency_ms | {"model": model, "total": (time.perf_counter() - self.started) * 1000}


class AuditLog:
    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def write(conn: sqlite3.Connection, record: AuditRecord) -> None:
        conn.execute(
            "INSERT INTO audit VALUES (?,?,?,?,?)",
            (
                record.trace_id,
                record.session_id,
                record.principal_id,
                record.recorded_at.isoformat(),
                record.model_dump_json(),
            ),
        )

    def recover(self) -> int:
        """Complete the audit trail for writes that committed just before a crash."""
        with self._db.tx() as conn:
            rows = conn.execute(
                "SELECT audit_stub FROM effects WHERE trace_id NOT IN (SELECT trace_id FROM audit)"
            ).fetchall()
            for row in rows:
                stub = AuditRecord.model_validate_json(row["audit_stub"])
                self.write(conn, stub.model_copy(update={"error_code": "recovered_after_crash"}))
        return len(rows)

    def records(self) -> list[AuditRecord]:
        with self._db.tx() as conn:
            rows = conn.execute("SELECT record FROM audit ORDER BY rowid").fetchall()
        return [AuditRecord.model_validate_json(r["record"]) for r in rows]

    def export(self, path: Path) -> int:
        records = self.records()
        path.write_text("".join(r.model_dump_json() + "\n" for r in records))
        return len(records)


if __name__ == "__main__":
    from gateway.settings import Settings

    exported = AuditLog(Database(Settings.from_env().data_dir / "gateway.db")).export(Path(sys.argv[1]))
    print(f"{exported} records")
