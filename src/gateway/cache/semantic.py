"""Shared answers to general policy questions.

Rows hold no question text: a vector, a signature and an answer that passed `why_not_shareable`.
"""

import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gateway.cache.question import QuestionReader, Signature
from gateway.contracts.audit import CacheDecision
from gateway.contracts.registry import CachePolicy
from gateway.determinism import Clock
from gateway.governance.hashing import sha256_json


@dataclass(frozen=True)
class Question:
    vector: NDArray[np.float32]
    signature: Signature


@dataclass(frozen=True)
class CachedAnswer:
    reply: str
    chunk_ids: tuple[str, ...]
    source_trace_id: str


def namespace(**inputs: str) -> str:
    """Everything that could change an answer. Changing any of it starts an empty cache."""
    return sha256_json(inputs)


class SemanticCache:
    def __init__(
        self,
        policy: CachePolicy,
        embed_query: Callable[[str], NDArray[np.float32]],
        clock: Clock,
        reader: QuestionReader,
    ) -> None:
        self._policy = policy
        self._embed = embed_query
        self._clock = clock
        self.reader = reader

    def read(self, question: str) -> Question:
        return Question(self._embed(question), self.reader.signature(question))

    def lookup(
        self, conn: sqlite3.Connection, space: str, question: Question
    ) -> tuple[CacheDecision, CachedAnswer | None]:
        rows = conn.execute(
            "SELECT vector, signature, reply, chunk_ids, source_trace_id FROM cache_entries "
            "WHERE namespace=? AND created_at>? ORDER BY created_at DESC, source_trace_id",
            (space, self._oldest()),
        ).fetchall()
        if not rows:
            return CacheDecision(outcome="miss", reason="empty", namespace=space), None
        vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        scores = vectors @ question.vector
        close = [i for i in np.argsort(-scores, kind="stable") if scores[i] >= self._policy.min_similarity]
        best = min(1.0, round(float(scores.max()), 4))
        for i in close:
            row = rows[i]
            if row["signature"] == question.signature.key:
                answer = CachedAnswer(
                    row["reply"], tuple(json.loads(row["chunk_ids"])), row["source_trace_id"]
                )
                decision = CacheDecision(
                    outcome="hit",
                    namespace=space,
                    similarity=min(1.0, round(float(scores[i]), 4)),
                    source_trace_id=answer.source_trace_id,
                )
                return decision, answer
        outcome = "near_miss_rejected" if close else "miss"
        return CacheDecision(outcome=outcome, namespace=space, similarity=best), None

    def store(
        self,
        conn: sqlite3.Connection,
        space: str,
        question: Question,
        reply: str,
        chunk_ids: Sequence[str],
        trace_id: str,
    ) -> None:
        now = self._clock.now().isoformat()
        conn.execute("DELETE FROM cache_entries WHERE created_at<=?", (self._oldest(),))
        row: tuple[Any, ...] = (
            space,
            question.signature.key,
            now,
            question.vector.astype(np.float32).tobytes(),
            reply,
            json.dumps(list(chunk_ids)),
            trace_id,
        )
        conn.execute("INSERT OR REPLACE INTO cache_entries VALUES (?,?,?,?,?,?,?)", row)
        conn.execute(
            "DELETE FROM cache_entries WHERE rowid IN "
            "(SELECT rowid FROM cache_entries ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
            (self._policy.max_entries,),
        )

    def _oldest(self) -> str:
        return (self._clock.now() - timedelta(seconds=self._policy.ttl_s)).isoformat()
