"""One turn's use of the shared cache. Nothing is stored until the turn itself commits."""

import sqlite3
from collections.abc import Sequence

from gateway.cache.question import QuestionReader
from gateway.cache.semantic import CachedAnswer, Question, SemanticCache
from gateway.contracts.audit import CacheDecision
from gateway.storage import Database


class TurnCache:
    def __init__(self, db: Database, cache: SemanticCache | None, space: str) -> None:
        self._db, self._cache, self._space = db, cache, space
        self._question: Question | None = None
        self._offer: tuple[str, tuple[str, ...]] | None = None
        self.decision = CacheDecision(outcome="disabled")

    @property
    def reader(self) -> QuestionReader | None:
        return self._cache.reader if self._cache else None

    @property
    def eligible(self) -> bool:
        """True once a lookup has missed, so a shareable answer is worth writing."""
        return self._question is not None and self.decision.outcome != "hit"

    def skip(self, reason: str) -> None:
        self.decision = CacheDecision(outcome="ineligible", reason=reason)

    def lookup(self, question: str) -> CachedAnswer | None:
        if self._cache is None:
            return None
        self._question = self._cache.read(question)
        with self._db.read() as conn:
            self.decision, answer = self._cache.lookup(conn, self._space, self._question)
        return answer

    def reject(self, reason: str) -> None:
        """The answer found, or the one just written, cannot be shared."""
        outcome = "miss" if self.decision.outcome == "hit" else self.decision.outcome
        self.decision = CacheDecision(
            outcome=outcome, reason=reason, namespace=self._space, similarity=self.decision.similarity
        )

    def offer(self, reply: str, chunk_ids: Sequence[str]) -> None:
        self._offer = (reply, tuple(chunk_ids))

    def commit(self, conn: sqlite3.Connection, trace_id: str) -> None:
        if self._cache and self._question and self._offer:
            self._cache.store(conn, self._space, self._question, *self._offer, trace_id)
