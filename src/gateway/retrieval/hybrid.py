"""BM25 and embedding search, merged with reciprocal rank fusion."""

from collections.abc import Sequence

from gateway.contracts.http import Role
from gateway.contracts.registry import RetrievalPolicy
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import Chunk
from gateway.retrieval.embedder import Embedder


def fuse(rankings: Sequence[tuple[float, Sequence[str]]], k: int) -> list[str]:
    """Weighted reciprocal rank fusion. Uses positions, because the two searches score on different scales."""
    scores: dict[str, float] = {}
    for weight, ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


class HybridIndex:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, policy: RetrievalPolicy) -> None:
        self._embedder = embedder
        self.policy = policy
        self.bm25 = Bm25Index(chunks)
        self._chunks = {c.chunk_id: c for c in chunks}
        self._ids = list(self._chunks)
        self._vectors = embedder.embed([c.full_text for c in chunks])

    def dense(self, query: str, role: Role) -> list[tuple[float, str]]:
        similarity = self._vectors @ self._embedder.embed([query])[0]
        scored = (
            (float(score), chunk_id)
            for score, chunk_id in zip(similarity, self._ids, strict=True)
            if self._chunks[chunk_id].visible_to(role)  # hidden documents never take part in ranking
        )
        return sorted(scored, key=lambda row: (-row[0], row[1]))

    def search(self, query: str, role: Role) -> list[Chunk]:
        """The best chunks, or nothing when neither search finds convincing evidence."""
        policy = self.policy
        keyword = self.bm25.ranked(query, role)[: policy.candidates]
        dense = self.dense(query, role)[: policy.candidates]
        convincing = (keyword and keyword[0][0] >= policy.min_bm25) or (
            dense and dense[0][0] >= policy.min_cosine
        )
        if not convincing:
            return []
        merged = fuse(
            [(1.0, [i for _, i in keyword]), (policy.dense_weight, [i for _, i in dense])], policy.rrf_k
        )
        return [self._chunks[i] for i in merged[: policy.limit]]
