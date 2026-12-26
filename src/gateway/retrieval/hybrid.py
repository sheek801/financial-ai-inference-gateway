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
        return self.search_with_margin(query, role)[0]

    def search_with_margin(self, query: str, role: Role) -> tuple[list[Chunk], float | None]:
        """Also returns how far the best match is ahead of the next, or None if nothing was found.

        The best chunks, or nothing when neither search finds convincing evidence.

        A strong keyword match always gets a place. Fusion alone can never admit one that embeddings missed,
        because embeddings count double.
        """
        policy = self.policy
        keyword = self.bm25.ranked(query, role)[: policy.candidates]
        dense = self.dense(query, role)[: policy.candidates]
        strong_keyword = bool(keyword) and keyword[0][0] >= policy.min_bm25
        if not strong_keyword and not (dense and dense[0][0] >= policy.min_cosine):
            return [], None
        merged = fuse(
            [(1.0, [i for _, i in keyword]), (policy.dense_weight, [i for _, i in dense])], policy.rrf_k
        )
        best = merged[: policy.limit]
        if strong_keyword and keyword[0][1] not in best:
            best[-1] = keyword[0][1]
        margin = dense[0][0] - dense[1][0] if len(dense) > 1 else 1.0
        return [self._chunks[i] for i in best], margin
