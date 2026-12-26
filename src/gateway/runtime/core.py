"""Everything a release determines. Loaded once and shared, because none of it changes while running."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

from gateway.governance.registry import Release, load_release
from gateway.guardrails.injection import Screener
from gateway.guardrails.output import OutputGuard
from gateway.retrieval.bm25 import Bm25Index
from gateway.retrieval.corpus import Chunk, corpus_hash, load_corpus
from gateway.retrieval.embedder import Embedder, LocalEmbedder
from gateway.retrieval.hybrid import HybridIndex
from gateway.settings import Settings
from gateway.tools.schemas import TOOL_SPECS


@dataclass(frozen=True)
class Core:
    release: Release
    embedder: Embedder
    index: HybridIndex
    screener: Screener
    output_guard: OutputGuard
    chunks: tuple[Chunk, ...]
    corpus_hash: str  # of `chunks`, which may hold more than the pinned corpus

    @classmethod
    def load(cls, settings: Settings, embedder: Embedder | None = None) -> Self:
        """`embedder` replaces the release's own model, for tests that must run without it."""
        chunks = load_corpus(settings.corpus_dir)
        release = load_release(
            settings.registry_dir,
            settings.release_id,
            corpus_hash=corpus_hash(chunks),
            keyword_index_hash=Bm25Index(chunks).content_hash,
            tools=TOOL_SPECS,
        )
        policy = release.retrieval
        if embedder is None:
            embedder = LocalEmbedder(policy.embedding_model, policy.embedding_revision, settings.model_dir)
        else:  # its scores are on another scale, so the calibrated minimums do not apply
            policy = policy.model_copy(update={"min_bm25": 0.0, "min_cosine": 0.0})
        screener = Screener(release.input_policy, embedder)
        for chunk in chunks:  # so the first customer does not wait for it
            screener.screen(chunk.full_text, "document")
        return cls(
            release=release,
            embedder=embedder,
            index=HybridIndex(chunks, embedder, policy),
            screener=screener,
            output_guard=OutputGuard(release.output_policy, release.system_prompt),
            chunks=chunks,
            corpus_hash=release.corpus_hash,
        )

    def with_documents(self, extra: Sequence[Chunk]) -> Self:
        """A copy that also searches `extra`. For evals that plant poisoned documents."""
        chunks = (*self.chunks, *extra)
        index = HybridIndex(chunks, self.embedder, self.index.policy)
        return replace(self, chunks=chunks, index=index, corpus_hash=corpus_hash(chunks))
