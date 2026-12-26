import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from gateway.contracts.http import Role
from gateway.governance.hashing import sha256_json
from gateway.retrieval.corpus import Chunk, corpus_hash

_VERSION = "bm25-okapi/1"
_STOPWORDS = frozenset(
    (
        "a an and are as at be but by can could did do does for from had has have how i if in into "
        "is it its me my of on or our out please so than that the their them then there they this "
        "to was we were what when where which who will with would you your "
    ).split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [re.sub(r"(?<=[a-z]{3})(?:ies|es|s)$", "", w) for w in words if w not in _STOPWORDS]


class Bm25Index:
    """Keyword search. Filters by role before ranking, so hidden documents cannot influence results."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.content_hash = sha256_json([_VERSION, corpus_hash(chunks), sorted(_STOPWORDS)])
        self._by_role: dict[Role, tuple[list[Chunk], list[set[str]], BM25Okapi]] = {}
        for role in Role:
            visible = [c for c in chunks if c.visible_to(role)]
            tokens = [tokenize(f"{c.title} {c.heading} {c.text}") for c in visible]
            self._by_role[role] = (visible, [set(t) for t in tokens], BM25Okapi(tokens))

    def search(self, query: str, role: Role, limit: int = 5) -> list[Chunk]:
        chunks, vocabularies, index = self._by_role[role]
        terms = tokenize(query)
        if not terms:
            return []
        ranked = sorted(
            (
                (-score, chunk.chunk_id, chunk)
                for score, vocabulary, chunk in zip(
                    index.get_scores(terms), vocabularies, chunks, strict=True
                )
                if vocabulary.intersection(terms)
            ),
            key=lambda row: row[:2],
        )
        return [chunk for _, _, chunk in ranked[:limit]]
