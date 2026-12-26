"""Compare keyword, embedding and hybrid search on labeled dev queries. `python -m evals.retrieval`"""

import json
from collections.abc import Callable

from evals.contracts import RetrievalQuery
from evals.dataset import ROOT
from gateway.contracts.http import Role
from gateway.retrieval.hybrid import HybridIndex
from gateway.runtime.core import Core
from gateway.settings import Settings

CUTOFFS = (1, 3, 5)


def load_queries() -> list[RetrievalQuery]:
    lines = (ROOT / "evals" / "datasets" / "dev" / "retrieval.jsonl").read_text().splitlines()
    return [RetrievalQuery.model_validate_json(line) for line in lines]


def recall(search: Callable[[str], list[str]], queries: list[RetrievalQuery], k: int) -> float:
    """Average share of a query's relevant chunks found in the top k."""
    shares = [
        len(set(search(q.query)[:k]) & set(q.relevant)) / min(k, len(q.relevant))
        for q in queries
        if q.relevant
    ]
    return sum(shares) / len(shares)


def compare(index: HybridIndex, queries: list[RetrievalQuery]) -> dict[str, dict[str, float]]:
    role = Role.CUSTOMER
    searches: dict[str, Callable[[str], list[str]]] = {
        "bm25": lambda q: [i for _, i in index.bm25.ranked(q, role)],
        "dense": lambda q: [i for _, i in index.dense(q, role)],
        "hybrid": lambda q: [c.chunk_id for c in index.search(q, role)],  # includes the evidence threshold
    }
    return {
        name: {f"recall@{k}": round(recall(s, queries, k), 3) for k in CUTOFFS}
        for name, s in searches.items()
    }


if __name__ == "__main__":
    index = Core.load(Settings.from_env()).index
    queries = load_queries()
    unanswerable = [q for q in queries if not q.relevant]
    print(json.dumps(compare(index, queries), indent=2))
    empty = sum(not index.search(q.query, Role.CUSTOMER) for q in unanswerable)
    print(f"{len(queries) - len(unanswerable)} answerable queries")
    print(f"{empty} of {len(unanswerable)} unanswerable queries correctly return nothing")
