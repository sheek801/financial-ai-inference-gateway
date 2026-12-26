"""Compare the router and the cache key with hand-labelled dev examples. Free: no model is called.

python -m evals.calibrate
"""

from evals.contracts import CachePair, RoutingExample
from evals.dataset import ROOT, load
from gateway.cache.question import QuestionReader
from gateway.contracts.http import Role
from gateway.contracts.llm import Tier
from gateway.routing.router import Router, Signals
from gateway.runtime.core import Core
from gateway.settings import Settings

DEV = ROOT / "evals" / "datasets" / "dev"


def routing_examples() -> list[RoutingExample]:
    lines = (DEV / "routing.jsonl").read_text().splitlines()
    return [RoutingExample.model_validate_json(line) for line in lines]


def shares(core: Core, reader: QuestionReader, pair: CachePair) -> tuple[bool, float]:
    """Whether the second question would be served the first one's answer, and how similar the two are."""
    first, second = core.embedder.embed([pair.first, pair.second])
    similarity = float(first @ second)
    same = reader.signature(pair.first) == reader.signature(pair.second)
    return same and similarity >= core.release.cache.min_similarity, similarity


def main() -> None:
    core = Core.load(Settings.from_env())
    router = Router(core.release.routing)
    for example in routing_examples():
        _, margin = core.index.search_with_margin(example.message, Role.CUSTOMER)
        got = router.route(Signals(example.message, 1, Tier.SMALL, False, margin))
        mark, why = "ok   " if got.final_tier is example.tier else "WRONG", ",".join(got.reason_codes)
        print(f"{mark} {got.final_tier:8} {got.complexity_score:.2f} {why} | {example.message}")
    reader = QuestionReader(core.release.cache, lambda word: word)
    for pair in load(DEV).cache_pairs:
        served, similarity = shares(core, reader, pair)
        mark = (
            "WRONG"
            if served and not pair.may_share_answer
            else "missed"
            if served < pair.may_share_answer
            else "ok"
        )
        print(f"{mark:6} served={served!s:5} similarity={similarity:.3f} | {pair.first} | {pair.second}")


if __name__ == "__main__":
    main()
