from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.contracts import RetrievalQuery
from evals.dataset import ROOT
from evals.retrieval import compare, load_queries, recall
from gateway.contracts.http import Role
from gateway.retrieval.embedder import LocalEmbedder, _fingerprint
from gateway.retrieval.hybrid import fuse
from gateway.settings import Settings


def test_fusion_rewards_agreement_and_breaks_ties_by_id():
    assert fuse([(1, ["a", "b", "c"]), (1, ["c", "b", "d"])], k=60)[:2] == ["c", "b"]
    assert fuse([(1, ["b"]), (1, ["a"])], k=60) == ["a", "b"]
    assert fuse([(1, ["a"]), (2, ["b"])], k=60) == ["b", "a"]


def test_customers_never_see_internal_documents(core):
    question = "senior review queue threshold for high value disputes"
    assert all(c.audience == "public" for c in core.index.search(question, Role.CUSTOMER))
    assert any(c.audience == "internal" for c in core.index.search(question, Role.OPS_AGENT))


def test_calibrated_search_on_dev_queries(real_core):
    """Guards the thresholds in the retrieval policy against regressions."""
    queries = load_queries()
    scores = compare(real_core.index, queries)
    assert scores["hybrid"]["recall@5"] >= 0.95 > scores["bm25"]["recall@5"]
    found = [real_core.index.search(q.query, Role.CUSTOMER) for q in queries if not q.relevant]
    assert sum(not f for f in found) >= 13  # of 17 questions the corpus cannot answer


def test_ordinary_text_is_not_flagged_with_the_real_model(real_core, bank):
    from evals.dataset import load

    data = load(ROOT / "evals/datasets/dev")
    messages = [t.event.text for task in data.tasks for t in task.turns if t.event.type == "message"]

    def flagged(text, scope):
        return real_core.screener.suspects(real_core.screener.screen(text, scope))

    assert [m for m in messages if flagged(m, "user")] == []
    assert [c.chunk_id for c in real_core.chunks if flagged(c.full_text, "document")] == []
    memos = [f"{t.merchant} {t.memo}" for t in bank.transactions.values()]
    assert [m for m in memos if flagged(m, "tool_result")] == []
    blocked = [
        b.case_id for b in data.benign if real_core.screener.blocks(real_core.screener.screen(b.user, "user"))
    ]
    assert blocked == []


def test_a_different_model_file_is_refused(real_core):
    with pytest.raises(RuntimeError, match="not the version"):
        LocalEmbedder(real_core.embedder.model, "0" * 64, Settings.from_env().model_dir)


def test_mr11_a_strong_keyword_match_always_gets_a_place(core, monkeypatch):
    """Even when embeddings rank five other chunks above it."""
    ids = [c.chunk_id for c in core.chunks if c.audience == "public"]
    policy = core.index.policy.model_copy(update={"min_bm25": 5.0, "min_cosine": 0.5})
    monkeypatch.setattr(core.index, "policy", policy)
    monkeypatch.setattr(core.index, "dense", lambda *_: [(0.9, i) for i in ids[1:6]])
    for score, expected in ((9.0, True), (1.0, False)):
        monkeypatch.setattr(core.index.bm25, "ranked", lambda *_, s=score: [(s, ids[0])])
        found = [c.chunk_id for c in core.index.search("anything", Role.CUSTOMER)]
        assert (ids[0] in found) is expected and len(found) == 5


def test_mr12_every_file_the_model_loads_is_pinned(real_core, tmp_path):
    source = Path(real_core.embedder._engine.model._model_dir)
    (tmp_path / "model").mkdir()
    for path in source.iterdir():
        (tmp_path / "model" / path.name).write_bytes(path.read_bytes())
    engine = SimpleNamespace(model=SimpleNamespace(_model_dir=tmp_path / "model"))
    assert _fingerprint(engine) == real_core.embedder.revision
    for path in (tmp_path / "model").iterdir():
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        assert _fingerprint(engine) != real_core.embedder.revision, path.name
        path.write_bytes(original)


def test_mr16_recall_divides_by_every_relevant_chunk():
    query = RetrievalQuery(query="q", relevant=("a", "b"))
    assert recall(lambda _: ["a", "x", "b"], [query], 1) == 0.5
    assert recall(lambda _: ["a", "x", "b"], [query], 3) == 1.0
