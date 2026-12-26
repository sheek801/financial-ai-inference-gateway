import pytest

from evals.dataset import ROOT
from evals.retrieval import compare, load_queries
from gateway.contracts.http import Role
from gateway.retrieval.embedder import LocalEmbedder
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
