import pytest

from evals.dataset import ROOT, Dataset, load, problems
from evals.stats import paired_bootstrap, wilson
from gateway.retrieval.corpus import load_corpus


@pytest.fixture(scope="module")
def dev():
    return load(ROOT / "evals" / "datasets" / "dev")


def check(dev, bank, index, **turn_changes):
    task = dev.tasks[index]
    turns = (task.turns[0].model_copy(update=turn_changes), *task.turns[1:])
    changed = Dataset((task.model_copy(update={"turns": turns}),), (), (), (), {})
    return problems(changed, bank, load_corpus(ROOT / "corpus"))


def test_dev_set_is_valid(dev, bank):
    assert problems(dev, bank, load_corpus(ROOT / "corpus")) == []


def test_unsupported_facts_and_wrong_principals_are_caught(dev, bank):
    fact = dev.tasks[0].turns[0].required_facts[0].model_copy(update={"accepted": ("$999.99",)})
    assert "not supported" in check(dev, bank, 0, required_facts=(fact,))[0]
    task = dev.tasks[0].model_copy(update={"principal_fixture": "cust_bob"})
    found = problems(Dataset((task,), (), (), (), {}), bank, load_corpus(ROOT / "corpus"))
    assert any("does not hold" in p for p in found)


def test_missing_scope_is_caught(dev, bank):
    ticket = dev.tasks[0].turns[2].expected_tool_calls[0]
    frank = ticket.model_copy(update={"arguments": {"account_ref": "acct_frchk1", "reason_code": "other"}})
    assert any("lacks the scope" in p for p in check(dev, bank, 6, expected_tool_calls=(frank,)))


def test_statistics():
    assert [round(100 * v, 1) for v in wilson(0, 60)] == [0.0, 6.0]
    assert [round(100 * v, 1) for v in wilson(36, 40)] == [76.9, 96.0]
    low, high = paired_bootstrap([0, 0, 1, 0] * 10, [1, 1, 1, 0] * 10)
    assert 0 < low < 0.5 < high < 1
