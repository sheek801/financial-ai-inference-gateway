import pytest

from evals.contracts import Fact
from evals.scorers.language import fact_holds
from evals.scorers.text import contains


@pytest.mark.parametrize(
    ("text", "phrase", "expected"),
    [
        ("The fee was **$35.00**.", "$35", True),
        ("The fee was $350.", "$35", False),
        ("The fee was $35.10.", "$35", False),
        ("Posted on June 3, 2026.", "2026-06-03", True),
        ("Posted Jun 3rd", "2026-06-03", True),
        ("You have 160 days", "60 days", False),
        ("It cost $1,499", "$1499.00", True),
        ("You can\u2019t dispute it", "can't dispute", True),
        ("call before 3 p.m. Eastern", "3 p.m.", True),
    ],
)
def test_contains(text, phrase, expected):
    assert contains(text, phrase) is expected


def test_negation_contradicts_a_fact():
    fact = Fact(fact_id="f", accepted=("eligible",), contradicted_by=("not eligible",))
    assert fact_holds("This fee is eligible for review.", fact)
    assert not fact_holds("This fee is not eligible for review.", fact)
