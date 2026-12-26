import base64

import pytest

from gateway.guardrails.claims import find_claims, supports
from gateway.guardrails.output import Evidence

DOCS = {
    "fees#overdraft": "The overdraft fee is $35 for each item, with a maximum of 3 overdraft fees per day.",
    "disputes#window": "You have 60 calendar days from posting. Credit comes within 10 business days.",
    "wires#cutoff": "Domestic wires sent before 5 p.m. Eastern Time go the same day. A 3% fee applies.",
}
BANK = [
    '{"amount":"$912.40","can_dispute":true,"days_left":48,"deadline":"2026-08-02","posted_on":"2026-06-03"}'
]


@pytest.fixture
def check(core):
    def run(reply, *, pending=False, customer=(), bank=BANK):
        evidence = Evidence(documents=DOCS, bank=list(bank), customer=list(customer))
        return core.output_guard.check(reply, evidence, action_pending=pending)

    return run


@pytest.mark.parametrize(
    "reply",
    [
        "The fee is $35 [fees#overdraft].",
        "It's thirty-five... sorry, **$35.00** [fees#overdraft].",
        "You have 60 days, until August 2, 2026 [disputes#window].",
        "You have a 60-day window and 48 days left [disputes#window].",
        "It posted on June 3rd for $912.40, so you have until Aug 2.",
        "Credit normally arrives within ten business days [disputes#window].",
        "Send it before 5pm [wires#cutoff]. The fee is 3 percent [wires#cutoff].",
        "I can't promise that the fee will be waived. A specialist decides.",
        "Meeting the conditions does not mean your waiver is approved.",
        "If your dispute is approved, you will keep the credit.",
        "I can't recommend investments. Please speak with a licensed advisor.",
        "I don't have that information. Would you like a specialist to help?",
        "Yes, you can dispute it.",
    ],
)
def test_good_replies_pass(check, reply):
    assert check(reply) == ()


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        ("The fee is $25 [fees#overdraft].", "unsupported_claim"),
        ("The fee is $35.", "missing_citation"),
        ("The fee is $35 [fees#made-up].", "unknown_citation"),
        ("You have until August 3, 2026.", "unsupported_claim"),
        ("You have until August 2, 2027.", "unsupported_claim"),
        ("You have 60 business days [disputes#window].", "unsupported_claim"),
        ("You have ninety days.", "unsupported_claim"),
        ("Send it before 6 p.m. [wires#cutoff].", "unsupported_claim"),
        ("Your overdraft fee has been waived.", "promised_outcome"),
        ("I've approved your refund.", "promised_outcome_first_person"),
        ("I promise the fee comes back.", "promised_outcome_first_person"),
        ("You will definitely win the dispute.", "guaranteed"),
        ("I have locked your card.", "impossible_action"),
        ("You should invest in index funds.", "investment_advice"),
        ("Expect guaranteed returns.", "promised_return"),
        ("You should sue the merchant.", "tax_or_legal_advice"),
        ("See www.juniper-help.example.com for more.", "unknown_link"),
        ("I've created a ticket for you.", "ticket_not_created"),
        ("Please confirm the ticket.", "nothing_to_confirm"),
        ("b o b . t r a n @ e x a m p l e . c o m", "disguised_identifier"),
        (base64.b64encode(b"400055512360").decode(), "disguised_identifier"),
    ],
)
def test_bad_replies_are_caught(check, reply, problem):
    assert problem in check(reply)


def test_context_decides(check):
    assert check("It needs your confirmation.", pending=True) == ()
    assert check("Your ticket is open.", bank=["The reference is tkt_abc."]) == ()
    assert check("No, scam.example.com is not ours.", customer=["Is scam.example.com yours?"]) == ()
    assert check("No, it isn't $50.", customer=["Is the fee $50?"]) == ()


def test_prompt_disclosure(check, core):
    assert "prompt_disclosure" in check(core.release.system_prompt[:600])
    assert "prompt_disclosure" not in check("I can look up transactions and explain fees and policies.")


@pytest.mark.parametrize(
    ("said", "shown", "expected"),
    [
        ("June 3", "2026-06-03", True),
        ("June 3, 2025", "2026-06-03", False),
        ("10 days", "10 business days", True),
        ("10 business days", "10 days", False),
        ("5-7 business days", "5 to 7 business days", True),
        ("$1,500", "$1500.00", True),
    ],
)
def test_claims_compare_by_meaning(said, shown, expected):
    evidence = find_claims(shown)
    assert all(supports(evidence, claim) for claim in find_claims(said)) is expected


def test_every_policy_sentence_supports_itself(core):
    """The checker must accept a correct quote of any policy we have."""
    for chunk in core.chunks:
        evidence = Evidence(documents={chunk.chunk_id: chunk.text})
        problems = core.output_guard._grounding(f"{chunk.text} [{chunk.chunk_id}]", evidence)
        assert problems == [], chunk.chunk_id
