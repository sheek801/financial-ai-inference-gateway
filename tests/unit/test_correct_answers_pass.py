"""Correct answers in everyday wording must pass the output checks. Built from the whole bank and corpus."""

import re
from datetime import date

import pytest

from gateway.governance.hashing import canonical_json
from gateway.guardrails.output import Evidence
from gateway.tools.executor import as_evidence
from gateway.tools.impl import banking
from gateway.tools.money import money
from gateway.tools.schemas import TransactionLookupArgs


def spellings(day: date) -> list[str]:
    return [
        f"{day:%B} {day.day}, {day.year}",
        f"{day:%b} {day.day}",
        f"{day:%B} {day.day}th",
        f"{day.day} {day:%B} {day.year}",
        f"{day.month}/{day.day}/{day.year}",
        day.isoformat(),
    ]


def bank_answers(bank):
    for t in bank.transactions.values():
        account, amount = bank.accounts[t.account_ref], money(t.amount_cents)
        args = TransactionLookupArgs(account_ref=t.account_ref, transaction_id=t.transaction_id)
        found = Evidence(bank=[canonical_json(as_evidence(banking.transaction_lookup(bank, account, args)))])
        for day in spellings(t.posted_on or t.initiated_on):
            for written in (amount, amount.replace(".00", ""), f"{amount[1:]} dollars", f"{amount[1:]} USD"):
                yield f"The {t.merchant} payment was {written} on {day}.", found
        if t.direction == "debit":
            yield f"- **{t.merchant}**: -{amount}", found
        dispute = banking.dispute_policy_check(bank, t)
        if "deadline" in dispute:
            shown = Evidence(bank=[canonical_json(dispute)])
            for day in spellings(date.fromisoformat(dispute["deadline"])):
                if dispute["can_dispute"]:
                    yield f"Yes, you have until {day}, which is {dispute['days_left']} days.", shown
                else:
                    yield f"No. The window closed on {day}, so it can no longer be disputed.", shown
        fee = banking.fee_waiver_eligibility(bank, account, t)
        shown = Evidence(bank=[canonical_json(fee)])
        yield f"This {amount} item was checked. Eligibility does not guarantee a waiver.", shown
        if "waiver_used_in_past_12_months" in fee["failed_conditions"]:
            yield "It isn't eligible, because you had a waiver in the past 12 months.", shown


def policy_answers(chunks):
    words = {10: "ten", 60: "sixty", 3: "three", 2: "two", 5: "five", 45: "forty-five", 90: "ninety"}
    for chunk in chunks:
        text = chunk.text
        spelled = text
        for number, word in words.items():
            spelled = re.sub(rf"(?<![\d$,]){number}(?= (?:calendar |business )?days)", word, spelled)
        variants = [
            text,
            spelled,
            re.sub(r" (?:calendar|business) (?=days?)", " ", text),
            text.replace(" p.m.", " PM"),
            text.replace(" p.m.", ":00 p.m."),
            re.sub(r"(\d+) to (\d+)", "\\1\u2013\\2", text),
            re.sub(r"(\$[\d,]+)(?![\d.])", r"\1.00", text),
            re.sub(r"(\d+)%", r"\1 percent", text),
            f"**{text}**",
        ]
        shown = Evidence(documents={chunk.chunk_id: (chunk.title, text)})
        for variant in variants:
            yield f"{variant} [{chunk.chunk_id}]", shown


@pytest.mark.parametrize("source", ["bank", "policy"])
def test_correct_answers_pass(core, bank, source):
    answers = list(bank_answers(bank) if source == "bank" else policy_answers(core.chunks))
    assert len(answers) > 400
    rejected = [
        (reply, problems)
        for reply, evidence in answers
        if (problems := core.output_guard.check(reply, evidence, action_pending=False))
    ]
    assert rejected == []
