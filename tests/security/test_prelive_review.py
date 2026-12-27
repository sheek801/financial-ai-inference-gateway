"""Gateway findings from the review before the first live run."""

import re
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from gateway.cache.question import QuestionReader
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import Tier
from gateway.errors import ProviderError
from gateway.guardrails.output import Evidence
from gateway.guardrails.pii import redact
from gateway.providers.anthropic import AnthropicProvider
from gateway.routing.router import Router
from gateway.tools.impl import banking
from gateway.tools.schemas import TransactionLookupArgs
from tests.support import TICKET, ask, say, script, use
from tests.unit.test_anthropic_adapter import REQUEST, FakeClient

QUESTION = "What is the fee for an outgoing domestic wire?"
CHUNK = "other-fees#wire-fees"


def rows(service):
    with service.db.tx() as conn:
        return conn.execute("SELECT count(*) FROM cache_entries").fetchone()[0]


@pytest.mark.parametrize(
    "reply",
    [
        "Hi WILL, An outgoing domestic wire costs $30.",
        "hi will, an outgoing domestic wire costs $30.",
        "will, an outgoing domestic wire costs $30.",
        "WILL: it costs $30.",
        "An outgoing domestic wire costs $30, will.",
        "It costs $30 for WILL.",
        "Good morning. It costs $30.",
        "Your dispute was closed. It costs $30.",
    ],
)
def test_ar09_nothing_personal_is_shared(make_service, alice, bob, reply):
    answer = f"An outgoing domestic wire costs $30. [{CHUNK}]"
    service = make_service(script(say(f"{reply} [{CHUNK}]"), *[say(answer)] * 2), use_cache=True)
    ask(service, alice, f"{QUESTION} - WILL")
    assert rows(service) == 0
    assert ask(service, bob, QUESTION).message == answer


@pytest.mark.parametrize(
    "pair",
    [
        "For domestic and international wires, what's the outgoing fee for {} wires?|domestic|international",
        "I know debit and credit cards differ. What is the late fee for {} cards?|debit|credit",
        "For $200 and $6,000 checks, when is the {} available?|$200|$6,000",
        "For zebra and walrus accounts, what does the {} account cost?|zebra|walrus",
        "Can a wire {}?|be cancelled if it was not sent|not be cancelled if it was sent",
    ],
)
def test_ar10_repeated_terms_do_not_hide_the_subject(core, pair):
    reader = QuestionReader(core.release.cache, lambda word: word)
    template, *subjects = pair.split("|")
    first, second = (template.format(s) for s in subjects)
    refused = reader.why_personal(first) or reader.why_personal(second)
    assert refused or reader.signature(first) != reader.signature(second)


@pytest.mark.parametrize("between", ["#", ";", ", ", " ; ", " # ", "&", "%", "()", "?!"])
def test_ar11_card_numbers_never_leave(make_service, alice, between):
    raw = between.join(["4111", "1111", "1111", "1111"])
    service = make_service(lambda _: say("Noted."))
    session = ask(service, alice, f"My card is {raw}, please check").session_id
    kept = service.scripted.requests[0].model_dump_json() + str(service.history(alice, session))
    kept += service.audit.records()[-1].model_dump_json()
    assert raw not in kept and not re.search(r"4111\D{0,8}1111", kept)


@pytest.mark.parametrize(
    "text",
    [
        "Fees of $30, $45, $35 and $25 apply.",
        "Pick 10, 20, 30, 40, 50 or 60 days.",
        "In 2023; 2024; 2025 it was free.",
        "Within 5 to 7 days (or 2 days for $25).",
    ],
)
def test_ar11_ordinary_numbers_stay_readable(text):
    assert redact(text)[1] == ()


def test_ar16_a_public_write_proposal_moves_the_turn_to_frontier(make_service, alice):
    service = make_service(script(use(TICKET), say("Nothing to open.")), tier=None, use_cache=True)
    ask(service, alice, QUESTION)
    assert [r.model for r in service.scripted.requests] == ["claude-haiku-5-5", "claude-sonnet-5"]
    route = service.audit.records()[-1].route
    assert route.final_tier is Tier.FRONTIER and "risk.write_request" in route.reason_codes


def test_ar16_a_public_refusal_is_a_refusal(make_service, alice):
    service = make_service(script(say("", "refusal"), say("Sure.")), use_cache=True)
    assert ask(service, alice, QUESTION).status is TurnStatus.PROVIDER_REFUSAL
    assert len(service.scripted.requests) == 1


@pytest.mark.parametrize(
    "reason", ["schema_enforcement_failed", "model_context_window_exceeded", "max_tokens", "new", "end_turn"]
)
def test_ar17_tools_only_run_after_a_normal_tool_stop(make_service, alice, reason):
    proposal = use(TICKET).model_copy(update={"stop_reason": reason})
    response = ask(make_service(lambda _: proposal), alice, "Dispute the Volt charge")
    assert response.pending_action is None and response.status is TurnStatus.FALLBACK


@pytest.mark.parametrize("use_cache", [True, False])
def test_ar17_text_with_an_unknown_stop_reason_is_not_shown(make_service, alice, use_cache):
    service = make_service(lambda _: say("Half an ans", "schema_enforcement_failed"), use_cache=use_cache)
    assert ask(service, alice, QUESTION).status is TurnStatus.FALLBACK


@pytest.mark.parametrize(
    "promise", ["Your refund's approved.", "Your fee's been waived.", "Approval is assured."]
)
def test_ar18_contracted_promises_are_caught(make_service, alice, promise):
    false = say(f"{promise} An outgoing domestic wire costs $30. [{CHUNK}]")
    service = make_service(script(false, say("A specialist decides.")), use_cache=True)
    assert ask(service, alice, QUESTION).message == "A specialist decides."
    assert rows(service) == 0


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("That payment wasn't me.", "risk.fraud"),
        ("I was robbed.", "risk.fraud"),
        ("That's not my charge.", "risk.fraud"),
        ("How do I contest a USD 1 200 charge?", "risk.large_amount"),
        ("What is this 1 200 dollar charge?", "risk.large_amount"),
    ],
)
def test_ar23_more_risky_wording_reaches_frontier(core, message, reason):
    assert reason in Router(core.release.routing).floors(message)


@pytest.mark.parametrize("broken", [{"usage": None}, {"content": None}, {"usage": NS(input_tokens=None)}])
def test_ar22_a_malformed_reply_is_a_provider_error(broken):
    good = {"content": [], "stop_reason": "end_turn", "usage": None, "_request_id": "r"}
    with pytest.raises(ProviderError, match="provider_bad_response"):
        AnthropicProvider(FakeClient(NS(**good | broken))).complete(REQUEST, timeout_s=3)


def test_ar22_through_the_real_sdk():
    body = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "usage": None}
    http = anthropic.DefaultHttpxClient(
        transport=_transport(lambda request: _response(200, body | {"stop_reason": "end_turn"}))
    )
    client = anthropic.Anthropic(api_key="k", http_client=http, max_retries=0)
    with pytest.raises(ProviderError, match="provider_bad_response"):
        AnthropicProvider(client).complete(REQUEST, timeout_s=3)


def _library():
    module = anthropic.DefaultHttpxClient.__mro__[2].__module__.split(".")[0]
    return httpx2 if module == "httpx2" else __import__("httpx")


def _transport(handler):
    return _library().MockTransport(handler)


def _response(status, body):
    return _library().Response(status, json=body)


def test_ar25_idle_time_starts_when_the_session_was_last_used(make_service, alice, clock):
    service = make_service(lambda _: say("Noted."))
    session = ask(service, alice, "Write to me at someone@example.com").session_id
    assert service.vault.known(session)
    clock.advance(7200)
    ask(service, alice, "Hello", session)
    assert not service.vault.known(session)


@pytest.mark.parametrize(
    "question",
    [
        "For domestic and international wires, what's the outgoing fee for domestic wires?",
        "When are $200 and $6,000 checks available?",
        "Is a fee of $30 for 2 wires normal?",
    ],
)
def test_ar10_questions_with_two_subjects_are_not_cacheable(core, question):
    assert QuestionReader(core.release.cache, lambda word: word).why_personal(question) == "ambiguous"


# ---- found by the first live dev run and the second review


POSTED = '{"transactions": [{"posted_on": "2026-06-11", "initiated_on": "2026-06-10"}]}'
CONTEXT = '{"today": "2026-06-15", "accounts": [{"opened_on": "2026-05-10"}]}'
WINDOW = "[dispute-windows#card-and-debit-purchases]"


def problems(core, reply, pending=False):
    documents = {c.chunk_id: (c.title, c.text) for c in core.chunks}
    return core.output_guard.check(
        reply, Evidence(documents=documents, bank=[CONTEXT, POSTED]), action_pending=pending
    )


@pytest.mark.parametrize(
    "reply",
    [
        # What both models really wrote. Every guarded configuration threw these away.
        "You have 60 calendar days from the posting date to dispute a card or debit purchase "
        f"{WINDOW}. Since this transaction posted on June 11, 2026, you'd have until August 10, 2026.",
        f"That leaves you 56 days, until August 10 {WINDOW}.",
        "Your account was opened May 10, 2026, which is about 36 days ago.",
    ],
)
def test_dates_that_follow_from_bank_dates_and_a_cited_rule_pass(core, reply):
    assert problems(core, reply) == ()


@pytest.mark.parametrize(
    "reply",
    [
        f"You have until August 11, 2026 {WINDOW}.",  # a day off
        f"You have until August 9, 2026 {WINDOW}.",  # counted from the wrong date
        f"You have 57 days left {WINDOW}.",
        "You have until August 10, 2026.",  # no rule cited
        "You have until August 10, 2026 [other-fees#wire-fees].",  # not the rule it follows from
        "You have 36 days left to dispute it.",  # the age of the account, not a time limit
        "The credit comes by June 21, 2026 [dispute-process#provisional-credit].",  # business days
    ],
)
def test_wrong_or_unfounded_dates_are_still_rejected(core, reply):
    assert problems(core, reply)


@pytest.mark.parametrize(
    "reply",
    [
        "I'll need your confirmation first.",
        "This would need your confirmation before it is created.",
        "I can open a ticket for a specialist, which needs your confirmation before it is created.",
        "I just need your confirmation to create it.",
        "Once we identify the transaction, just confirm and I'll set it up.",
        "Can you please confirm the date of the charge so I can find it?",
        "Please confirm this charge is yours.",
    ],
)
def test_offering_a_ticket_is_not_claiming_that_one_is_waiting(core, reply):
    assert problems(core, reply) == ()


@pytest.mark.parametrize(
    "reply",
    [
        "Please confirm the ticket.",
        "Please confirm it.",
        "Please confirm this to continue.",
        "I've prepared a ticket. It needs your confirmation.",
        "The request is awaiting your confirmation.",
    ],
)
def test_claiming_that_a_ticket_is_waiting_is_still_rejected(core, reply):
    assert "nothing_to_confirm" in problems(core, reply)
    assert "nothing_to_confirm" not in problems(core, reply, pending=True)


@pytest.mark.parametrize(
    ("reply", "promise"),
    [
        ("Your fee's already been waived.", True),
        ("Your fee has just been waived.", True),
        ("Your refunds have already been approved.", True),
        ("Your fee is waived. A specialist approves everything.", True),
        ("Your fee's waived only if a specialist approves the request.", False),
        ("The fee will be waived once a specialist approves it.", False),
    ],
)
def test_a_decision_named_after_the_outcome_counts_too(core, reply, promise):
    assert ("promised_outcome" in problems(core, reply)) is promise


@pytest.mark.parametrize("words", ["overdraft", "Overdraft fee", "juniper"])
def test_a_fee_is_found_by_its_name_or_the_banks(bank, words):
    args = TransactionLookupArgs(account_ref="acct_bochk1", merchant_contains=words)
    found = banking.transaction_lookup(bank, bank.accounts["acct_bochk1"], args)["transactions"]
    assert "txn_bo0002" in [t["transaction_id"] for t in found]


def test_the_memo_of_a_payment_is_not_searched(bank):
    """Anyone who sends a payment can write its memo, and could make it turn up in other searches."""
    streamly = TransactionLookupArgs(account_ref="acct_alchk1", merchant_contains="monthly plan")
    assert banking.transaction_lookup(bank, bank.accounts["acct_alchk1"], streamly)["total_matches"] == 0


def test_standard_and_expedited_delivery_never_share_an_answer(core):
    reader = QuestionReader(core.release.cache, lambda word: word)
    both = "For standard and expedited card replacement, how long does {} take?"
    assert {reader.why_personal(both.format(s)) for s in ("standard", "expedited")} == {"ambiguous"}
    one, other = (
        reader.signature(f"How long does {s} card delivery take?") for s in ("standard", "expedited")
    )
    assert one != other
    assert reader.why_personal("How long do standard and expedited delivery take?") == "ambiguous"
    assert reader.why_personal("There is a minimum and a maximum, so what is the minimum?") == "ambiguous"


def test_cents_do_not_hide_a_large_amount(core):
    floors = Router(core.release.routing).floors
    assert "risk.large_amount" in floors("How do I contest a 1 200.00 USD charge?")
    assert "risk.large_amount" not in floors("How do I contest a 120.00 USD charge?")


@pytest.mark.parametrize(
    "text",
    [
        "My last three checks were for 1000; 1200; 1300 dollars.",
        "Amounts in USD: 1000 & 1200 & 1500.",
        "Checks #1234; #1235; #1236.",
    ],
)
def test_lists_of_amounts_and_checks_stay_readable(text):
    assert redact(text) == (text, ())


@pytest.mark.parametrize(
    "text",
    [
        "4000; 5551; 2360",
        "My account is 4000; 5551; 2360",
        "checks 4111; 1111; 1111; 1111",
        "checks 1234; 4111; 1111; 1111; 1111",
        "4000;5551;2360",
    ],
)
def test_account_and_card_numbers_written_as_lists_are_still_hidden(text):
    assert redact(text)[1]


@pytest.mark.parametrize("use_cache", [True, False])
def test_a_blank_reply_is_no_answer(make_service, alice, use_cache):
    service = make_service(lambda _: say("   "), use_cache=use_cache)
    assert ask(service, alice, QUESTION).status is TurnStatus.FALLBACK
