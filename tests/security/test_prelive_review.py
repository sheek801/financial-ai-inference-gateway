"""Gateway findings from the review before the first live run."""

import json
from types import SimpleNamespace as NS

import anthropic
import httpx2
import pytest

from gateway.cache.question import QuestionReader
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import Tier
from gateway.errors import ProviderError
from gateway.guardrails.pii import redact
from gateway.providers.anthropic import AnthropicProvider
from gateway.routing.router import Router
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
    assert raw not in json.loads(json.dumps(kept)) and "4111" not in kept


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
