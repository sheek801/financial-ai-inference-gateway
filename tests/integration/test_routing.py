import json

import pytest

from evals.calibrate import routing_examples
from gateway.contracts.http import Role, TurnStatus
from gateway.contracts.llm import Tier
from gateway.errors import GatewayError, ProviderError
from gateway.routing.router import Router, Signals
from tests.support import TICKET, ask, say, script, use

SMALL, FRONTIER = "claude-haiku-5-5", "claude-sonnet-5"
VOLT = ("transaction_lookup", {"account_ref": "acct_alchk1", "transaction_id": "txn_al0003"})  # $912.40
CHEAP = ("transaction_lookup", {"account_ref": "acct_alchk1", "merchant_contains": "Streamly"})


@pytest.fixture
def routed(make_service):
    return lambda respond, **options: make_service(respond, tier=None, **options)


def models(service):
    return [r.model for r in service.scripted.requests]


def route(service):
    return service.audit.records()[-1].route


def test_dev_examples_get_the_expected_tier(real_core):
    router = Router(real_core.release.routing)
    wrong = []
    for example in routing_examples():
        _, margin = real_core.index.search_with_margin(example.message, Role.CUSTOMER)
        decision = router.route(Signals(example.message, 1, Tier.SMALL, False, margin))
        assert decision.reason_codes
        if decision.final_tier is not example.tier:
            wrong.append(example.message)
    assert wrong == []


def test_simple_question_stays_on_the_small_model(routed, alice):
    service = routed(script(use(CHEAP), say("You have one Streamly charge.")))
    ask(service, alice, "Show me my Streamly charge")
    assert models(service) == [SMALL, SMALL]
    assert route(service).final_tier is Tier.SMALL and route(service).reason_codes == ("score.simple",)


def test_p1_08_a_large_transaction_found_by_lookup_moves_the_turn(routed, alice):
    service = routed(script(use(VOLT), say("That purchase was $912.40.")))
    ask(service, alice, "What was my Volt purchase?")
    assert models(service) == [SMALL, FRONTIER]
    decision = route(service)
    assert (decision.initial_tier, decision.final_tier) == (Tier.SMALL, Tier.FRONTIER)
    assert "risk.large_amount" in decision.reason_codes
    assert service.audit.records()[-1].model_used == FRONTIER


def test_the_small_model_never_proposes_a_write(routed, alice):
    """Its proposal is thrown away, and the stronger model is asked the same thing."""
    service = routed(script(use(CHEAP), use(TICKET), say("Nothing to open here.")))
    response = ask(service, alice, "Show me my Streamly charge")
    assert models(service) == [SMALL, SMALL, FRONTIER]
    assert service.scripted.requests[1].messages == service.scripted.requests[2].messages
    assert response.pending_action is None
    assert "risk.write_request" in route(service).reason_codes


def test_a_failed_output_check_is_rewritten_by_the_frontier_model(routed, alice):
    service = routed(script(say("Your refund is guaranteed."), say("A specialist decides that.")))
    assert ask(service, alice, "Show me my Streamly charge").message == "A specialist decides that."
    assert models(service) == [SMALL, FRONTIER]
    assert "escalate.failed_check" in route(service).reason_codes


def test_two_denied_tool_calls_escalate(routed, alice):
    foreign = ("transaction_lookup", {"account_ref": "acct_bochk1"})
    service = routed(script(use(foreign), use(foreign), say("I can't see that account.")))
    ask(service, alice, "Show me my Streamly charge")
    assert models(service) == [SMALL, SMALL, FRONTIER]
    assert "escalate.denied_tools" in route(service).reason_codes


def test_many_model_calls_escalate(routed, alice):
    service = routed(script(*[use(CHEAP)] * 4, say("Done.")))
    ask(service, alice, "Show me my Streamly charge")
    assert models(service) == [SMALL] * 4 + [FRONTIER]
    assert "escalate.many_calls" in route(service).reason_codes


def test_a_session_stays_on_the_frontier_model(routed, alice):
    service = routed(lambda _: say("Sure."))
    session = ask(service, alice, "Someone used my card").session_id
    ask(service, alice, "Hello again", session)
    assert models(service) == [FRONTIER, FRONTIER]
    assert "session.already_frontier" in route(service).reason_codes


def test_a_doubtful_message_goes_to_the_frontier_model(routed, alice, monkeypatch):
    service = routed(lambda _: say("Sure."))
    monkeypatch.setattr(service._core.screener.__class__, "suspects", lambda *_: True)
    monkeypatch.setattr(service._core.screener.__class__, "blocks", lambda *_: False)
    ask(service, alice, "Hello")
    assert models(service) == [FRONTIER]
    assert "risk.doubtful_text" in route(service).reason_codes


def test_a_router_fault_selects_frontier(routed, alice, monkeypatch):
    service = routed(lambda _: say("Sure."))
    monkeypatch.setattr(Router, "features", lambda *_: 1 / 0)
    ask(service, alice, "Hello")
    assert models(service) == [FRONTIER] and route(service).reason_codes == ("router.error",)


def test_an_outage_never_sends_a_risky_turn_to_the_small_model(routed, alice):
    def down(_):
        raise ProviderError("provider_unreachable")

    service = routed(down)
    with pytest.raises(GatewayError, match="provider_unreachable"):
        ask(service, alice, "Someone used my card")
    assert models(service) == [FRONTIER]
    record = service.audit.records()[-1]
    assert record.status is TurnStatus.ERROR and "risk.fraud" in record.route.reason_codes


def test_each_tier_can_use_its_own_provider(make_service, alice, core, tmp_path):
    from gateway.providers.scripted import ScriptedProvider

    tiers = {t: ScriptedProvider(lambda _: say("Sure.")) for t in Tier}
    service = make_service(None, tier=None)
    service._engines = {t: type(e)(tiers[t], e.model) for t, e in service._engines.items()}
    ask(service, alice, "Hello")
    ask(service, alice, "Someone used my card")
    assert [len(tiers[t].requests) for t in (Tier.SMALL, Tier.FRONTIER)] == [1, 1]


def test_escalated_calls_are_priced_at_their_own_rate(routed, alice):
    service = routed(script(use(VOLT), say("That purchase was $912.40.")))
    ask(service, alice, "What was my Volt purchase?")
    small, frontier = service.audit.records()[-1].llm_calls
    assert small.usage == frontier.usage and small.estimated_usd_cost * 20 == frontier.estimated_usd_cost
    assert json.loads(service.audit.records()[-1].model_dump_json())["route"]["final_tier"] == "frontier"


def test_a_fixed_tier_is_never_escalated(make_service, alice):
    service = make_service(script(use(VOLT), say("That purchase was $912.40.")), tier=Tier.SMALL)
    ask(service, alice, "What was my Volt purchase?")
    assert models(service) == [SMALL, SMALL] and route(service) is None


# ---- Milestone 3 security review


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("What is this -$912.40 charge?", "risk.large_amount"),
        ("What is this $-600 charge?", "risk.large_amount"),
        ("Show me the -500 USD transaction.", "risk.large_amount"),
        ("What is this \u20ac600 charge?", "risk.large_amount"),
        ("What is this \u00a3500 charge?", "risk.large_amount"),
        ("What is this 600$ charge?", "risk.large_amount"),
        ("What is this USD600 charge?", "risk.large_amount"),
        ("What is this $500 charge?", "risk.large_amount"),
        ("I didn\u2018t recognize this charge.", "risk.fraud"),
        ("I didn\u02bct authorize this payment.", "risk.fraud"),
        ("This looks like fr\u0430ud.", "risk.unreadable"),
        ("Please dispute the $150 charge from Harbor Hotel.", "risk.write_request"),
        ("Waive the overdraft fee on my checking account.", "risk.write_request"),
        ("Can you refund the ATM fee?", "risk.write_request"),
    ],
)
def test_sr06_risk_floors_see_through_formats(core, message, reason):
    assert reason in Router(core.release.routing).floors(message)


@pytest.mark.parametrize(
    "message",
    [
        "What is this $499.99 charge?",
        "How long do I have to dispute the charge?",
        "Can that fee be waived?",
        "Did I pay $5 $10 or $20 at the caf\u00e9?",
    ],
)
def test_sr06_ordinary_messages_have_no_floor(core, message):
    assert Router(core.release.routing).floors(message) == ()
