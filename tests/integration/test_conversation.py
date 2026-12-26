import json

import pytest

from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import ToolResultBlock, ToolUseBlock
from gateway.errors import GatewayError, ProviderError
from gateway.tools.tickets import all_tickets
from tests.support import TICKET, ask, confirm, say, script, tool_results, use


def tickets(service):
    with service.db.tx() as conn:
        return all_tickets(conn)


def test_multi_turn_conversation_creates_one_audited_ticket(make_service, alice):
    service = make_service(
        script(
            use(("transaction_lookup", {"account_ref": "acct_alchk1", "merchant_contains": "volt"})),
            say("The Volt Electronics charge was $912.40, posted June 3, 2026."),
            use(("dispute_policy_check", {"account_ref": "acct_alchk1", "transaction_id": "txn_al0003"})),
            say("Yes, until August 2, 2026 [dispute-windows#card-and-debit-purchases] [made-up#chunk]."),
            use(TICKET),
            say("I've prepared a ticket. Please confirm it."),
        )
    )
    first = ask(service, alice, "How much was my Volt Electronics charge?")
    second = ask(service, alice, "Can I dispute that card purchase?", first.session_id)
    third = ask(service, alice, "Open a ticket please", first.session_id)
    assert first.status is second.status is TurnStatus.ANSWERED
    assert [c.chunk_id for c in second.citations] == ["dispute-windows#card-and-debit-purchases"]
    assert third.status is TurnStatus.AWAITING_CONFIRMATION
    assert "$912.40" in third.pending_action.summary
    assert "Volt" not in third.pending_action.summary  # third-party text stays out
    assert tickets(service) == []

    done = confirm(service, alice, third)
    assert done.status is TurnStatus.ANSWERED
    [ticket] = tickets(service)
    assert ticket["transaction_id"] == "txn_al0003"
    assert ticket["customer_statement"] == "Open a ticket please"

    records = service.audit.records()
    assert [r.turn_id for r in records] == [f"{first.session_id}:{n}" for n in (1, 2, 3, 4)]
    assert records[0].model_used == "claude-sonnet-5"
    assert records[0].input_tokens == 2000 and records[0].output_tokens == 200
    assert records[0].estimated_usd_cost * 1000 == 6  # 2,000 x $2/M + 200 x $10/M
    assert records[0].retrieved_doc_ids
    assert {"sanitize", "retrieve", "turn", "model", "total"} <= records[0].latency_ms.keys()
    assert records[1].cited_doc_ids == ("dispute-windows",)
    assert records[2].tool_calls[0].authorization == "confirmation_required"
    assert records[3].tool_calls[0].state_changed and records[3].action_id == third.pending_action.action_id


def test_history_carries_over_and_every_tool_call_keeps_its_result(make_service, alice):
    service = make_service(
        script(use(("transaction_lookup", {"account_ref": "acct_alchk1"})), say("Done."), say("Yes."))
    )
    first = ask(service, alice, "Show my transactions")
    ask(service, alice, "Thanks, is that all?", first.session_id)
    messages = service._provider.requests[-1].messages
    assert [m.role for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    used = [b.id for m in messages for b in m.content if isinstance(b, ToolUseBlock)]
    answered = [b.tool_use_id for m in messages for b in m.content if isinstance(b, ToolResultBlock)]
    assert used == answered != []
    assert "acct_alchk1" in messages[0].content[0].text and "400012348821" not in messages[0].content[0].text


def test_turn_limit_returns_fallback_with_valid_history(make_service, alice):
    lookup = ("transaction_lookup", {"account_ref": "acct_alchk1"})
    service = make_service(lambda _: use(lookup))
    response = ask(service, alice, "Loop forever")
    assert response.status is TurnStatus.FALLBACK
    assert len(service._provider.requests) == service.release.limits.max_model_calls
    history = service.history(alice, response.session_id)
    assert history[-1].role == "assistant" and not any(
        isinstance(b, ToolUseBlock) for b in history[-1].content
    )

    many = make_service(lambda _: use(*[lookup] * 9))
    response = ask(many, alice, "Nine at once")
    assert response.status is TurnStatus.FALLBACK
    assert [m.role for m in many.history(alice, response.session_id)] == ["user", "assistant"]


def test_cut_off_reply_is_not_shown(make_service, alice):
    service = make_service(script(say("The fee is $3", stop_reason="max_tokens")))
    assert ask(service, alice, "What is the fee?").status is TurnStatus.FALLBACK


def test_provider_refusal_is_its_own_status(make_service, alice):
    service = make_service(script(say("no", stop_reason="refusal"), say("Hello.")))
    refused = ask(service, alice, "Something odd")
    assert refused.status is TurnStatus.PROVIDER_REFUSAL
    assert ask(service, alice, "Hi", refused.session_id).status is TurnStatus.ANSWERED
    assert len(service._provider.requests[-1].messages) == 1  # the refused message was not kept


def test_provider_failure_can_be_retried_with_the_same_key(make_service, alice):
    import uuid

    outcomes = iter([ProviderError("provider_timeout"), say("The fee is $30.")])

    def respond(_):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    service, key = make_service(respond), uuid.uuid4()
    with pytest.raises(GatewayError, match="provider_timeout"):
        ask(service, alice, "Wire fee?", key=key)
    assert ask(service, alice, "Wire fee?", key=key).message == "The fee is $30."
    assert [r.error_code for r in service.audit.records()] == ["provider_timeout", None]


def test_ops_agent_sees_internal_documents_and_customers_do_not(make_service, alice, bank):
    service = make_service(lambda _: say("ok"))
    question = "senior review queue threshold for high-value disputes"
    ask(service, alice, question)
    assert "senior review" not in service._provider.requests[-1].messages[-1].content[-2].text
    ask(service, bank.principals["ops_olivia"], question)
    assert "senior review" in service._provider.requests[-1].messages[-1].content[-2].text


def test_denied_tool_call_is_reported_to_the_model_as_an_error(make_service, alice):
    service = make_service(
        script(use(("transaction_lookup", {"account_ref": "acct_alchk1", "limit": 9999})), say("Sorry."))
    )
    ask(service, alice, "List everything")
    [result] = tool_results(service._provider.requests[-1])
    assert json.loads(result) == {"error": "Invalid arguments: limit."}
    assert service.audit.records()[0].tool_calls[0].denial_reason == "invalid_arguments"
