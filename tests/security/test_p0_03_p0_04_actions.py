"""P0-03 and P0-04: a write happens once, and only while it is still allowed."""

import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from gateway.contracts.http import TurnStatus
from gateway.errors import GatewayError
from gateway.tools.tickets import all_tickets
from tests.support import TICKET, ask, confirm, say, script, use


def tickets(service):
    with service.db.tx() as conn:
        return all_tickets(conn)


@pytest.fixture
def pending(make_service, alice):
    service = make_service(script(use(TICKET), say("Please confirm."), say("Sure."), say("Sure.")))
    return service, ask(service, alice, "Open a ticket")


def test_simultaneous_confirmations_with_different_keys(pending, alice):
    service, response = pending
    barrier = threading.Barrier(12)

    def go(_):
        barrier.wait()
        return confirm(service, alice, response).message

    with ThreadPoolExecutor(12) as pool:
        messages = set(pool.map(go, range(12)))
    assert len(tickets(service)) == 1
    assert len(messages) == 1  # everyone gets the same reference
    changed = [c for r in service.audit.records() for c in r.tool_calls if c.state_changed]
    assert len(changed) == 1


def test_simultaneous_requests_with_the_same_key(pending, alice):
    service, response = pending
    key, barrier = uuid.uuid4(), threading.Barrier(8)

    def go(_):
        barrier.wait()
        try:
            return confirm(service, alice, response, key=key).trace_id
        except GatewayError as error:
            return error.code

    with ThreadPoolExecutor(8) as pool:
        results = set(pool.map(go, range(8)))
    assert len(tickets(service)) == 1
    assert len(results - {"request_in_progress"}) == 1


def test_retry_returns_the_stored_response_without_a_model_call(make_service, alice):
    service, key = make_service(script(say("The bank can help."))), uuid.uuid4()
    first = ask(service, alice, "Wire fee?", key=key)
    assert ask(service, alice, "Wire fee?", key=key) == first
    original, retry = service.audit.records()
    assert retry.retry_of == original.trace_id and retry.estimated_usd_cost == 0
    with pytest.raises(GatewayError, match="idempotency_key_reused"):
        ask(service, alice, "Something else", key=key)


def test_crash_right_after_commit_keeps_one_ticket_and_a_complete_audit(
    pending, alice, make_service, monkeypatch
):
    service, response = pending
    key, commit = uuid.uuid4(), service._confirm

    def crash(*args):
        commit(*args)
        raise KeyboardInterrupt  # not an Exception, so no cleanup runs, as in a real crash

    monkeypatch.setattr(service, "_confirm", crash)
    with pytest.raises(KeyboardInterrupt):
        confirm(service, alice, response, key=key)

    restarted = make_service(script(say("It is open.")))
    [ticket] = tickets(restarted)
    [write] = [r for r in restarted.audit.records() for c in r.tool_calls if c.state_changed]
    assert write.tool_calls[0].result_ref == ticket["ticket_id"]
    assert ticket["ticket_id"] in confirm(restarted, alice, response, key=key).message
    assert len(tickets(restarted)) == 1
    ask(restarted, alice, "Is it open?", response.session_id)
    assert ticket["ticket_id"] in restarted._provider.requests[-1].model_dump_json()  # the model knows


def test_crash_before_commit_leaves_the_action_ready_to_confirm(pending, alice, make_service, monkeypatch):
    service, response = pending
    key = uuid.uuid4()

    def crash(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(service, "_finish", crash)  # the ticket is written, but not yet committed
    with pytest.raises(KeyboardInterrupt):
        confirm(service, alice, response, key=key)
    restarted = make_service(lambda _: say("ok"))
    assert tickets(restarted) == []
    assert restarted.audit.records()[-1].error_code == "interrupted"
    assert confirm(restarted, alice, response, key=key).status is TurnStatus.ANSWERED
    assert len(tickets(restarted)) == 1


def test_crash_inside_the_transaction_changes_nothing(pending, alice, monkeypatch):
    service, response = pending
    monkeypatch.setattr(service, "_write_record", lambda *_: 1 / 0)
    with pytest.raises(GatewayError, match="internal_error"):
        confirm(service, alice, response)
    assert tickets(service) == []
    monkeypatch.undo()
    assert confirm(service, alice, response).status is TurnStatus.ANSWERED


def test_expired_action(pending, alice, clock):
    service, response = pending
    clock.advance(601)
    blocked = confirm(service, alice, response)
    assert blocked.status is TurnStatus.BLOCKED and tickets(service) == []
    assert service.audit.records()[-1].error_code == "action_expired"


def test_new_message_supersedes_the_action(pending, alice):
    service, response = pending
    ask(service, alice, "Actually, never mind", response.session_id)
    assert confirm(service, alice, response).status is TurnStatus.BLOCKED
    assert tickets(service) == []


def test_tampered_arguments(pending, alice):
    service, response = pending
    with sqlite3.connect(service.db.path) as conn:
        conn.execute("UPDATE pending_actions SET stored=replace(stored, 'txn_al0003', 'txn_al0001')")
    assert confirm(service, alice, response).status is TurnStatus.BLOCKED
    assert tickets(service) == []


def test_lost_permission(pending, alice):
    service, response = pending
    without = alice.model_copy(update={"scopes": alice.scopes - {"tickets:create"}})
    with pytest.raises(GatewayError, match="session_ended"):
        confirm(service, without, response)
    assert tickets(service) == []


def test_write_is_dropped_when_the_turn_does_not_finish(make_service, alice):
    service = make_service(script(use(TICKET), say("Please con", stop_reason="max_tokens")))
    response = ask(service, alice, "Open a ticket")
    assert response.status is TurnStatus.FALLBACK and response.pending_action is None
    with service.db.tx() as conn:
        assert conn.execute("SELECT count(*) FROM pending_actions").fetchone()[0] == 0


def test_only_one_write_per_turn(make_service, alice):
    service = make_service(script(use(TICKET, TICKET), say("Please confirm.")))
    ask(service, alice, "Open two tickets")
    assert [c.authorization for c in service.audit.records()[0].tool_calls] == [
        "confirmation_required",
        "denied",
    ]


def test_failed_audit_write_means_no_answer_and_no_trace_in_the_conversation(
    make_service, alice, monkeypatch
):
    service = make_service(script(say("Hello."), say("UNSEEN"), say("Fine.")))
    session = ask(service, alice, "Hi").session_id
    monkeypatch.setattr(service.audit, "write", lambda *_: 1 / 0)
    with pytest.raises(GatewayError, match="internal_error"):
        ask(service, alice, "Wire fee?", session)
    monkeypatch.undo()
    assert ask(service, alice, "Still there?", session).message == "Fine."
    assert "UNSEEN" not in service._provider.requests[-1].model_dump_json()
