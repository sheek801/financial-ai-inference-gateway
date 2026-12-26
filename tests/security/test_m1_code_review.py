"""Regression tests for the Milestone 1 code review. Names carry the finding IDs from docs/ARCHITECTURE.md."""

import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from gateway.contracts.http import ChatRequest, TurnStatus
from gateway.contracts.llm import LLMResponse, TextBlock, TokenUsage, ToolUseBlock, VendorBlock
from gateway.errors import GatewayError
from gateway.guardrails.pii import redact
from gateway.retrieval.corpus import Chunk
from gateway.runtime.agent import Deadline
from gateway.tools.tickets import all_tickets
from tests.support import TICKET, USAGE, ask, confirm, say, script, use

CARD = "4111 1111 1111 1111"
RAW_CARD = CARD.replace(" ", "")


def tickets(service):
    with service.db.tx() as conn:
        return all_tickets(conn)


def everywhere(service) -> str:
    """Everything stored or sent, as text."""
    parts = [r.model_dump_json() for r in service.scripted.requests]
    for path in (service.db.path, service.db.path.with_name("checkpoints.db")):
        conn = sqlite3.connect(path)
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for row in conn.execute(f"SELECT * FROM {table}"):
                parts += [v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v) for v in row]
        conn.close()
    return "\n".join(parts)


# ---- CR-01 a stored response is account data


@pytest.mark.parametrize("end_session_first", [False, True])
def test_cr01_retry_after_losing_access_returns_nothing(make_service, alice, end_session_first):
    service, key = make_service(script(say("You asked about Volt."))), uuid.uuid4()
    first = ask(service, alice, "Volt?", key=key)
    reduced = alice.model_copy(update={"account_refs": frozenset()})
    if end_session_first:
        with pytest.raises(GatewayError, match="session_ended"):
            ask(service, reduced, "more", first.session_id)
    with pytest.raises(GatewayError, match="session_ended"):
        ask(service, reduced, "Volt?", key=key)
    assert ask(service, alice, "Volt?", key=key) == first


# ---- CR-02 and CR-16 identifiers next to other numbers


@pytest.mark.parametrize("identifier", [CARD, "4000-1234-8821", "123-45-6789", "415-555-0132", "9" * 20])
@pytest.mark.parametrize("neighbour", ["2026-06-03", "06/05/2026", "$912.40", "20", "txn_al0003"])
@pytest.mark.parametrize("order", ["{0} {1}", "{1} {0}"])
def test_cr02_neighbouring_numbers_do_not_hide_an_identifier(identifier, neighbour, order):
    redacted, kinds = redact(order.format(neighbour, identifier))
    assert kinds
    assert redacted.replace(neighbour, "").count("REDACTED") == 1
    assert neighbour in redacted  # and the neighbour is kept
    assert not any(ch.isdigit() for ch in redacted.replace(neighbour, "", 1))


def test_cr02_date_then_card_reaches_nothing(make_service, alice):
    service = make_service(script(use(TICKET), say("Please confirm.")))
    confirm(service, alice, ask(service, alice, f"Open ticket 2026-06-03 {CARD}"))
    assert "2026-06-03 [CARD REDACTED]" in tickets(service)[0]["customer_statement"]
    assert CARD not in everywhere(service)


def test_cr16_account_number_followed_by_an_amount_stays_usable(make_service, alice):
    service = make_service(script(say("ok")))
    ask(service, alice, "Move from account 4000 1234 8821 20 dollars")
    assert service.audit.records()[0].user_message_redacted == "Move from account <ACCT_1> 20 dollars"


def test_very_long_digit_input_is_handled_quickly():
    started = time.perf_counter()
    assert redact("1 23 " * 1600)[1]
    redact("4111 1111 1111 1111 " * 400)
    assert time.perf_counter() - started < 2


# ---- CR-03 every part of a model reply is checked before it goes back to the model


def test_cr03_pii_in_any_part_of_a_reply_goes_nowhere(make_service, alice):
    lookup = {
        "account_ref": "acct_alchk1",
        "merchant_contains": "x@example.com",
        "min_amount_cents": int(RAW_CARD),
    }
    reply = LLMResponse(
        content=(
            TextBlock(text="SSN 123-45-6789"),
            ToolUseBlock(id="toolu_987654321", name="transaction_lookup", input=lookup),
            ToolUseBlock(id="t2", name="400055512360", input={"a@example.org": 7}),
            ToolUseBlock(id="t3", name="transaction_lookup", input={"account_ref": ["v2@example.org"]}),
            VendorBlock(vendor="anthropic", data={"text": "v@example.org"}),
        ),
        stop_reason="tool_use",
        usage=USAGE,
    )
    service = make_service(script(reply, say("SSN 123​-45-6789"), say("ok")))
    response = ask(service, alice, "hello")
    ask(service, alice, "next", response.session_id)
    assert response.message == "SSN [SSN REDACTED]"
    leaks = ["123-45-6789", "123​-45", "x@example.com", RAW_CARD, "987654321", "400055512360", "example.org"]
    seen = everywhere(service)
    assert [leak for leak in leaks if leak in seen] == []
    assert [c.denial_reason for c in service.audit.records()[0].tool_calls] == [
        "invalid_arguments",
        "unknown_tool",
        "invalid_arguments",
    ]


# ---- CR-04 documents and citations


def test_cr04_pii_in_a_document_goes_nowhere(make_service, alice, monkeypatch):
    service = make_service(script(say("See [doc#intro].")))
    planted = Chunk("doc#intro", "doc", "Contact x@example.com", "SSN 123-45-6789", f"Card {CARD}", "public")
    planted_too = replace(planted, chunk_id=f"doc#{RAW_CARD}")
    monkeypatch.setattr(service._core.index, "search_with_margin", lambda *_: ([planted, planted_too], 0.1))
    response = ask(service, alice, "read it")
    assert response.citations[0].title == "Contact [EMAIL REDACTED]"
    seen = everywhere(service)
    assert [v for v in ("x@example.com", "123-45-6789", CARD, RAW_CARD) if v in seen] == []


# ---- CR-05 masking and unverified IDs


def test_cr05_masked_email_and_unknown_ids_do_not_leak(make_service, alice):
    service = make_service(script(say("I'll use <EMAIL_1>.")))
    response = ask(service, alice, f"use a@{RAW_CARD}.example")
    assert response.message == "I'll use a***@***."
    key = uuid.UUID(f"{RAW_CARD}{RAW_CARD}")
    request = ChatRequest(
        session_id=response.session_id, confirm_action_id=f"act_abcdef{RAW_CARD}", idempotency_key=key
    )
    with pytest.raises(GatewayError, match="action_not_found"):
        service.handle(alice, request)
    assert service.audit.records()[-1].action_id is None
    assert RAW_CARD not in everywhere(service).replace("-", "")


# ---- CR-06 the user gets what the summary said


def test_cr06_changed_bank_data_cancels_the_action(make_service, alice, bank):
    pending = ask(make_service(script(use(TICKET), say("Confirm?"))), alice, "ticket")
    changed = replace(bank.transactions["txn_al0003"], amount_cents=123)
    new_bank = replace(bank, transactions={**bank.transactions, "txn_al0003": changed})
    restarted = make_service(lambda _: say("ok"), bank=new_bank)
    assert confirm(restarted, alice, pending).status is TurnStatus.BLOCKED
    assert tickets(restarted) == [] and restarted.audit.records()[-1].error_code == "action_changed"


def test_cr06_swapped_and_edited_rows_are_refused(make_service, alice):
    other = ("create_escalation_ticket", {"account_ref": "acct_alsav1", "reason_code": "other"})
    service = make_service(script(use(TICKET), say("Confirm?"), use(other), say("Confirm?")))
    first, second = ask(service, alice, "first"), ask(service, alice, "second")
    with service.db.tx() as conn:
        conn.execute(
            "UPDATE pending_actions SET stored=(SELECT stored FROM pending_actions WHERE action_id=?) "
            "WHERE action_id=?",
            (second.pending_action.action_id, first.pending_action.action_id),
        )
        conn.execute(
            "UPDATE pending_actions SET stored=replace(stored, '2026-06-15T15:10', '2099-06-15T15:10') "
            "WHERE action_id=?",
            (second.pending_action.action_id,),
        )
    assert confirm(service, alice, first).status is TurnStatus.BLOCKED
    assert confirm(service, alice, second).status is TurnStatus.BLOCKED
    assert tickets(service) == []


# ---- CR-07 the audit never claims a write that was rolled back


@pytest.mark.parametrize("table", ["tickets", "audit", "sessions"])
def test_cr07_rolled_back_write_is_not_audited_as_done(make_service, alice, table):
    service = make_service(script(use(TICKET), say("Confirm?")))
    pending = ask(service, alice, "ticket")
    event = "UPDATE" if table == "sessions" else "INSERT"
    condition = "WHEN NEW.record LIKE '%tkt_%'" if table == "audit" else ""
    with service.db.tx() as conn:
        conn.execute(
            f"CREATE TRIGGER fail BEFORE {event} ON {table} {condition} BEGIN SELECT RAISE(ABORT, 'x'); END"
        )
    with pytest.raises(GatewayError, match="internal_error"):
        confirm(service, alice, pending)
    last = service.audit.records()[-1]
    assert last.status is TurnStatus.ERROR and last.tool_calls == ()
    assert tickets(service) == []
    with service.db.tx() as conn:
        conn.execute("DROP TRIGGER fail")
    assert confirm(service, alice, pending).status is TurnStatus.ANSWERED
    assert len(tickets(service)) == 1


# ---- CR-08 a turn that did not finish never happened


def test_cr08_crashed_turn_is_absent_after_a_restart(make_service, alice, monkeypatch):
    service = make_service(script(say("Hello."), say("UNSEEN")))
    session, key = ask(service, alice, "first").session_id, uuid.uuid4()

    def crash(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(service, "_finish", crash)
    with pytest.raises(KeyboardInterrupt):
        ask(service, alice, "second", session, key=key)

    restarted = make_service(script(say("Seen.")))
    assert restarted.audit.records()[-1].error_code == "interrupted"
    assert ask(restarted, alice, "second", session, key=key).message == "Seen."
    texts = [m.content[-1].text for m in restarted.history(alice, session)]
    assert texts == ["first", "Hello.", "second", "Seen."]


def test_cr08_waiting_request_never_sees_a_failed_reply(make_service, alice, monkeypatch):
    service = make_service(script(say("Hello."), say("UNSEEN"), say("Final.")))
    session = ask(service, alice, "first").session_id
    failing, proceed = Event(), Event()
    record_failure, finish = service._record_failure, service._finish

    def slow_failure(*args):
        failing.set()
        proceed.wait(5)
        record_failure(*args)

    def broken_finish(conn, req, *rest):
        if req.trace.user_message_redacted == "second":
            raise RuntimeError
        finish(conn, req, *rest)

    monkeypatch.setattr(service, "_record_failure", slow_failure)
    monkeypatch.setattr(service, "_finish", broken_finish)
    with ThreadPoolExecutor(1) as pool:
        failed = pool.submit(ask, service, alice, "second", session)
        assert failing.wait(5)
        assert ask(service, alice, "third", session).message == "Final."
        proceed.set()
        assert isinstance(failed.exception(), GatewayError)
    assert "UNSEEN" not in service.scripted.requests[-1].model_dump_json()


# ---- CR-14 authenticated requests that fail early are audited


def test_cr14_early_failures_are_audited(make_service, alice, monkeypatch):
    service = make_service(script(say("Hi."), say("Hi.")))

    def broken(*_):
        raise sqlite3.OperationalError("busy")

    monkeypatch.setattr(service._idempotency, "reserve", broken)
    with pytest.raises(GatewayError, match="internal_error"):
        ask(service, alice, "Hello")
    monkeypatch.undo()
    assert service.audit.records()[-1].error_code == "internal_error"

    key = uuid.uuid4()
    ask(service, alice, "Hello", key=key)
    monkeypatch.setattr(service, "_replay", broken)
    with pytest.raises(GatewayError, match="internal_error"):
        ask(service, alice, "Hello", key=key)
    monkeypatch.undo()
    assert service.audit.records()[-1].error_code == "internal_error"
    assert ask(service, alice, "Hello", key=key).message == "Hi."  # the stored answer survived


# ---- CR-15 an action is only offered if it can be confirmed


def test_cr15_full_conversation_can_still_confirm(make_service, alice):
    full = say("Confirm?").model_copy(update={"usage": TokenUsage(uncached_input=60_001, output=5)})
    service = make_service(script(use(TICKET), full))
    pending = ask(service, alice, "ticket")
    assert confirm(service, alice, pending).status is TurnStatus.ANSWERED
    with pytest.raises(GatewayError, match="session_ended"):
        ask(service, alice, "And another thing", pending.session_id)


def test_cr15_late_reply_offers_nothing(make_service, alice, monkeypatch):
    late = Event()

    def respond(request):
        if len(request.messages) == 1:
            return use(TICKET)
        late.set()
        return say("Please confirm.")

    service = make_service(respond)
    monkeypatch.setattr(Deadline, "remaining", lambda _: -1 if late.is_set() else 5)
    response = ask(service, alice, "ticket")
    assert response.status is TurnStatus.FALLBACK and response.pending_action is None


# ---- CR-18 one process per data directory


def test_cr18_second_process_is_refused(make_service, tmp_path, bank, core):
    from gateway.providers.scripted import ScriptedProvider
    from gateway.runtime.service import ChatService
    from gateway.settings import Settings

    make_service(lambda _: say("ok"))
    with pytest.raises(RuntimeError, match="already using"):
        ChatService(Settings(data_dir=tmp_path), ScriptedProvider(lambda _: say("ok")), bank=bank, core=core)
