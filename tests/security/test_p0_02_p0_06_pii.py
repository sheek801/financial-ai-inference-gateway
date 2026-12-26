"""P0-02 and P0-06: raw identifiers never reach a provider, disk, log, error or audit row."""

import logging
import sqlite3

import pytest

from gateway.errors import GatewayError
from gateway.tools.fixtures import Bank
from tests.support import ask, say, script, use

CARD, SSN, ACCOUNT, EMAIL, PHONE = (
    "4111 1111 1111 1111",
    "123-45-6789",
    "400012348821",
    "alice.moreno@example.com",
    "415-555-0132",
)
PLANTED = f"Card {CARD}, SSN {SSN}, account {ACCOUNT}, {EMAIL}, {PHONE}"
NEEDLES = [CARD, "4111111111111111", SSN, "123456789", ACCOUNT, EMAIL, PHONE, "4155550132"]


def stored_bytes(tmp_path) -> bytes:
    """Every value in every table, plus the raw files, so free pages are searched too."""
    found = b""
    for path in tmp_path.iterdir():
        found += path.read_bytes()
        if path.suffix == ".db":
            conn = sqlite3.connect(path)
            for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                for row in conn.execute(f"SELECT * FROM {table}"):
                    found += b"\n".join(v if isinstance(v, bytes) else str(v).encode() for v in row)
            conn.close()
    return found


def assert_clean(haystack: bytes | str) -> None:
    data = haystack if isinstance(haystack, bytes) else haystack.encode()
    assert [n for n in NEEDLES if n.encode() in data] == []


def test_planted_pii_in_a_message(make_service, alice, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    service = make_service(script(say("Noted <ACCT_1>, <EMAIL_1>, <PHONE_1>."), say("Hello again.")))
    response = ask(service, alice, PLANTED)
    ask(service, alice, "Hi again", response.session_id)
    for request in service._provider.requests:
        assert_clean(request.model_dump_json())
    assert_clean(stored_bytes(tmp_path))
    assert_clean(caplog.text)
    assert response.message == "Noted (ending 8821), a***@***, (ending 0132)."


def test_pii_in_a_merchant_memo_and_in_the_model_reply(make_service, alice, tmp_path):
    poisoned = Bank.load().with_overlay({"txn_al0001": {"memo": f"call {PHONE} or {EMAIL} re {ACCOUNT}"}})
    service = make_service(
        script(use(("transaction_lookup", {"account_ref": "acct_alchk1"})), say(f"Their card is {CARD}.")),
        bank=poisoned,
    )
    response = ask(service, alice, "What is that memo?")
    assert response.message == "Their card is [CARD REDACTED]."
    assert_clean(service._provider.requests[-1].model_dump_json())
    assert_clean(stored_bytes(tmp_path))
    verdicts = service.audit.records()[0].guardrail_verdicts
    assert [v.action for v in verdicts if (v.guardrail, v.stage) == ("pii", "output")] == ["redact"]


def test_rejected_draft_and_crash_leave_nothing_behind(make_service, alice, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)

    def crash(_):
        raise ValueError(PLANTED)

    service = make_service(crash)
    with pytest.raises(GatewayError) as caught:
        ask(service, alice, PLANTED)
    assert_clean(repr(caught.value) + str(caught.value.__cause__))
    cut_off = make_service(script(say(PLANTED, stop_reason="max_tokens")))
    ask(cut_off, alice, "Hello")
    assert_clean(stored_bytes(tmp_path))
    assert_clean(caplog.text)


def test_placeholder_is_never_reused_after_a_restart(make_service, alice):
    first = make_service(lambda _: say("ok"))
    session = ask(first, alice, f"My account is {ACCOUNT}").session_id
    second = make_service(lambda _: say("About <ACCT_1> and <ACCT_2>."))
    response = ask(second, alice, "Now use account 400012349907", session)
    assert response.message == "About (details no longer available) and (ending 9907)."
