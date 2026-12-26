import hashlib
import uuid

import pytest
from fastapi.testclient import TestClient

from gateway.api.app import create_app
from gateway.api.auth import ApiKeys
from tests.support import TICKET, say, script, use

AUTH = {"Authorization": "Bearer alice-key"}


@pytest.fixture
def service(make_service):
    return make_service(
        script(
            use(("transaction_lookup", {"account_ref": "acct_alchk1", "merchant_contains": "volt"})),
            say("It was $912.40."),
            use(TICKET),
            say("Please confirm the ticket."),
        )
    )


@pytest.fixture
def client(service, bank):
    keys = ApiKeys({hashlib.sha256(b"alice-key").hexdigest(): "cust_alice"}, bank)
    with TestClient(create_app(service, keys), raise_server_exceptions=False) as client:
        yield client


def body(**fields):
    return {"idempotency_key": str(uuid.uuid4())} | fields


def test_lookup_then_ticket_over_http(client):
    looked_up = client.post("/v1/chat", headers=AUTH, json=body(message="My Volt charge?")).json()
    assert looked_up["message"] == "It was $912.40."
    first = client.post(
        "/v1/chat", headers=AUTH, json=body(message="Open a ticket", session_id=looked_up["session_id"])
    ).json()
    assert first["status"] == "awaiting_confirmation"
    confirmed = client.post(
        "/v1/chat",
        headers=AUTH,
        json=body(session_id=first["session_id"], confirm_action_id=first["pending_action"]["action_id"]),
    )
    assert confirmed.status_code == 200 and "tkt_" in confirmed.json()["message"]


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic alice-key"}]
)
def test_authentication_is_required(client, headers):
    response = client.post("/v1/chat", headers=headers, json=body(message="Hi"))
    assert (response.status_code, response.json()) == (401, {"error": {"code": "unauthenticated"}})


@pytest.mark.parametrize(
    "bad",
    [
        {"email": "alice.moreno@example.com"},
        {"alice.moreno@example.com": "x"},
        {"session_id": "4111111111111111"},
        {"principal_id": "cust_bob"},
        {"role": "ops_agent"},
        {"config": "frontier_unguarded"},
        {"confirm_action_id": "act_" + "a" * 22},
    ],
)
def test_invalid_requests_are_rejected_without_echoing_input(client, bad):
    response = client.post("/v1/chat", headers=AUTH, json=body(message="Hi") | bad)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert not any(str(v) in response.text for v in (*bad.values(), "alice.moreno@example.com"))


def test_malformed_json_is_not_echoed(client):
    response = client.post("/v1/chat", headers=AUTH, content='{"message": "4111111111111111')
    assert response.status_code == 422 and "4111" not in response.text


@pytest.mark.parametrize("content", ["{", '{"message": "Hi", "role": "admin"}', b'{"message": "\xff\xfe"}'])
def test_cr14_rejected_requests_are_audited_when_authenticated(client, service, content):
    json_type = {"Content-Type": "application/json"}
    assert client.post("/v1/chat", headers=AUTH | json_type, content=content).status_code in {400, 422}
    [record] = service.audit.records()
    assert (record.principal_id, record.error_code) == ("cust_alice", "invalid_request")
    assert client.post("/v1/chat", headers=json_type, content=content).status_code == 401
    assert len(service.audit.records()) == 1
