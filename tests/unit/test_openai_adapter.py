"""Runs the real SDK against a fake server, so request and response formats are both checked."""

import json

import httpx2
import openai
import pytest

from gateway.contracts.llm import LLMRequest, Message, TextBlock, Tier, ToolResultBlock, ToolUseBlock
from gateway.contracts.registry import ModelConfig
from gateway.errors import ProviderError
from gateway.providers import factory
from gateway.providers.openai import OpenAIProvider, connect
from gateway.tools.schemas import TOOL_SPECS

CALL = ToolUseBlock(id="call_1", name="transaction_lookup", input={"account_ref": "acct_x"})
REQUEST = LLMRequest(
    model="some-model",
    system="Be helpful.",
    tools=TOOL_SPECS,
    messages=(
        Message(role="user", content=(TextBlock(text="Context"), TextBlock(text="Hi"))),
        Message(role="assistant", content=(TextBlock(text="Checking."), CALL)),
        Message(
            role="user",
            content=(ToolResultBlock(tool_use_id="call_1", content='{"error":"no"}', is_error=True),),
        ),
    ),
    max_output_tokens=100,
)
USAGE = {
    "prompt_tokens": 905,
    "completion_tokens": 7,
    "total_tokens": 912,
    "prompt_tokens_details": {"cached_tokens": 900},
}


def reply(message, finish="stop", usage=USAGE):
    choice = {
        "index": 0,
        "finish_reason": finish,
        "message": {"role": "assistant", "content": None} | message,
    }
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [choice],
        "usage": usage,
    }


def provider(answer, name="openai"):
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        if isinstance(answer, Exception):
            raise answer
        status, body = answer if isinstance(answer, tuple) else (200, answer)
        return httpx2.Response(status, json=body, headers={"x-request-id": "req_1"})

    http = httpx2.Client(transport=httpx2.MockTransport(handle))
    client = openai.OpenAI(api_key="k", base_url="http://test/v1", http_client=http, max_retries=0)
    return OpenAIProvider(client, name=name), sent


def tool_call(arguments):
    call = {"id": "call_2", "type": "function", "function": {"name": "x", "arguments": arguments}}
    return reply({"tool_calls": [call]}, "tool_calls")


def test_request_mapping():
    adapter, sent = provider(reply({"content": "Hello"}))
    adapter.complete(REQUEST, 3)
    body = sent[0]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][1]["content"] == "Context\n\nHi"
    assert json.loads(body["messages"][2]["tool_calls"][0]["function"]["arguments"]) == CALL.input
    assert body["messages"][3]["tool_call_id"] == "call_1"
    assert [t["function"]["name"] for t in body["tools"]] == [t.name for t in TOOL_SPECS]
    assert body["max_completion_tokens"] == 100 and body["store"] is False
    assert not {"temperature", "top_p", "tool_choice"} & body.keys()


def test_results_come_before_text_in_the_same_message():
    adapter, sent = provider(reply({"content": "ok"}))
    mixed = Message(
        role="user", content=(TextBlock(text="and"), ToolResultBlock(tool_use_id="call_1", content="{}"))
    )
    adapter.complete(REQUEST.model_copy(update={"messages": (*REQUEST.messages[:2], mixed)}), 3)
    assert [m["role"] for m in sent[0]["messages"]][-2:] == ["tool", "user"]


def test_local_servers_get_the_older_field_names():
    adapter, sent = provider(reply({"content": "ok"}), name="openai_compatible")
    adapter.complete(REQUEST, 3)
    assert sent[0]["max_tokens"] == 100 and not {"store", "max_completion_tokens"} & sent[0].keys()


def test_response_mapping():
    response = provider(tool_call('{"b": 2}'))[0].complete(REQUEST, 3)
    assert response.stop_reason == "tool_use" and response.content[0].input == {"b": 2}
    assert (response.usage.uncached_input, response.usage.cache_read, response.usage.output) == (5, 900, 7)
    assert response.provider_request_id == "req_1"


@pytest.mark.parametrize("arguments", ["{not json", "[1]", '"text"', "null", "[" * 100_000])
def test_unusable_arguments_reach_validation_instead_of_crashing(arguments):
    response = provider(tool_call(arguments))[0].complete(REQUEST, 3)
    assert response.content[0].input == {"invalid_json": True}


@pytest.mark.parametrize(
    ("body", "stop_reason"),
    [
        (reply({"content": "cut"}, "length"), "max_tokens"),
        (reply({"content": "x"}, "content_filter"), "refusal"),
        (reply({"refusal": "I can't."}), "refusal"),
        (reply({"content": "x"}, "stop"), "end_turn"),
    ],
)
def test_stop_reasons(body, stop_reason):
    assert provider(body)[0].complete(REQUEST, 3).stop_reason == stop_reason


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (httpx2.ReadTimeout("secret"), "provider_timeout"),
        (httpx2.ConnectError("secret"), "provider_unreachable"),
        ((429, {"error": {"message": "secret"}}), "provider_rate_limited"),
        ((401, {"error": {"message": "secret"}}), "provider_credentials"),
        ((400, {"error": {"message": "secret"}}), "provider_http_400"),
        (reply({"content": "x"}, usage=None), "provider_bad_response"),
        (reply({}) | {"choices": []}, "provider_bad_response"),
    ],
)
def test_errors_carry_a_code_and_nothing_from_the_request(answer, code):
    with pytest.raises(ProviderError) as caught:
        provider(answer)[0].complete(REQUEST, 3)
    assert caught.value.code == code and "secret" not in str(caught.value)
    assert caught.value.__context__ is None or caught.value.__suppress_context__


def config(**fields):
    base = {
        "tier": Tier.SMALL,
        "provider": "openai_compatible",
        "model": "m",
        "max_output_tokens": 9,
        "timeout_s": 9,
    }
    return ModelConfig(**base | {"base_url_env": "LOCAL_URL"} | fields)


def test_the_openai_key_never_goes_to_another_server(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere/v1")
    monkeypatch.setenv("LOCAL_URL", "http://localhost:11434/v1")
    local = connect(config())
    assert local.api_key != "sk-real" and "localhost" in str(local.base_url)
    assert "api.openai.com" in str(connect(config(provider="openai", base_url_env=None)).base_url)


@pytest.mark.parametrize(
    "fields",
    [
        {},  # no address set
        {"base_url_env": None},
        {"provider": "openai"},  # an address where none belongs
        {"provider": "openai", "base_url_env": None, "params": {"temperature": 0}},
        {"provider": "openai", "base_url_env": None, "params": {"reasoning_effort": "high"}},
    ],
)
def test_bad_configs_stop_the_gateway_at_startup(fields):
    with pytest.raises(ValueError):
        factory.build(config(**fields))


# ---- Milestone 3 security review


def test_sr03_account_headers_never_go_to_another_server(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-secret")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-secret")
    monkeypatch.setenv("LOCAL_MODEL_API_KEY", "")
    monkeypatch.setenv("LOCAL_URL", "http://test/v1")
    headers = []

    def handle(request):
        headers.append(dict(request.headers))
        return httpx2.Response(200, json=reply({"content": "ok"}))

    http = httpx2.Client(transport=httpx2.MockTransport(handle))
    client = connect(config()).with_options(http_client=http)
    OpenAIProvider(client, name="openai_compatible").complete(REQUEST, 3)
    assert headers[0]["authorization"] == "Bearer none"
    assert "secret" not in str(headers) and not [h for h in headers[0] if h.startswith("openai-")]


@pytest.mark.parametrize(
    "body",
    [
        reply({"content": "x"}, usage={}),
        reply({"content": "x"}, usage={"prompt_tokens": None, "completion_tokens": None}),
        reply({"content": "x"}, usage={"prompt_tokens": 5, "completion_tokens": -1}),
        reply({"content": 5}),
        reply({"tool_calls": [{"id": "a", "type": "function"}]}, "tool_calls"),
        {"choices": [{"index": 0, "finish_reason": "stop", "message": None}], "usage": USAGE},
        {"error": "overloaded"},
        "<html>Bad gateway</html>",
    ],
)
def test_sr07_a_malformed_reply_is_a_provider_error(body):
    with pytest.raises(ProviderError, match="provider_bad_response"):
        provider(body, "openai_compatible")[0].complete(REQUEST, 3)


def test_sr07_quirks_of_local_servers_are_accepted():
    function = {"name": "x", "arguments": {"b": 2}}
    calls = [{"function": function}, {"id": "", "function": function}, {"id": "a", "function": function}]
    calls.append({"id": "a", "type": "function", "function": function})
    response = provider(reply({"tool_calls": calls}, "tool_calls"), "openai_compatible")[0].complete(
        REQUEST, 3
    )
    assert [b.input for b in response.content] == [{"b": 2}] * 4
    ids = [b.id for b in response.content]
    assert ids[2] == "a" and len(set(ids)) == 4 and all(ids)


# ---- the review before the first live run


def test_ar26_impossible_usage_is_rejected():
    usage = USAGE | {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 666}}
    with pytest.raises(ProviderError, match="provider_bad_response"):
        provider(reply({"content": "x"}, usage=usage))[0].complete(REQUEST, 3)


def test_ar26_made_up_ids_never_repeat_a_real_one():
    function = {"name": "x", "arguments": "{}"}
    first = provider(reply({"tool_calls": [{"function": function}] * 2}, "tool_calls"))[0]
    made_up = first.complete(REQUEST, 3).content[1].id
    calls = [{"id": made_up, "function": function}, {"function": function}]
    response = provider(reply({"tool_calls": calls}, "tool_calls"))[0].complete(REQUEST, 3)
    assert len({b.id for b in response.content}) == 2


def test_ar17_a_local_server_that_says_stop_may_still_call_a_tool():
    calls = [{"id": "a", "function": {"name": "x", "arguments": "{}"}}]
    response = provider(reply({"tool_calls": calls}, "stop"), "openai_compatible")[0].complete(REQUEST, 3)
    assert response.stop_reason == "tool_use"
