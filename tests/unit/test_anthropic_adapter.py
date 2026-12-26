from types import SimpleNamespace as NS

import anthropic
import httpx
import pytest

from gateway.contracts.llm import LLMRequest, Message, TextBlock, ToolResultBlock, ToolUseBlock
from gateway.errors import ProviderError
from gateway.providers.anthropic import AnthropicProvider
from gateway.tools.schemas import TOOL_SPECS

REQUEST = LLMRequest(
    model="claude-sonnet-5",
    system="Be helpful.",
    tools=TOOL_SPECS,
    messages=(
        Message(role="user", content=(TextBlock(text="Hi"),)),
        Message(
            role="assistant", content=(ToolUseBlock(id="t1", name="transaction_lookup", input={"a": 1}),)
        ),
        Message(role="user", content=(ToolResultBlock(tool_use_id="t1", content="{}", is_error=True),)),
    ),
    max_output_tokens=100,
    params={"thinking": {"type": "disabled"}},
)


class FakeClient:
    def __init__(self, result):
        self.result, self.sent, self.messages = result, None, self

    def with_options(self, **options):
        self.options = options
        return self

    def create(self, **sent):
        self.sent = sent
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_request_and_response_mapping():
    usage = NS(input_tokens=5, cache_read_input_tokens=900, cache_creation_input_tokens=None, output_tokens=7)
    content = [NS(type="text", text="Hello"), NS(type="tool_use", id="t2", name="x", input={"b": 2})]
    client = FakeClient(NS(content=content, stop_reason="tool_use", usage=usage, _request_id="req_1"))
    response = AnthropicProvider(client).complete(REQUEST, timeout_s=3)
    assert client.options == {"timeout": 3}
    assert client.sent["thinking"] == {"type": "disabled"}
    assert not {"temperature", "top_p", "tool_choice"} & client.sent.keys()
    assert client.sent["messages"][2]["content"][0]["is_error"] is True
    assert [t["name"] for t in client.sent["tools"]] == sorted(t["name"] for t in client.sent["tools"])
    assert (response.usage.input_total, response.usage.output) == (905, 7)
    assert response.content[1].input == {"b": 2}


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (lambda r: anthropic.APITimeoutError(request=r), "provider_timeout"),
        (lambda r: anthropic.APIConnectionError(message="secret text", request=r), "provider_unreachable"),
        (
            lambda r: anthropic.BadRequestError(
                "secret text", response=httpx.Response(400, request=r), body=None
            ),
            "provider_http_400",
        ),
    ],
)
def test_errors_carry_a_code_and_nothing_from_the_request(error, code):
    client = FakeClient(error(httpx.Request("POST", "https://example.com")))
    with pytest.raises(ProviderError) as caught:
        AnthropicProvider(client).complete(REQUEST, timeout_s=3)
    assert caught.value.code == code and "secret" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
