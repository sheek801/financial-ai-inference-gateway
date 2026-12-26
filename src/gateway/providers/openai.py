"""OpenAI, and local servers that speak its Chat Completions protocol, such as Ollama."""

import itertools
import json
import os
from typing import Any

import openai

from gateway.contracts.llm import (
    Block,
    LLMRequest,
    LLMResponse,
    Message,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from gateway.contracts.registry import ModelConfig
from gateway.errors import ProviderError

_OPENAI_URL = "https://api.openai.com/v1"
_STOP_REASONS = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def check_config(config: ModelConfig) -> None:
    """Catch settings that cannot work, at startup instead of on every request."""
    if unknown := set(config.params) - {"reasoning_effort"}:
        raise ValueError(f"unsupported parameters for {config.model}: {sorted(unknown)}")
    if config.params.get("reasoning_effort", "none") != "none":
        raise ValueError(f"{config.model} must run with reasoning turned off")
    if config.provider == "openai_compatible" and not (
        config.base_url_env and os.environ.get(config.base_url_env)
    ):
        raise ValueError(
            f"{config.model} needs the server address in {config.base_url_env or 'base_url_env'}"
        )
    if config.provider == "openai" and config.base_url_env:
        raise ValueError(f"{config.model}: use openai_compatible for any other server")


def connect(config: ModelConfig, *, max_retries: int = 1) -> openai.OpenAI:
    """The address is always explicit, so that OPENAI_BASE_URL cannot send bank data elsewhere.

    The OpenAI key, organization and project are only ever sent to OpenAI.
    """
    if config.provider == "openai":
        return openai.OpenAI(base_url=_OPENAI_URL, max_retries=max_retries)
    return openai.OpenAI(
        base_url=os.environ[config.base_url_env or ""],
        api_key=os.environ.get("LOCAL_MODEL_API_KEY") or "none",
        max_retries=max_retries,
        # The SDK would add these from OPENAI_ORG_ID and OPENAI_PROJECT_ID.
        default_headers={"OpenAI-Organization": openai.omit, "OpenAI-Project": openai.omit},
    )


def _to_api(message: Message) -> list[dict[str, Any]]:
    """One of our messages can become several: each tool result is a message of its own there."""
    text = "\n\n".join(b.text for b in message.content if isinstance(b, TextBlock))
    calls = [
        {"id": b.id, "type": "function", "function": {"name": b.name, "arguments": json.dumps(b.input)}}
        for b in message.content
        if isinstance(b, ToolUseBlock)
    ]
    if message.role == "assistant":
        return [{"role": "assistant", "content": text or None} | ({"tool_calls": calls} if calls else {})]
    # Results come first: they must directly follow the calls they answer.
    results: list[dict[str, Any]] = [
        {"role": "tool", "tool_call_id": b.tool_use_id, "content": b.content}
        for b in message.content
        if isinstance(b, ToolResultBlock)
    ]
    return [*results, {"role": "user", "content": text}] if text else results


def _arguments(raw: Any) -> dict[str, Any]:
    """The arguments are text the model wrote. If they are unusable, validation has to see that and say so."""
    if isinstance(raw, dict):  # some local servers have already parsed them
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError, RecursionError):
        parsed = None
    return parsed if isinstance(parsed, dict) else {"invalid_json": True}


class OpenAIProvider:
    def __init__(self, client: openai.OpenAI, *, name: str = "openai") -> None:
        self._client = client
        self.name = name

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        system = {"role": "system", "content": request.system}
        # Local servers know only the older name for the output limit, and store nothing to opt out of.
        extra: dict[str, Any] = (
            {"max_completion_tokens": request.max_output_tokens, "store": False}
            if self.name == "openai"
            else {"max_tokens": request.max_output_tokens}
        )
        try:
            reply = self._client.with_options(timeout=timeout_s).chat.completions.create(
                model=request.model,
                messages=[system, *(m for message in request.messages for m in _to_api(message))],  # type: ignore[misc]
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.input_schema,
                        },
                    }
                    for t in request.tools
                ],
                **extra,
                **request.params,
            )
        # `from None` drops the SDK error, whose message can quote the request.
        except openai.APITimeoutError:
            raise ProviderError("provider_timeout") from None
        except openai.APIConnectionError:
            raise ProviderError("provider_unreachable") from None
        except openai.RateLimitError:
            raise ProviderError("provider_rate_limited") from None
        except (openai.AuthenticationError, openai.PermissionDeniedError):
            raise ProviderError("provider_credentials") from None
        except openai.APIStatusError as error:
            raise ProviderError(f"provider_http_{error.status_code}") from None
        except openai.OpenAIError:
            raise ProviderError("provider_bad_response") from None
        try:
            return self._read(reply, len(request.messages))
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
        ):  # the SDK checks nothing
            raise ProviderError("provider_bad_response") from None

    @staticmethod
    def _read(reply: Any, position: int) -> LLMResponse:
        # Without usage, cost and the session limit would be wrong, and nobody would notice.
        if not reply.choices or reply.usage is None:
            raise ProviderError("provider_bad_response")
        choice, usage = reply.choices[0], reply.usage
        message = choice.message
        content: list[Block] = [TextBlock(text=message.content)] if message.content else []
        given = {getattr(call, "id", None) for call in message.tool_calls or ()}
        used: set[str] = set()
        for number, call in enumerate(message.tool_calls or ()):
            if (getattr(call, "type", None) or "function") != "function":
                continue
            call_id = getattr(call, "id", None)
            if not call_id or call_id in used:  # results are matched by ID, so each call needs its own
                call_id = next(
                    new for n in itertools.count() if (new := f"call_{position}_{number}_{n}") not in given
                )
            used.add(call_id)
            content.append(
                ToolUseBlock(id=call_id, name=call.function.name, input=_arguments(call.function.arguments))
            )
        details = usage.prompt_tokens_details
        cached = (details.cached_tokens or 0) if details else 0
        written = (getattr(details, "cache_write_tokens", None) or 0) if details else 0
        # Some local servers say "stop" when they mean that they want a tool.
        wants_tool = choice.finish_reason == "stop" and any(isinstance(b, ToolUseBlock) for b in content)
        finish = "tool_calls" if wants_tool else choice.finish_reason
        refused = bool(getattr(message, "refusal", None))
        return LLMResponse(
            content=tuple(content),
            stop_reason="refusal" if refused else _STOP_REASONS.get(finish, "unknown"),
            usage=TokenUsage(
                uncached_input=usage.prompt_tokens - cached - written,  # OpenAI's total includes both
                cache_read=cached,
                cache_write=written,
                output=usage.completion_tokens,
            ),
            provider_request_id=getattr(reply, "_request_id", None),
        )
