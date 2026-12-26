from typing import Any

import anthropic

from gateway.contracts.llm import (
    Block,
    LLMRequest,
    LLMResponse,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
    VendorBlock,
)
from gateway.contracts.registry import ModelConfig
from gateway.errors import ProviderError

_ALLOWED_PARAMS = frozenset({"thinking", "output_config"})
_CANNOT_DISABLE_THINKING = (
    "claude-opus-5-5",
    "claude-opus-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5-6",
    "claude-fable",
)


def check_config(config: ModelConfig) -> None:
    """Catch settings the API would reject on every request, at startup instead."""
    if unknown := set(config.params) - _ALLOWED_PARAMS:
        raise ValueError(f"unsupported parameters for {config.model}: {sorted(unknown)}")
    if config.params.get("thinking", {}).get("type") != "disabled":
        # Thinking blocks cannot be checked for PII, and dropping them can make the API reject a request.
        raise ValueError(f"{config.model} must run with thinking disabled")
    if config.model.startswith(_CANNOT_DISABLE_THINKING):
        raise ValueError(f"{config.model} rejects thinking: disabled")


def _to_api(block: Block) -> dict[str, Any]:
    match block:
        case TextBlock():
            return {"type": "text", "text": block.text}
        case ToolUseBlock():
            return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
        case ToolResultBlock():
            return {
                "type": "tool_result",
                "tool_use_id": block.tool_use_id,
                "content": block.content,
                "is_error": block.is_error,
            }
        case VendorBlock():
            return block.data


def _from_api(block: Any) -> Block:
    if block.type == "text":
        return TextBlock(text=block.text)
    if block.type == "tool_use":
        return ToolUseBlock(id=block.id, name=block.name, input=dict(block.input))
    return VendorBlock(vendor="anthropic", data=block.model_dump(mode="json", exclude_none=True))


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client: anthropic.Anthropic | None = None, *, max_retries: int = 1) -> None:
        self._client = client or anthropic.Anthropic(max_retries=max_retries)

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        cache = {"type": "ephemeral"}
        try:
            reply = self._client.with_options(timeout=timeout_s).messages.create(
                model=request.model,
                max_tokens=request.max_output_tokens,
                # Tools render before the system prompt, so this breakpoint covers both.
                system=[{"type": "text", "text": request.system, "cache_control": cache}],
                tools=[t.model_dump() for t in request.tools],  # type: ignore[misc]
                messages=[  # type: ignore[misc]
                    {"role": m.role, "content": [_to_api(b) for b in m.content]} for m in request.messages
                ],
                cache_control=cache,  # and the conversation so far
                **request.params,
            )
        # `from None` drops the SDK error, whose message can quote the request.
        except anthropic.APITimeoutError:
            raise ProviderError("provider_timeout") from None
        except anthropic.APIConnectionError:
            raise ProviderError("provider_unreachable") from None
        except anthropic.RateLimitError:
            raise ProviderError("provider_rate_limited") from None
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise ProviderError("provider_credentials") from None
        except anthropic.APIStatusError as error:
            raise ProviderError(f"provider_http_{error.status_code}") from None
        except anthropic.AnthropicError:
            raise ProviderError("provider_bad_response") from None
        try:
            return self._read(reply)
        except (AttributeError, KeyError, TypeError, ValueError):  # the SDK does not validate replies
            raise ProviderError("provider_bad_response") from None

    @staticmethod
    def _read(reply: Any) -> LLMResponse:
        usage = reply.usage
        return LLMResponse(
            content=tuple(_from_api(b) for b in reply.content),
            stop_reason=reply.stop_reason or "unknown",
            usage=TokenUsage(
                uncached_input=usage.input_tokens,
                cache_read=usage.cache_read_input_tokens or 0,
                cache_write=usage.cache_creation_input_tokens or 0,
                output=usage.output_tokens,
            ),
            provider_request_id=reply._request_id,
        )
