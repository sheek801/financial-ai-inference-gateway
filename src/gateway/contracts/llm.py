from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field

from gateway.contracts.base import Contract


class Tier(StrEnum):
    SMALL = "small"
    FRONTIER = "frontier"


class TextBlock(Contract):
    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(Contract):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(Contract):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str
    is_error: bool = False


class VendorBlock(Contract):
    """A block we do not interpret, such as thinking. Sent back to the same vendor unchanged."""

    type: Literal["vendor"] = "vendor"
    vendor: str
    data: dict[str, Any]


Block = Annotated[TextBlock | ToolUseBlock | ToolResultBlock | VendorBlock, Field(discriminator="type")]


class Message(Contract):
    role: Literal["user", "assistant"]
    content: tuple[Block, ...]

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock)).strip()


class ToolSpec(Contract):
    name: str
    description: str
    input_schema: dict[str, Any]


class TokenUsage(Contract):
    """Normalized across vendors. Anthropic reports uncached input only; OpenAI includes cached input."""

    uncached_input: int = Field(ge=0)
    cache_read: int = Field(default=0, ge=0)
    cache_write: int = Field(default=0, ge=0)
    output: int = Field(ge=0)

    @property
    def input_total(self) -> int:
        return self.uncached_input + self.cache_read + self.cache_write


class LLMRequest(Contract):
    model: str
    system: str
    tools: tuple[ToolSpec, ...]
    messages: tuple[Message, ...]
    max_output_tokens: int
    params: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(Contract):
    content: tuple[Block, ...]
    stop_reason: str
    usage: TokenUsage
    provider_request_id: str | None = None
    replayed: bool = False


class LLMCallRecord(Contract):
    provider: str
    model: str
    tier: Tier
    purpose: Literal["agent_step", "regeneration", "public_answer"]
    usage: TokenUsage
    stop_reason: str
    latency_ms: float
    estimated_usd_cost: Decimal
    provider_request_id: str | None = None
    replayed: bool = False
