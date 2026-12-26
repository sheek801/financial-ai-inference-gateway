from typing import Protocol

from gateway.contracts.llm import LLMRequest, LLMResponse


class Provider(Protocol):
    name: str

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        """Raises ProviderError on failure. A model's refusal is a normal response."""
        ...
