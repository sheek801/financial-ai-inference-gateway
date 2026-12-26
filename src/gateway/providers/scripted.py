from collections.abc import Callable

from gateway.contracts.llm import LLMRequest, LLMResponse


class ScriptedProvider:
    """Deterministic responses for tests. Never a source of benchmark numbers."""

    name = "scripted"

    def __init__(self, respond: Callable[[LLMRequest], LLMResponse]) -> None:
        self._respond = respond
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        self.requests.append(request)
        return self._respond(request)
