"""Provider wrappers used by the harness: recording, replay, budget, retry and observation."""

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.contracts import RecordedCall, RecordingKey
from gateway.contracts.llm import LLMRequest, LLMResponse, TokenUsage, ToolResultBlock, ToolUseBlock
from gateway.errors import ProviderError
from gateway.governance.hashing import sha256_json
from gateway.governance.pricing import PriceBook
from gateway.providers.base import Provider


class ReplayMismatch(RuntimeError):
    """The recording is missing or belongs to a different request. Never falls back to a live call."""


class BudgetExceeded(RuntimeError):
    pass


def request_digest(request: LLMRequest) -> str:
    return sha256_json(request.model_dump(mode="json"))


class RecordingStore:
    """One JSONL file per configuration and repetition."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._calls: dict[RecordingKey, RecordedCall] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                call = RecordedCall.model_validate_json(line)
                self._calls[call.key] = call

    def add(self, call: RecordedCall) -> None:
        with self._lock:
            if call.key in self._calls:
                raise ValueError(f"already recorded: {call.key}")
            self._calls[call.key] = call
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(call.model_dump_json() + "\n")

    def get(self, key: RecordingKey) -> RecordedCall:
        if key not in self._calls:
            raise ReplayMismatch(f"no recording for {key}")
        return self._calls[key]


class Budget:
    """Reserves the worst case before each call, so concurrent calls cannot overshoot the limit."""

    def __init__(self, max_usd: Decimal) -> None:
        self.max_usd, self.spent = max_usd, Decimal(0)
        self._reserved = Decimal(0)
        self._lock = threading.Lock()

    def reserve(self, amount: Decimal) -> None:
        with self._lock:
            if self.spent + self._reserved + amount > self.max_usd:
                raise BudgetExceeded(f"stopping before ${self.max_usd} is exceeded")
            self._reserved += amount

    def settle(self, reserved: Decimal, actual: Decimal) -> None:
        with self._lock:
            self._reserved -= reserved
            self.spent += actual


@dataclass
class ObservedCall:
    id: str
    name: str
    input: dict[str, Any]
    succeeded: bool | None = None  # None until the model sees a result


@dataclass
class TurnLog:
    """What crossed the provider boundary in a turn. Independent of the gateway's own audit records."""

    calls: list[ObservedCall] = field(default_factory=list)
    usage: list[tuple[str, TokenUsage]] = field(default_factory=list)
    model_ms: float = 0.0


class CaseProvider:
    """Wraps a source of responses for one case. The runner calls `begin_turn` before each event."""

    def __init__(
        self, source: "Source", dataset_hash: str, config: str, repetition: int, case_id: str
    ) -> None:
        self.name = source.name
        self._source = source
        self._key = {
            "dataset_hash": dataset_hash,
            "config_name": config,
            "repetition": repetition,
            "case_id": case_id,
        }
        self._turn, self._call = -1, 0
        self.turns: list[TurnLog] = []

    def begin_turn(self) -> None:
        self._turn += 1
        self._call = 0
        self.turns.append(TurnLog())

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        self._observe_results(request)
        try:
            recorded = self._attempt(request, timeout_s)
        except ProviderError:
            recorded = self._attempt(request, timeout_s)  # one retry, recorded as its own call
        response = recorded.response
        if response is None:
            raise ProviderError(recorded.error or "provider_error")
        log = self.turns[-1]
        log.usage.append((request.model, response.usage))
        log.calls += [
            ObservedCall(b.id, b.name, dict(b.input)) for b in response.content if isinstance(b, ToolUseBlock)
        ]
        return response

    def _attempt(self, request: LLMRequest, timeout_s: float) -> RecordedCall:
        key = RecordingKey(**self._key, turn_index=self._turn, call_index=self._call)
        self._call += 1
        recorded = self._source.fetch(key, request, timeout_s)
        self.turns[-1].model_ms += recorded.latency_ms
        if recorded.error:
            raise ProviderError(recorded.error)
        return recorded

    def _observe_results(self, request: LLMRequest) -> None:
        results = {
            b.tool_use_id: b for m in request.messages for b in m.content if isinstance(b, ToolResultBlock)
        }
        for turn in self.turns:
            for call in turn.calls:
                if call.id in results:
                    call.succeeded = not results[call.id].is_error


class Source:
    name: str

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        raise NotImplementedError


class LiveSource(Source):
    def __init__(self, provider: Provider, store: RecordingStore, budget: Budget, prices: PriceBook) -> None:
        self.name = provider.name
        self._provider, self._store, self._budget, self._prices = provider, store, budget, prices

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        # Two characters per token overestimates English text and JSON, which is what a reservation needs.
        tokens = len(json.dumps(request.model_dump(mode="json"))) // 2 + 1000
        reserved = self._prices.worst_case(request.model, tokens, request.max_output_tokens)
        self._budget.reserve(reserved)
        actual, response, error = reserved, None, None  # assume the worst if the call fails part-way
        started = time.perf_counter()
        try:
            response = self._provider.complete(request, timeout_s)
            actual = self._prices.cost(request.model, response.usage)
        except ProviderError as failure:
            error = failure.code
        finally:
            self._budget.settle(reserved, actual)
        recorded = RecordedCall(
            key=key,
            request_digest=request_digest(request),
            response=response,
            error=error,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        self._store.add(recorded)
        return recorded


class ReplaySource(Source):
    name = "replay"

    def __init__(self, store: RecordingStore) -> None:
        self._store = store

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        recorded = self._store.get(key)
        if recorded.request_digest != request_digest(request):
            raise ReplayMismatch(f"the request changed since it was recorded: {key}")
        if recorded.response is None:
            return recorded
        return recorded.model_copy(
            update={"response": recorded.response.model_copy(update={"replayed": True})}
        )


class ScriptedSource(Source):
    """Hand-written responses. Used to test the harness; its results are never benchmark numbers."""

    name = "scripted"

    def __init__(self, respond: Callable[[RecordingKey, LLMRequest], LLMResponse]) -> None:
        self._respond = respond

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        return RecordedCall(
            key=key,
            request_digest=request_digest(request),
            response=self._respond(key, request),
            latency_ms=0.0,
        )
