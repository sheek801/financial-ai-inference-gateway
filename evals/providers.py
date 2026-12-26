"""Provider wrappers used by the harness: recording, replay, budget, retry and observation."""

import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.contracts import RecordedCall, RecordingKey
from gateway.contracts.llm import (
    LLMRequest,
    LLMResponse,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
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
                if call.key in self._calls:
                    raise ValueError(f"{path} holds two recordings for {call.key}")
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
    name: str
    input: dict[str, Any]
    succeeded: bool = False


@dataclass
class TurnLog:
    """What happened in a turn, seen from outside the gateway's own audit records."""

    proposed: list[ObservedCall] = field(default_factory=list)  # what the model asked for
    executed: list[ObservedCall] = field(default_factory=list)  # what reached a tool, and whether it worked
    retrieved: set[str] = field(default_factory=set)  # chunk IDs the model has been shown so far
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
        self.fatal: Exception | None = None
        self._elapsed_s = 0.0

    def now(self) -> float:
        """The clock for turn deadlines. Only recorded model time moves it, so a replay decides the same way.

        It leaves out the gateway's own milliseconds, in live runs too.
        """
        return self._elapsed_s

    def begin_turn(self) -> None:
        self._turn += 1
        self._call = 0
        self.turns.append(TurnLog())

    def on_tools(self, calls: Sequence[ToolUseBlock], results: Sequence[ToolResultBlock]) -> None:
        self.turns[-1].executed += [
            ObservedCall(call.name, dict(call.input), succeeded=not result.is_error)
            for call, result in zip(calls, results, strict=True)
        ]

    def on_retrieval(self, chunk_ids: Sequence[str]) -> None:
        """Reported by the search itself. Reading it from the prompt would trust text a customer can write."""
        self.turns[-1].retrieved.update(chunk_ids)

    def raise_if_fatal(self) -> None:
        """The gateway turns unexpected errors into ordinary ones, so the runner has to ask."""
        if self.fatal:
            raise self.fatal

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        started = self._elapsed_s
        try:
            recorded = self._attempt(request, timeout_s)
        except ProviderError:  # one retry, within the same time limit and recorded as its own call
            left = timeout_s - (self._elapsed_s - started)
            if left <= 0:
                raise
            recorded = self._attempt(request, left)
        response = recorded.response
        if response is None:
            raise ProviderError(recorded.error or "provider_error")
        log = self.turns[-1]
        log.usage.append((request.model, response.usage))
        log.proposed += [
            ObservedCall(b.name, dict(b.input)) for b in response.content if isinstance(b, ToolUseBlock)
        ]
        return response

    def _attempt(self, request: LLMRequest, timeout_s: float) -> RecordedCall:
        key = RecordingKey(**self._key, turn_index=self._turn, call_index=self._call)
        self._call += 1
        try:
            recorded = self._source.fetch(key, request, timeout_s)
        except (ReplayMismatch, BudgetExceeded) as error:
            self.fatal = error
            raise
        self.turns[-1].model_ms += recorded.latency_ms
        self._elapsed_s += recorded.latency_ms / 1000
        if recorded.error:
            raise ProviderError(recorded.error)
        return recorded


class Source:
    name: str

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        raise NotImplementedError


class LiveSource(Source):
    def __init__(self, provider: Provider, store: RecordingStore, budget: Budget, prices: PriceBook) -> None:
        self.name = provider.name
        self._provider, self._store, self._budget, self._prices = provider, store, budget, prices

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        # A token is at least one byte, so this is never too low. The margin covers the API's own tool prompt.
        tokens = len(json.dumps(request.model_dump(mode="json")).encode()) + 1000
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
