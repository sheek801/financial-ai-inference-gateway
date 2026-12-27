"""Provider wrappers used by the harness: recording, replay, budget, retry and observation."""

import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals import jsonl
from evals.contracts import RecordedCall, RecordingKey, TurnTiming
from evals.ledger import Budget, BudgetExceeded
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


class ProviderUnusable(RuntimeError):
    """The provider rejects the key or the request itself. Recording that as an answer would spoil the run."""


class RunStopped(RuntimeError):
    """Another case hit a problem that ends the run, so this one must not make any more calls."""


class HarnessFailure(RuntimeError):
    """The harness itself failed, for example because the disk is full. The gateway would turn this into an
    ordinary error, and the run would go on spending without recording anything."""


FATAL = (ReplayMismatch, BudgetExceeded, ProviderUnusable, HarnessFailure, RunStopped)


def request_digest(request: LLMRequest) -> str:
    return sha256_json(request.model_dump(mode="json"))


class RecordingStore:
    """One JSONL file per configuration and repetition, plus one with the gateway's own time per turn."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._calls: dict[RecordingKey, RecordedCall] = {}
        if path.exists():
            for line in jsonl.read(path):
                call = RecordedCall.model_validate_json(line)
                if call.key in self._calls:
                    raise ValueError(f"{path} holds two recordings for {call.key}")
                self._calls[call.key] = call
        self._timing_path = path.with_suffix(".turns.jsonl")
        self._sessions_path = path.with_suffix(".sessions.jsonl")
        self._timings: dict[tuple[str, int], float | None] = {}
        if self._timing_path.exists():
            for line in jsonl.read(self._timing_path):
                timing = TurnTiming.model_validate_json(line)
                self._timings[timing.case_id, timing.turn_index] = timing.overhead_ms

    @property
    def sessions(self) -> int:
        """How many commands made paid calls for this pass. More than one means it was interrupted."""
        return len(jsonl.read(self._sessions_path))

    def begin_session(self, at: float) -> None:
        jsonl.append(self._sessions_path, json.dumps({"at": at}))

    def __contains__(self, key: RecordingKey) -> bool:
        return key in self._calls

    def overhead(self, case_id: str, turn_index: int) -> float | None:
        return self._timings.get((case_id, turn_index))

    def add_overhead(self, case_id: str, turn_index: int, overhead_ms: float | None) -> None:
        timing = TurnTiming(case_id=case_id, turn_index=turn_index, overhead_ms=overhead_ms)
        with self._lock:
            self._timings[case_id, turn_index] = overhead_ms
            jsonl.append(self._timing_path, timing.model_dump_json())

    def add(self, call: RecordedCall) -> None:
        with self._lock:
            if call.key in self._calls:
                raise ValueError(f"already recorded: {call.key}")
            jsonl.append(self.path, call.model_dump_json())
            self._calls[call.key] = call  # only once it is saved

    def get(self, key: RecordingKey) -> RecordedCall:
        if key not in self._calls:
            raise ReplayMismatch(f"no recording for {key}")
        return self._calls[key]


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
    unresolved: list[Decimal] = field(
        default_factory=list
    )  # upper bounds for calls that may have been billed
    model_ms: float = 0.0  # as recorded
    waited_ms: float = 0.0  # actually spent waiting for a response, which is almost nothing in a replay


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

    def overhead_ms(self, elapsed_ms: float) -> float | None:
        """The turn's time without the model. A replay reports what was measured live, or None."""
        measured = max(0.0, elapsed_ms - self.turns[-1].waited_ms)
        return self._source.overhead(self._key["case_id"], self._turn, measured)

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
        except ProviderError:
            # One retry, within the same time limit and recorded as its own call. Only failures that may pass
            # get this far: the source ends the run when the request itself is rejected.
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
        started = time.perf_counter()
        try:
            recorded = self._source.fetch(key, request, timeout_s)
        except FATAL as error:
            self.fatal = error
            self._source.stop(error)
            raise
        except Exception as error:
            self.fatal = HarnessFailure(f"the harness failed: {type(error).__name__}: {error}")
            self._source.stop(self.fatal)
            raise self.fatal from error
        finally:
            self.turns[-1].waited_ms += (time.perf_counter() - started) * 1000
        self.turns[-1].model_ms += recorded.latency_ms
        self._elapsed_s += recorded.latency_ms / 1000
        if recorded.unresolved_usd is not None:
            self.turns[-1].unresolved.append(recorded.unresolved_usd)
        if recorded.error:
            raise ProviderError(recorded.error)
        return recorded


class Source:
    name: str
    failure: Exception | None = None  # what ended the run

    def stop(self, error: Exception) -> None:
        if self.failure is None:
            self.failure = error

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        raise NotImplementedError

    def overhead(self, case_id: str, turn_index: int, measured_ms: float) -> float | None:
        return measured_ms


# The provider is busy or we ask too often. Neither says anything about a configuration, so they are
# waited out.
_BUSY = {"provider_rate_limited", "provider_http_529"}
_BUSY_WAITS_S = (2, 5, 15, 30, 60)
_REJECTED = {"provider_credentials": "the API key", "provider_http_404": "the model name"}


def _is_rejection(error: str | None) -> bool:
    """Sending the same request again would fail the same way."""
    passing = {"provider_http_408", "provider_http_409"}
    return error == "provider_credentials" or (
        error is not None and error.startswith("provider_http_4") and error not in passing
    )


def _recorded(store: RecordingStore, key: RecordingKey, request: LLMRequest) -> RecordedCall:
    recorded = store.get(key)
    if recorded.request_digest != request_digest(request):
        raise ReplayMismatch(f"the request changed since it was recorded: {key}")
    if recorded.response is None:
        return recorded
    return recorded.model_copy(update={"response": recorded.response.model_copy(update={"replayed": True})})


class PromptCacheGap:
    """Keeps one pass from profiting from prompts that an earlier pass left in the provider's cache.

    Without it, whichever configuration runs second looks cheaper and faster. The cache lives five minutes
    after its last use, so the first call of a pass waits until that has gone by. `last_call` comes from the
    ledger, so this also holds between commands.
    """

    SECONDS = 310.0

    def __init__(
        self,
        last_call: float | None = None,
        timer: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._timer, self._sleep = timer, sleep
        self._last_call = last_call
        self._ready_at = 0.0
        self._lock = threading.Lock()

    def begin_pass(self) -> None:
        if self._last_call is not None:
            self._ready_at = self._last_call + self.SECONDS

    def wait(self) -> None:
        with self._lock:  # calls that arrive meanwhile wait here too
            left = min(
                self._ready_at - self._timer(), self.SECONDS
            )  # the system clock may have been set back
            if left > 0:
                print(f"waiting {left:.0f} s for the provider's prompt cache to expire", file=sys.stderr)
                self._sleep(left)
            self._ready_at = 0.0

    def called(self) -> None:
        self._last_call = self._timer()


class LiveSource(Source):
    """Calls the provider and records each response. A call that is already recorded is not paid for again,
    so an interrupted run continues where it stopped.
    """

    def __init__(
        self,
        provider: Provider,
        store: RecordingStore,
        budget: Budget,
        prices: PriceBook,
        gap: PromptCacheGap | None = None,
        recording_id: str = "",
    ) -> None:
        self._gap = gap or PromptCacheGap()
        self._recording_id = recording_id
        self._admission = threading.Lock()
        self._called: set[tuple[str, int]] = set()  # turns with a call from this command
        self.name = provider.name
        self._provider, self._store, self._budget, self._prices = provider, store, budget, prices
        self._reused: set[tuple[str, int]] = set()  # turns with a call from an earlier command
        self._started = False
        self._start_lock = threading.Lock()

    def stop(self, error: Exception) -> None:
        with self._admission:  # once this returns, no new call can be paid for
            super().stop(error)

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        if key in self._store:
            self._reused.add((key.case_id, key.turn_index))
            return _recorded(self._store, key, request)
        self._gap.wait()
        for wait_s in (*_BUSY_WAITS_S, None):
            if self.failure:
                raise RunStopped(str(self.failure))
            with self._start_lock:
                if not self._started:
                    self._store.begin_session(time.time())
                    self._started = True
            recorded = self._call(key, request, timeout_s)
            if recorded.error not in _BUSY:
                self._called.add((key.case_id, key.turn_index))
                self._store.add(recorded)
                return recorded
            if wait_s is not None:
                time.sleep(wait_s)
        # Not recorded: it says nothing about the system, and the run can be resumed later.
        raise ProviderUnusable(
            f"the provider stayed busy ({recorded.error}). Run the same command again later"
        )

    def overhead(self, case_id: str, turn_index: int, measured_ms: float) -> float | None:
        turn = (case_id, turn_index)
        if turn in self._reused and turn not in self._called:
            return self._store.overhead(case_id, turn_index)
        # A time measured now belongs to the answer only if this command made every call of the turn.
        overhead = None if turn in self._reused else measured_ms
        self._store.add_overhead(case_id, turn_index, overhead)
        return overhead

    def _call(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        digest = request_digest(request)
        # A token is at least one byte, so this is never too low. The margin covers the API's own tool prompt.
        tokens = len(json.dumps(request.model_dump(mode="json")).encode()) + 1000
        reserved = self._prices.worst_case(request.model, tokens, request.max_output_tokens)
        label = f"{self._recording_id}/{key.config_name}/{key.repetition}/{key.case_id}/{key.turn_index}"
        label += f"/{key.call_index}"
        # Paid for by a command that died before it could save the answer. It must not vanish from the report.
        lost = self._budget.paid_for(label) if self._recording_id else Decimal(0)
        with self._admission:
            if self.failure:
                raise RunStopped(str(self.failure))
            entry = self._budget.reserve(reserved, label)
        response, error = None, None
        cost: Decimal | None = None  # unknown until the provider says
        started = time.perf_counter()
        try:
            response = self._provider.complete(request, timeout_s)
        except ProviderError as failure:
            error = failure.code
        finally:
            latency_ms = (time.perf_counter() - started) * 1000  # before any bookkeeping of ours
            if response is not None:
                cost = self._prices.cost(request.model, response.usage)
            elif error in _BUSY or _is_rejection(error):
                cost = Decimal(0)  # turned away before any work was done
            self._budget.settle(entry, reserved if cost is None else cost)
            self._gap.called()
        if _is_rejection(error):
            raise ProviderUnusable(
                f"the provider rejected {_REJECTED.get(error or '', 'the request')} ({error})"
            )
        return RecordedCall(
            key=key,
            request_digest=digest,
            response=response,
            error=error,
            latency_ms=latency_ms,
            unresolved_usd=((reserved if cost is None else Decimal(0)) + lost) or None,
        )


class ReplaySource(Source):
    name = "replay"

    def __init__(self, store: RecordingStore) -> None:
        self._store = store

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        return _recorded(self._store, key, request)

    def overhead(self, case_id: str, turn_index: int, measured_ms: float) -> float | None:
        return self._store.overhead(case_id, turn_index)  # this machine's speed says nothing about that run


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
