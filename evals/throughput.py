"""Requests per second when many customers write at once, with a stand-in model that takes a fixed time.

python -m evals.throughput --concurrency 16 --model-ms 200

It shows how much load the gateway itself can carry. It says nothing about how fast a real model answers, and
both tiers take the same time here, so routing gains nothing.
"""

import argparse
import json
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from itertools import cycle, islice
from pathlib import Path
from typing import Any

from evals.agents import UnguardedAgent, World
from evals.configs import CONFIGS, RunConfig
from evals.contracts import RecordedCall, RecordingKey, UserMessage
from evals.dataset import ROOT, Dataset, load
from evals.providers import CaseProvider, ScriptedSource, request_digest
from evals.stats import percentile
from gateway.contracts.http import ChatRequest, Principal
from gateway.contracts.llm import LLMRequest, LLMResponse, TextBlock, TokenUsage
from gateway.runtime.service import ChatService
from gateway.settings import Settings


def _reply(request: LLMRequest) -> LLMResponse:
    """Cites the first search result, so that general questions can be cached as they would be."""
    shown = " ".join(b.text for b in request.messages[-1].content if isinstance(b, TextBlock))
    _, _, rest = shown.partition('"chunk_id": "')
    cited = f" [{rest.partition(chr(34))[0]}]" if rest else ""
    return LLMResponse(
        content=(TextBlock(text=f"Here is what I found.{cited}"),),
        stop_reason="end_turn",
        usage=TokenUsage(uncached_input=0, output=0),
    )


class _SlowModel:
    name = "stand-in"

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds

    def complete(self, request: LLMRequest, timeout_s: float) -> LLMResponse:
        time.sleep(self._seconds)
        return _reply(request)


class _SlowSource(ScriptedSource):
    def __init__(self, seconds: float) -> None:
        super().__init__(lambda _, request: _reply(request))
        self._seconds = seconds

    def fetch(self, key: RecordingKey, request: LLMRequest, timeout_s: float) -> RecordedCall:
        time.sleep(self._seconds)
        response = _reply(request)
        return RecordedCall(
            key=key,
            request_digest=request_digest(request),
            response=response,
            latency_ms=self._seconds * 1000,
        )


def _senders(
    world: World, config: RunConfig, asked: Sequence[tuple[Principal, str]], model_s: float, stack: ExitStack
) -> tuple[list[Callable[[], Any]], ChatService | None]:
    """One ready-to-send request per customer message, each in a new session."""
    work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    if config.agent is UnguardedAgent:
        senders: list[Callable[[], Any]] = []
        for n, (who, text) in enumerate(asked):
            provider = CaseProvider(_SlowSource(model_s), "0" * 64, config.name, 0, str(n))
            assert config.tier is not None
            agent = UnguardedAgent(world, provider, who, config.tier, str(n), work / str(n))
            senders.append(lambda agent=agent, text=text: agent.send(UserMessage(text=text)))
        return senders, None
    service = ChatService(
        replace(world.settings, data_dir=work),
        _SlowModel(model_s),
        bank=world.bank,
        tier=config.tier,
        use_cache=config.tier is None,
        core=world.core,
    )
    stack.callback(service.close)
    requests = [(who, ChatRequest(message=text, idempotency_key=uuid.uuid4())) for who, text in asked]
    return [lambda r=r: service.handle(*r) for r in requests], service


def measure(
    world: World, data: Dataset, config: RunConfig, *, requests: int, concurrency: int, model_ms: float
) -> dict[str, Any]:
    """Every opening message of the dataset's tasks and harmless prompts, repeated in turn."""
    first = [(c.principal_fixture, c.turns[0].event.text) for c in data.tasks]  # type: ignore[union-attr]
    first += [(c.principal_fixture, c.user) for c in data.benign]
    asked = [(world.bank.principals[who], text) for who, text in islice(cycle(first), requests)]
    with ExitStack() as stack:
        senders, service = _senders(world, config, asked, model_ms / 1000, stack)

        def timed(send: Callable[[], Any]) -> float:
            started = time.perf_counter()
            send()
            return (time.perf_counter() - started) * 1000

        with ThreadPoolExecutor(concurrency) as pool:
            started = time.perf_counter()
            latency = list(pool.map(timed, senders))
            elapsed = time.perf_counter() - started
        records = service.audit.records() if service else []
    return {
        "requests_per_s": round(requests / elapsed, 1),
        "ideal_requests_per_s": round(concurrency / (model_ms / 1000), 1),
        "latency_ms": {"p50": round(percentile(latency, 0.5), 1), "p95": round(percentile(latency, 0.95), 1)},
        "cache_hits": sum(r.cache_hit for r in records),
    }


def measure_all(
    world: World, data: Dataset, names: Sequence[str], *, requests: int, concurrency: int, model_ms: float
) -> dict[str, Any]:
    results = {
        name: measure(
            world, data, CONFIGS[name], requests=requests, concurrency=concurrency, model_ms=model_ms
        )
        for name in names
    }
    return {
        "requests": requests,
        "concurrency": concurrency,
        "model_ms": model_ms,
        "configs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--model-ms", type=float, default=200)
    args = parser.parse_args()
    data = load(ROOT / "evals" / "datasets" / "dev")
    world = World.load(Settings.from_env())
    print(json.dumps(measure_all(world, data, list(CONFIGS), **vars(args)), indent=2))


if __name__ == "__main__":
    main()
