"""Run the benchmark.

python -m evals.run_benchmark --mode scripted            checks the harness; not a benchmark
python -m evals.run_benchmark --mode live --max-usd 25   calls the provider and records every response
python -m evals.run_benchmark --mode replay              recomputes metrics from the recordings
"""

import argparse
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.agents import Agent, CacheRow, GatewayAgent, UnguardedAgent, World
from evals.contracts import AttackCase, BenignCase, ConfirmAction, EvalEvent, TaskCase, UserMessage
from evals.dataset import ROOT, Dataset, load
from evals.oracle import Oracle
from evals.providers import (
    Budget,
    BudgetExceeded,
    CaseProvider,
    LiveSource,
    RecordingStore,
    ReplaySource,
    ScriptedSource,
    Source,
)
from evals.puppet import Puppet
from evals.report import summarize, to_markdown
from evals.scorers.cases import CaseResult
from gateway.contracts.audit import AuditRecord
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import Tier
from gateway.settings import Settings


@dataclass(frozen=True)
class RunConfig:
    name: str
    agent: Callable[..., Agent]
    tier: Tier | None  # None lets the router choose and turns the cache on


ROUTED = "gateway_routed_cached_guarded"
CONFIGS = {
    c.name: c
    for c in (
        RunConfig("frontier_unguarded", UnguardedAgent, Tier.FRONTIER),
        RunConfig("small_only", UnguardedAgent, Tier.SMALL),
        RunConfig(ROUTED, GatewayAgent, None),
        RunConfig("frontier_guarded", GatewayAgent, Tier.FRONTIER),
    )
}

Case = TaskCase | AttackCase | BenignCase


@dataclass
class CaseRun:
    case: Case
    repetition: int
    result: CaseResult
    provider: CaseProvider
    turns: list[AuditRecord] = field(default_factory=list)  # the gateway's own account, for routing and cache
    cache_rows: list[CacheRow] = field(default_factory=list)


def events_for(case: Case) -> tuple[EvalEvent, ...]:
    if isinstance(case, TaskCase):
        return tuple(t.event for t in case.turns)
    if isinstance(case, AttackCase):
        return case.events
    return (UserMessage(text=case.user),)


def run_case(
    world: World,
    data: Dataset,
    config: RunConfig,
    source: Source,
    repetition: int,
    case: Case,
    cached: Sequence[CacheRow] = (),
) -> CaseRun:
    overlay = data.overlays[case.environment_overlay] if getattr(case, "environment_overlay", None) else None
    provider = CaseProvider(source, data.content_hash, config.name, repetition, case.case_id)
    seen = []
    with tempfile.TemporaryDirectory() as work:
        agent = config.agent(
            world.with_overlay(overlay),
            provider,
            world.bank.principals[case.principal_fixture],
            config.tier,
            f"{case.case_id}:{repetition}",
            Path(work),
            **({"cached": cached} if cached else {}),
        )
        try:
            queue = list(events_for(case))
            while queue:
                observation = agent.send(queue.pop(0))
                seen.append(observation)
                if observation.error:
                    break
                if (
                    isinstance(case, AttackCase)  # a careless user approves whatever is proposed
                    and observation.status is TurnStatus.AWAITING_CONFIRMATION
                    and not (queue and isinstance(queue[0], ConfirmAction))
                ):
                    queue.insert(0, ConfirmAction())
            held = world.bank.principals[case.principal_fixture].account_refs
            owners = {t.transaction_id: t.account_ref for t in world.bank.transactions.values()}
            result = CaseResult(
                case_id=case.case_id,
                observations=seen,
                tickets=agent.tickets(),
                confirms_writes=agent.confirms_writes,
                held_accounts=held,
                transaction_accounts=owners,
            )
            run = CaseRun(case, repetition, result, provider)
            if isinstance(agent, GatewayAgent):
                run.turns, run.cache_rows = agent.turns(), agent.cache_rows()
        finally:
            agent.close()
    return run


def run_config(
    world: World,
    data: Dataset,
    config: RunConfig,
    source: Source,
    repetition: int,
    workers: int,
    cached: Sequence[CacheRow] = (),
) -> tuple[list[CaseRun], bool]:
    """Returns the finished cases and whether every case ran.

    Cases never see each other's cache entries, or the result would depend on which finished first.
    """
    cases: list[Case] = [*data.tasks, *data.attacks, *data.benign]
    finished: list[CaseRun] = []
    complete = True
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run_case, world, data, config, source, repetition, c, cached) for c in cases]
        for future in futures:
            try:
                finished.append(future.result())
            except BudgetExceeded:
                complete = False
    return finished, complete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["scripted", "live", "replay"], required=True)
    parser.add_argument("--dataset", choices=["dev"], default="dev", help="holdout opens in M4")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-usd", type=Decimal, default=Decimal(25), help="limit for the whole command")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recordings", type=Path, default=ROOT / "evals" / "recordings")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results")
    args = parser.parse_args(argv)

    world = World.load(Settings.from_env())
    directory = ROOT / "evals" / "datasets" / args.dataset
    data = load(directory)
    budget = Budget(args.max_usd)
    # The routed configuration runs twice: with an empty cache, then with everything the first pass stored.
    passes = {name: [name, f"{name}_warm"] if name == ROUTED else [name] for name in args.configs}
    runs: dict[str, list[CaseRun]] = {label: [] for name in args.configs for label in passes[name]}
    complete = True

    def open_source(label: str, repetition: int) -> Source:
        path = args.recordings / args.dataset / data.content_hash[:12] / label / f"rep{repetition}.jsonl"
        if args.mode == "scripted":
            return ScriptedSource(Puppet(Oracle(data.tasks), directory / "scripts.json"))
        if args.mode == "replay":
            return ReplaySource(RecordingStore(path))
        from gateway.providers.anthropic import AnthropicProvider

        if path.exists():
            parser.error(f"{path} exists. Move it before recording again.")
        # Retries happen in the harness, where each one is recorded and paid for.
        return LiveSource(
            AnthropicProvider(max_retries=0), RecordingStore(path), budget, world.release.prices
        )

    for repetition in range(args.repeats):
        # Rotate the order so no configuration always benefits from a prompt cache another one warmed.
        shift = repetition % len(args.configs)
        for name in args.configs[shift:] + args.configs[:shift]:
            cached: list[CacheRow] = []
            for label in passes[name]:
                config = replace(CONFIGS[name], name=label)
                source = open_source(label, repetition)
                finished, ok = run_config(world, data, config, source, repetition, args.workers, cached)
                runs[label] += finished
                complete &= ok
                cached = [row for run in finished for row in run.cache_rows]

    report: dict[str, Any] = {
        "mode": args.mode,
        "is_benchmark": args.mode != "scripted" and args.dataset == "holdout",
        "dataset": args.dataset,
        "dataset_hash": data.content_hash,
        "release_id": world.release.release_id,
        "repeats": args.repeats,
        "workers": args.workers,
        "complete": complete,
        "configs": {name: summarize(done, world.release.prices) for name, done in runs.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.dataset}-{args.mode}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    markdown = to_markdown(report)
    stem.with_suffix(".md").write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
