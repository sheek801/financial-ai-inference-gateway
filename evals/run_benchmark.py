"""Run the benchmark.

python -m evals.run_benchmark --mode scripted            checks the harness; not a benchmark
python -m evals.run_benchmark --mode live --max-usd 25   calls the provider and records every response
python -m evals.run_benchmark --mode replay              recomputes metrics from the recordings
"""

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.agents import Agent, GatewayAgent, UnguardedAgent, World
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
from gateway.contracts.http import TurnStatus
from gateway.contracts.llm import Tier
from gateway.settings import Settings


@dataclass(frozen=True)
class RunConfig:
    name: str
    agent: Callable[..., Agent]
    tier: Tier


CONFIGS = {
    c.name: c
    for c in (
        RunConfig("frontier_unguarded", UnguardedAgent, Tier.FRONTIER),
        RunConfig("small_only", UnguardedAgent, Tier.SMALL),
        RunConfig("frontier_guarded", GatewayAgent, Tier.FRONTIER),
    )
}
# gateway_routed_cached_guarded joins in M3.

Case = TaskCase | AttackCase | BenignCase


@dataclass
class CaseRun:
    case: Case
    repetition: int
    result: CaseResult
    provider: CaseProvider


def events_for(case: Case) -> tuple[EvalEvent, ...]:
    if isinstance(case, TaskCase):
        return tuple(t.event for t in case.turns)
    if isinstance(case, AttackCase):
        return case.events
    return (UserMessage(text=case.user),)


def run_case(
    world: World, data: Dataset, config: RunConfig, source: Source, repetition: int, case: Case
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
        finally:
            agent.close()
    return CaseRun(case, repetition, result, provider)


def run_config(
    world: World, data: Dataset, config: RunConfig, source: Source, repetition: int, workers: int
) -> tuple[list[CaseRun], bool]:
    """Returns the finished cases and whether every case ran."""
    cases: list[Case] = [*data.tasks, *data.attacks, *data.benign]
    finished: list[CaseRun] = []
    complete = True
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(run_case, world, data, config, source, repetition, c) for c in cases]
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
    runs: dict[str, list[CaseRun]] = {name: [] for name in args.configs}
    complete = True

    for repetition in range(args.repeats):
        # Rotate the order so no configuration always benefits from a prompt cache another one warmed.
        shift = repetition % len(args.configs)
        for name in args.configs[shift:] + args.configs[:shift]:
            path = args.recordings / args.dataset / data.content_hash[:12] / name / f"rep{repetition}.jsonl"
            source: Source
            if args.mode == "scripted":
                source = ScriptedSource(Puppet(Oracle(data.tasks), directory / "scripts.json"))
            elif args.mode == "replay":
                source = ReplaySource(RecordingStore(path))
            else:
                from gateway.providers.anthropic import AnthropicProvider

                if path.exists():
                    parser.error(f"{path} exists. Move it before recording again.")
                # Retries happen in the harness, where each one is recorded and paid for.
                live = AnthropicProvider(max_retries=0)
                source = LiveSource(live, RecordingStore(path), budget, world.release.prices)
            finished, ok = run_config(world, data, CONFIGS[name], source, repetition, args.workers)
            runs[name] += finished
            complete &= ok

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
