"""Run the benchmark: the same cases through four configurations, then one report.

python -m evals.run_benchmark --mode scripted              checks the harness for free; not a benchmark
python -m evals.run_benchmark --mode live --dataset dev    calls the provider and records every response
python -m evals.run_benchmark --mode replay                recomputes a live run from its recordings, for free
python -m evals.run_benchmark --mode replay --check FILE   fails unless the result equals a published report

An interrupted live run continues where it stopped: calls that are already recorded are not paid for again.
"""

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals import holdout, provenance, review
from evals.agents import CacheRow, GatewayAgent, World
from evals.configs import CONFIGS, ROUTED, ROUTED_WARM, RunConfig
from evals.contracts import AttackCase, BenignCase, ConfirmAction, EvalEvent, TaskCase, UserMessage
from evals.dataset import ROOT, Dataset, load
from evals.ledger import LEDGER, LIMIT_USD, Budget, BudgetExceeded, LedgerDamaged, check_limit
from evals.oracle import Oracle
from evals.projection import project, with_estimated_usage
from evals.providers import (
    FATAL,
    CaseProvider,
    LiveSource,
    PromptCacheGap,
    RecordingStore,
    ReplaySource,
    RunStopped,
    ScriptedSource,
    Source,
)
from evals.puppet import Puppet
from evals.report import MIN_COVERAGE, compare, routing_quality, summarize, to_markdown
from evals.scorers.cases import CaseResult
from evals.throughput import measure_all
from gateway.contracts.audit import AuditRecord
from gateway.contracts.http import TurnStatus
from gateway.contracts.registry import ModelConfig
from gateway.providers.base import Provider
from gateway.settings import Settings

Case = TaskCase | AttackCase | BenignCase
_LOAD = {"requests": 400, "concurrency": 16, "model_ms": 200.0}
# What a replay must reproduce. The rest describes the run itself.
_RESULTS = (
    "dataset_hash",
    "release_id",
    "repeats",
    "configs",
    "comparisons",
    "routing_quality",
    "throughput",
)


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
    dataset_hash: str | None = None,
    unfinished: list[CaseProvider] | None = None,
) -> CaseRun:
    overlay = data.overlays[case.environment_overlay] if getattr(case, "environment_overlay", None) else None
    provider = CaseProvider(source, dataset_hash or data.content_hash, config.name, repetition, case.case_id)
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
            if source.failure:
                raise RunStopped(str(source.failure))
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
                policies={c.chunk_id: c.text for c in world.core.chunks},
            )
            run = CaseRun(case, repetition, result, provider)
            if isinstance(agent, GatewayAgent):
                run.turns, run.cache_rows = agent.turns(), agent.cache_rows()
        except (BudgetExceeded, RunStopped):
            if unfinished is not None:
                unfinished.append(provider)
            raise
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
    dataset_hash: str | None = None,
    unfinished: list[CaseProvider] | None = None,
) -> tuple[list[CaseRun], bool]:
    """Returns the finished cases and whether every case ran. Adds those the limit cut off to `unfinished`.

    Any other problem that ends the run is raised, once no case can make another call.

    Cases never see each other's cache entries, or the result would depend on which finished first.
    """
    cases: list[Case] = [*data.tasks, *data.attacks, *data.benign]
    finished: list[CaseRun] = []
    pool = ThreadPoolExecutor(workers)
    try:
        futures = [
            pool.submit(
                run_case, world, data, config, source, repetition, c, cached, dataset_hash, unfinished
            )
            for c in cases
        ]
        for future in futures:
            try:
                finished.append(future.result())
            except FATAL:
                continue
    except BaseException as error:  # also Ctrl-C
        source.stop(RunStopped(type(error).__name__))
        raise
    finally:
        pool.shutdown(cancel_futures=True)
    if source.failure and not isinstance(source.failure, BudgetExceeded):
        raise source.failure
    return finished, source.failure is None


def _live_provider(models: Sequence[ModelConfig]) -> Provider:
    from gateway.providers.factory import build

    if len({m.provider for m in models}) > 1:
        raise SystemExit("a live run needs both tiers on the same provider")
    if models[0].provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("set ANTHROPIC_API_KEY for a live run")
    # Retries happen in the harness, where each one is recorded and paid for.
    return build(models[0], max_retries=0)


def _select(data: Dataset, case_ids: Sequence[str]) -> Dataset:
    known = {c.case_id for c in (*data.tasks, *data.attacks, *data.benign)}
    if unknown := set(case_ids) - known:
        raise SystemExit(f"unknown cases: {sorted(unknown)}")
    kept = {
        kind: tuple(c for c in getattr(data, kind) if c.case_id in case_ids)
        for kind in ("tasks", "attacks", "benign")
    }
    return replace(data, **kept)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["scripted", "live", "replay"], required=True)
    parser.add_argument("--dataset", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--cases", nargs="+", help="only these case IDs, for a cheap first live check")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--max-usd", type=Decimal, help="limit for all live commands together; the first one sets it"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recordings", type=Path, default=ROOT / "evals" / "recordings")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results")
    parser.add_argument("--check", type=Path, help="with --mode replay: a published report to compare with")
    args = parser.parse_args(argv)
    for name in ("configs", "cases"):
        chosen = getattr(args, name) or []
        if len(set(chosen)) < len(chosen):
            parser.error(f"--{name} lists something twice")
    if args.max_usd is not None:
        try:
            check_limit(args.max_usd)
        except ValueError as error:
            parser.error(f"--max-usd: {error}")
    if args.repeats < 1 or args.workers < 1:
        parser.error("--repeats and --workers must be at least 1")
    if args.check and args.mode != "replay":
        parser.error("--check needs --mode replay")
    if args.dataset == "holdout" and args.mode == "scripted":
        parser.error("scripted runs print failures by case, so they may only use dev")
    return args


def _why_not_benchmark(args: argparse.Namespace, complete: bool, configs: dict[str, Any]) -> list[str]:
    reasons = {
        "The model was scripted.": args.mode == "scripted",
        "It used the dev set, which the system was tuned on.": args.dataset != "holdout",
        "It ran only some of the cases.": bool(args.cases),
        "It ran only some of the configurations.": set(args.configs) != set(CONFIGS),
        "It ran only once.": args.repeats < 2,
        "It stopped at the spending limit.": not complete,
        "Some turns have no recorded time.": any(c["latency_ms"] is None for c in configs.values()),
        "Too many cases ended in an error to compare configurations.": any(
            c["coverage"] < MIN_COVERAGE for c in configs.values()
        ),
    }
    return [reason for reason, applies in reasons.items() if applies]


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    # Some of the cases are a trial. It gets its own recordings and report, so that it cannot affect a
    # full run.
    name = f"{args.dataset}-trial" if args.cases else args.dataset
    stem = args.out / f"{name}-{args.mode}"
    published = None
    if args.check:  # read before anything is written
        output = stem.with_suffix(".json")
        if args.check.resolve() == output.resolve() or (output.exists() and args.check.samefile(output)):
            raise SystemExit("--check needs a copy: this run would overwrite that file")
        published = json.loads(args.check.read_text())
        if missing := [n for n in _RESULTS if n not in published]:
            raise SystemExit(f"{args.check} is not a benchmark report: it has no {', '.join(missing)}")

    directory = ROOT / "evals" / "datasets" / args.dataset
    if not directory.exists():
        raise SystemExit(f"{directory} does not exist; the holdout is merged after tuning is frozen")
    full = load(directory)  # refuses to open the holdout before the freeze
    settings = Settings.from_env()
    if args.dataset == "holdout":
        if full.content_hash != holdout.expected_hash(ROOT):
            raise SystemExit("the holdout is not the one that was locked before tuning")
        if settings.release_id != Settings.release_id:
            raise SystemExit("unset GATEWAY_RELEASE: the holdout runs on the frozen release")
    data = _select(full, args.cases) if args.cases else full
    world = World.load(settings)
    prices = world.release.prices
    recordings = args.recordings / name / full.content_hash[:12]

    live = _live_provider(list(world.release.models.values())) if args.mode == "live" else None
    details = provenance.live_details(live.name, args.workers) if live else None
    recorded: dict[str, Any] = {}
    budget = None
    try:
        if args.mode != "scripted":
            recorded = provenance.verify(
                recordings, provenance.system(world, full.content_hash), live=details
            )
        if live:
            budget = Budget(args.max_usd, _ledger())
    except (provenance.WrongSystem, LedgerDamaged) as error:
        raise SystemExit(str(error)) from None
    gap = PromptCacheGap(budget.last_call_at if budget else None)
    stores: dict[str, RecordingStore] = {}

    def open_source(label: str, repetition: int) -> Source:
        if args.mode == "scripted":
            puppet = Puppet(Oracle(data.tasks), directory / "scripts.json")
            return ScriptedSource(with_estimated_usage(puppet))
        store = RecordingStore(recordings / label / f"rep{repetition}.jsonl")
        stores[f"{label}, run {repetition + 1}"] = store
        if live and budget:
            gap.begin_pass()
            return LiveSource(live, store, budget, prices, gap, recorded["recording_id"])
        return ReplaySource(store)

    # The routed configuration runs twice: with an empty cache, then with everything the first pass stored.
    passes = {n: [n, ROUTED_WARM] if n == ROUTED and not args.cases else [n] for n in args.configs}
    labels = [label for n in args.configs for label in passes[n]]
    runs: dict[str, list[CaseRun]] = {label: [] for label in labels}
    unfinished: dict[str, list[CaseProvider]] = {label: [] for label in labels}
    complete = True
    try:
        for repetition in range(args.repeats):
            # Rotate the order, so that a slow or busy hour does not always hit the same configuration.
            shift = repetition % len(args.configs)
            for config_name in args.configs[shift:] + args.configs[:shift]:
                cached: list[CacheRow] = []
                for label in passes[config_name]:
                    if not complete:
                        break
                    finished, complete = run_config(
                        world,
                        data,
                        replace(CONFIGS[config_name], name=label),
                        open_source(label, repetition),
                        repetition,
                        args.workers,
                        cached,
                        full.content_hash,
                        unfinished[label],
                    )
                    runs[label] += finished
                    cached = [row for run in finished for row in run.cache_rows]
    except FATAL as error:
        raise SystemExit(str(error)) from None
    finally:
        if budget:
            budget.close()

    planned = len(data.tasks) + len(data.attacks) + len(data.benign)
    configs = {n: summarize(done, prices, unfinished[n], planned * args.repeats) for n, done in runs.items()}
    why_not = _why_not_benchmark(args, complete, configs)
    limit = budget.max_usd if budget else args.max_usd or LIMIT_USD
    report: dict[str, Any] = {
        "mode": args.mode,
        "is_benchmark": not why_not,
        "why_not_benchmark": why_not,
        "dataset": args.dataset,
        "dataset_hash": full.content_hash,
        "release_id": world.release.release_id,
        "commit": holdout.commit(ROOT),
        "repeats": args.repeats,
        "workers": recorded.get("workers", args.workers),
        "complete": complete,
        "resumed_passes": sorted(n for n, store in stores.items() if store.sessions > 1),
        "configs": configs,
        "comparisons": compare(runs, prices),
        "routing_quality": routing_quality(runs),
        "throughput": _throughput(args, world, recordings),
    }
    if args.mode == "scripted" and not args.cases:
        manifest = json.loads((ROOT / "evals" / "datasets" / "MANIFEST.json").read_text())
        counts = {kind: manifest["holdout"]["counts"][kind] for kind in ("tasks", "attacks", "benign")}
        report["projection"] = project(runs, args.repeats, counts, prices, limit)

    args.out.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    review.write(runs, stem.with_suffix(".review.md"))
    markdown = to_markdown(report)
    stem.with_suffix(".md").write_text(markdown)
    print(markdown)
    if budget:
        print(f"Spent so far in all live commands: ${budget.spent:.2f} of ${budget.max_usd}.")
    return 0 if published is None else _check(report, published)


def _ledger() -> Path:
    return LEDGER


def _throughput(args: argparse.Namespace, world: World, recordings: Path) -> dict[str, Any] | None:
    """Measured on this machine with a stand-in model, and saved with a live run so a replay can report it."""
    if args.cases:
        return None
    saved = recordings / "throughput.json"
    if args.mode != "scripted" and saved.exists():
        return json.loads(saved.read_text())
    if args.mode == "replay":
        return None
    dev = load(ROOT / "evals" / "datasets" / "dev")  # always the same load, whichever dataset is scored
    measured = measure_all(world, dev, args.configs, **_LOAD)  # type: ignore[arg-type]
    if args.mode == "live" and set(args.configs) == set(CONFIGS):
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(measured, indent=2) + "\n")
    return measured


def _check(report: dict[str, Any], published: dict[str, Any]) -> int:
    current = json.loads(json.dumps(report))
    different = [name for name in _RESULTS if current[name] != published[name]]
    print(
        f"DIFFERENT from the published report: {different}" if different else "Equal to the published report."
    )
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
