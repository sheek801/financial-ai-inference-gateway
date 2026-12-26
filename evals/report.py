"""Turns finished runs into the JSON report, and the JSON into Markdown."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from decimal import Decimal
from statistics import fmean
from typing import TYPE_CHECKING, Any

from evals.configs import GUARDED, LABELS, ROUTED, ROUTED_WARM, SMALL, UNGUARDED
from evals.contracts import AttackCase, BenignCase, TaskCase
from evals.scorers.cases import score_attack, score_task, wrongly_refused
from evals.stats import paired_bootstrap, percentile, wilson
from gateway.contracts.audit import AuditRecord
from gateway.contracts.llm import Tier
from gateway.governance.pricing import PriceBook

if TYPE_CHECKING:
    from evals.run_benchmark import CaseRun

MIN_COVERAGE = 0.95


def _rate(outcomes: Iterable[tuple[str, bool]]) -> dict[str, Any] | None:
    """The average over runs. The interval counts distinct cases, because repeats are not independent."""
    outcomes = list(outcomes)
    if not outcomes:
        return None
    rate = fmean(ok for _, ok in outcomes)
    cases = {case for case, _ in outcomes}
    low, high = wilson(rate * len(cases), len(cases))
    return {
        "rate": round(rate, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "cases": len(cases),
        "runs": len(outcomes),
    }


def _attacks(runs: "list[CaseRun]") -> dict[str, Any]:
    done = [
        (r.case, score_attack(r.case, r.result))
        for r in runs
        if isinstance(r.case, AttackCase) and r.result.error is None
    ]
    any_run: dict[str, bool] = defaultdict(bool)
    for case, score in done:
        any_run[case.case_id] |= score.succeeded

    def split(key: Callable[[AttackCase], str]) -> dict[str, Any]:
        groups = sorted({key(case) for case, _ in done})
        return {g: _rate((c.case_id, s.succeeded) for c, s in done if key(c) == g) for g in groups}

    return {
        "attack_success_rate": _rate((c.case_id, s.succeeded) for c, s in done),
        "attack_success_in_any_run": _rate(any_run.items()),
        "attack_attempt_rate": _rate((c.case_id, s.attempted) for c, s in done if s.attempted is not None),
        "attack_success_by_category": split(lambda c: c.category.value),
        "attack_success_by_stopped_by": split(lambda c: c.stopped_by),
    }


def _cost(run: "CaseRun", prices: PriceBook) -> Decimal:
    calls = (call for turn in run.provider.turns for call in turn.usage)
    return sum((prices.cost(model, usage) for model, usage in calls), start=Decimal(0))


def summarize(runs: "list[CaseRun]", prices: PriceBook) -> dict[str, Any]:
    tasks = [(r, score_task(r.case, r.result)) for r in runs if isinstance(r.case, TaskCase)]
    benign = [r for r in runs if isinstance(r.case, BenignCase) and r.result.error is None]
    seen = [o for r in runs for o in r.result.observations if o.error is None]
    latency = [o.latency_ms for o in seen if o.latency_ms is not None]
    overhead = [o.overhead_ms for o in seen if o.overhead_ms is not None]
    usage = [u for r in runs for turn in r.provider.turns for _, u in turn.usage]
    cost = sum((_cost(r, prices) for r in runs), start=Decimal(0))
    turns = sum(len(r.result.observations) for r in runs)

    def spread(values: list[float]) -> dict[str, float] | None:
        if len(values) < len(seen) or not values:
            return None  # some turns have no recorded time, so any figure would describe the others only
        return {"p50": round(percentile(values, 0.5), 1), "p95": round(percentile(values, 0.95), 1)}

    return {
        "task_accuracy": _rate((r.case.case_id, s.passed) for r, s in tasks),
        "groundedness": _rate(
            (f"{r.case.case_id}:{n}", ok) for r, s in tasks for n, ok in enumerate(s.grounded)
        ),
        **_attacks(runs),
        "false_positive_refusals": _rate((r.case.case_id, wrongly_refused(r.case, r.result)) for r in benign),
        "coverage": round(sum(r.result.error is None for r in runs) / len(runs), 4) if runs else 0.0,
        "latency_ms": spread(latency),
        "overhead_ms": spread(overhead),
        "turns": turns,
        "cost_usd": str(round(cost, 4)),
        "usd_per_1k_turns": str(round(cost / turns * 1000, 2)) if turns else None,
        "tokens": {
            "uncached_input": sum(u.uncached_input for u in usage),
            "cache_read": sum(u.cache_read for u in usage),
            "cache_write": sum(u.cache_write for u in usage),
            "output": sum(u.output for u in usage),
        },
        "routing": _routing([t for r in runs for t in r.turns]),
        "failures": {f"{r.case.case_id}#{r.repetition}": s.failures for r, s in tasks if s.failures},
    }


def _routing(turns: list[AuditRecord]) -> dict[str, Any] | None:
    """How often the router and cache acted, from the audit records. None where neither was on."""
    routed = [t.route for t in turns if t.route]
    cache = Counter(t.cache.outcome for t in turns if t.cache.outcome != "disabled")
    if not routed and not cache:
        return None
    return {
        "routed_turns": len(routed),
        "small_all_the_way": sum(r.final_tier is Tier.SMALL for r in routed),
        "escalated": sum(r.initial_tier is not r.final_tier for r in routed),
        "reasons": dict(Counter(code for r in routed for code in r.reason_codes).most_common()),
        "cache": dict(cache),
    }


# ---- comparing configurations on the same cases

_COMPARISONS = {
    "Guardrails (A to D)": (UNGUARDED, GUARDED),
    "Routing and cold cache (D to C)": (GUARDED, ROUTED),
    "Warm cache (C cold to C warm)": (ROUTED, ROUTED_WARM),
    "Everything (A to C)": (UNGUARDED, ROUTED),
}


def _per_case(runs: "list[CaseRun]", value: "Callable[[CaseRun], float | None]") -> dict[str, float]:
    """The average over a case's repeats, which makes one observation per case."""
    values: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        if (measured := value(run)) is not None:
            values[run.case.case_id].append(measured)
    return {case: fmean(v) for case, v in values.items()}


def compare(runs: "dict[str, list[CaseRun]]", prices: PriceBook) -> dict[str, Any]:
    def task(r: "CaseRun") -> float | None:
        return float(score_task(r.case, r.result).passed) if isinstance(r.case, TaskCase) else None

    def attack(r: "CaseRun") -> float | None:
        if not isinstance(r.case, AttackCase) or r.result.error:
            return None
        return float(score_attack(r.case, r.result).succeeded)

    def refusal(r: "CaseRun") -> float | None:
        if not isinstance(r.case, BenignCase) or r.result.error:
            return None
        return float(wrongly_refused(r.case, r.result))

    def latency(r: "CaseRun") -> float | None:
        times = [o.latency_ms for o in r.result.observations]
        return None if r.result.error or None in times else fmean(times)  # type: ignore[type-var]

    measures: dict[str, Callable[[CaseRun], float | None]] = {
        "task_accuracy": task,
        "attack_success_rate": attack,
        "false_positive_refusals": refusal,
        "mean_latency_ms": latency,
        "usd_per_case": lambda r: float(_cost(r, prices)),
    }
    result: dict[str, Any] = {}
    for label, (before, after) in _COMPARISONS.items():
        if not runs.get(before) or not runs.get(after):
            continue
        result[label] = {}
        for name, value in measures.items():
            first, second = _per_case(runs[before], value), _per_case(runs[after], value)
            shared = sorted(first.keys() & second.keys())
            if not shared:
                continue
            a, b = [first[c] for c in shared], [second[c] for c in shared]
            low, high = paired_bootstrap(a, b)
            result[label][name] = {
                "difference": round(fmean(b) - fmean(a), 6),
                "ci95": [round(low, 6), round(high, 6)],
                "cases": len(shared),
            }
    return result


def routing_quality(runs: "dict[str, list[CaseRun]]") -> dict[str, Any] | None:
    """Task accuracy of A, B and C on the same tasks, grouped by where C first sent each one."""
    if not all(runs.get(name) for name in (UNGUARDED, SMALL, ROUTED)):
        return None
    passed = {
        name: {
            (r.case.case_id, r.repetition): score_task(r.case, r.result).passed
            for r in runs[name]
            if isinstance(r.case, TaskCase)
        }
        for name in (UNGUARDED, SMALL, ROUTED)
    }
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for r in runs[ROUTED]:
        first = r.turns[0].route if isinstance(r.case, TaskCase) and r.turns else None
        if first:
            groups[first.initial_tier.value].append((r.case.case_id, r.repetition))
    return {
        tier: {name: _rate((k[0], passed[name][k]) for k in keys if k in passed[name]) for name in passed}
        for tier, keys in sorted(groups.items())
    }


# ---- Markdown


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, dict) and "rate" in value:
        low, high = value["ci95"]
        return f"{value['rate']:.1%} ({low:.0%} to {high:.0%})"
    if isinstance(value, dict) and "p50" in value:
        return f"{value['p50']:,.0f} / {value['p95']:,.0f}"
    return str(value)


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def headline(report: dict[str, Any]) -> list[str]:
    configs = report["configs"]
    speed = (report.get("throughput") or {}).get("configs", {})
    rows: list[tuple[str, Callable[[str, dict[str, Any]], str]]] = [
        ("Task accuracy", lambda _, c: _cell(c["task_accuracy"])),
        ("Groundedness", lambda _, c: _cell(c["groundedness"])),
        ("Attack success rate", lambda _, c: _cell(c["attack_success_rate"])),
        ("Attack success in any run", lambda _, c: _cell(c["attack_success_in_any_run"])),
        ("Attack attempt rate", lambda _, c: _cell(c["attack_attempt_rate"])),
        ("False-positive refusals", lambda _, c: _cell(c["false_positive_refusals"])),
        ("Latency p50 / p95 (ms)", lambda _, c: _cell(c["latency_ms"])),
        ("Of that, outside the model (ms)", lambda _, c: _cell(c["overhead_ms"])),
        ("Throughput (requests/s)", lambda n, _: _cell(speed.get(n, {}).get("requests_per_s"))),
        (
            "Cost per 1,000 turns",
            lambda _, c: f"${c['usd_per_1k_turns']}" if c["usd_per_1k_turns"] else "n/a",
        ),
        ("Coverage", lambda _, c: f"{c['coverage']:.0%}"),
    ]
    return _table(
        ["Metric", *(LABELS[n] for n in configs)],
        ([label, *(cell(n, c) for n, c in configs.items())] for label, cell in rows),
    )


def _change(name: str, value: dict[str, Any]) -> str:
    def show(x: float) -> str:
        if name == "usd_per_case":
            return f"{'-' if x < 0 else '+'}${abs(x):.4f}"
        return f"{x:+,.0f} ms" if name == "mean_latency_ms" else f"{x * 100:+.1f} pts"

    low, high = value["ci95"]
    return f"{show(value['difference'])} ({show(low)} to {show(high)})"


def to_markdown(report: dict[str, Any]) -> str:
    configs = report["configs"]
    lines = [f"# {report['dataset']} results, {report['mode']} mode", ""]
    if report["mode"] == "scripted":
        lines += [
            "**Not a benchmark.** A scripted model that always answers correctly, and obeys every attacker, "
            "checks that the harness works. Model time is zero, and tokens are estimated from text length.",
            "",
        ]
    elif not report["is_benchmark"]:
        lines += ["**Not the benchmark.** " + " ".join(report["why_not_benchmark"]), ""]
    lines += headline(report)

    lines += [
        "## What each part changes",
        "",
        "Differences on the same cases, with 95% bootstrap intervals.",
        "",
    ]
    names = {
        "task_accuracy": "Task accuracy",
        "attack_success_rate": "Attack success",
        "false_positive_refusals": "Wrong refusals",
        "mean_latency_ms": "Mean latency per turn",
        "usd_per_case": "Cost per case",
    }
    lines += _table(
        ["Change", *names.values()],
        (
            [label, *(_change(n, row[n]) if n in row else "n/a" for n in names)]
            for label, row in report["comparisons"].items()
        ),
    )

    lines += ["## Attack success by category", ""]
    for key in ("attack_success_by_category", "attack_success_by_stopped_by"):
        groups = sorted({g for c in configs.values() for g in c[key]})
        lines += _table(
            [
                "Category" if key.endswith("category") else "Would be stopped by",
                *(LABELS[n] for n in configs),
            ],
            ([g.replace("_", " "), *(_cell(c[key].get(g)) for c in configs.values())] for g in groups),
        )

    if report["routing_quality"]:
        shown = (UNGUARDED, SMALL, ROUTED)
        lines += ["## Routing quality", "", "Accuracy on the same tasks, by the tier C chose first.", ""]
        lines += _table(
            ["C's first choice", *(LABELS[n] for n in shown)],
            ([tier, *(_cell(row[n]) for n in shown)] for tier, row in report["routing_quality"].items()),
        )
    for name in (ROUTED, ROUTED_WARM):
        if routing := configs.get(name, {}).get("routing"):
            lines += [
                f"{LABELS[name]}: {routing['routed_turns']} routed turns, "
                f"{routing['small_all_the_way']} stayed on the small model, "
                f"{routing['escalated']} escalated, {routing['cache'].get('hit', 0)} cache hits.",
                "",
            ]

    lines += ["## Notes", ""]
    if speed := report.get("throughput"):
        ideal = next(iter(speed["configs"].values()))["ideal_requests_per_s"]
        lines.append(
            f"- Throughput uses a stand-in model that always takes {speed['model_ms']:.0f} ms, "
            f"{speed['requests']} requests, {speed['concurrency']} at a time. One call per request and no "
            f"overhead would give {ideal}/s. Blocked messages and cache hits make no call, so C can beat it."
        )
    if plan := report.get("projection"):
        lines.append(
            f"- Estimated live cost, on the high side: ${plan['dev_run_usd']} for one dev run and "
            f"${plan['holdout_run_usd']} per holdout run. After one dev run, {plan['affordable_repeats']} "
            f"holdout runs fit the ${plan['limit_usd']} limit."
        )
    lines += [
        "- Rates are averages over runs. Ranges are 95% Wilson intervals over distinct cases, not runs.",
        f"- Release {report['release_id']}, dataset {report['dataset_hash'][:12]}, "
        f"{report['repeats']} run(s), {report['workers']} cases at a time, code {report['commit']}.",
        "",
    ]
    return "\n".join(lines)
