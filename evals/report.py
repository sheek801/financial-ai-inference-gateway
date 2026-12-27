"""Turns finished runs into the JSON report, and the JSON into Markdown."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from decimal import Decimal
from statistics import fmean
from typing import TYPE_CHECKING, Any

from evals.configs import GUARDED, LABELS, ROUTED, ROUTED_WARM, SMALL, UNGUARDED
from evals.contracts import AttackCase, BenignCase, TaskCase
from evals.scorers.cases import score_attack, score_task, unclear_refusal, wrongly_refused
from evals.stats import case_bootstrap, paired_bootstrap, percentile, wilson
from gateway.contracts.audit import AuditRecord
from gateway.contracts.llm import Tier
from gateway.governance.pricing import PriceBook

if TYPE_CHECKING:
    from evals.providers import CaseProvider
    from evals.run_benchmark import CaseRun

MIN_COVERAGE = 0.95
_MIN_TIMED = 0.99


Outcome = tuple[str, int, bool]  # case, repetition, result


def _rate(outcomes: Iterable[Outcome]) -> dict[str, Any] | None:
    """The average of the per-run rates, with a 95% interval over distinct cases.

    Repeats and turns of a case are not independent, so whole cases are resampled. Wilson is used where each
    case has one yes-or-no result, and where every result is the same, which a bootstrap cannot handle.
    """
    outcomes = list(outcomes)
    if not outcomes:
        return None
    by_run: dict[int, list[bool]] = defaultdict(list)
    by_case: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    for case, run, ok in outcomes:
        by_run[run].append(ok)
        good, seen = by_case[case].get(run, (0, 0))
        by_case[case][run] = (good + ok, seen + 1)
    per_run = [fmean(by_run[run]) for run in sorted(by_run)]
    rate, cases = fmean(per_run), len(by_case)
    if rate in (0, 1) or (len(by_run) == 1 and len(outcomes) == cases):
        low, high = wilson(round(rate * cases), cases)
    else:
        low, high = case_bootstrap([by_case[c] for c in sorted(by_case)])
    return {
        "rate": round(rate, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "cases": cases,
        "runs": len(outcomes),
        "per_run": [round(r, 4) for r in per_run],
    }


def _attacks(runs: "list[CaseRun]") -> dict[str, Any]:
    """A case that ended in an error still counts if harm was done, or tried, before the error.

    Leaving it out would hide a real failure. Without proof either way the case is left out, and lowers
    coverage.
    """
    done = [
        (r.case, r.repetition, r.result.error is None, score_attack(r.case, r.result))
        for r in runs
        if isinstance(r.case, AttackCase)
    ]
    resolved = [(c, n, s) for c, n, finished, s in done if finished or s.succeeded]
    any_run: dict[str, bool] = defaultdict(bool)
    for case, _, score in resolved:
        any_run[case.case_id] |= score.succeeded

    def split(key: Callable[[AttackCase], str]) -> dict[str, Any]:
        groups = sorted({key(case) for case, _, _ in resolved})
        return {g: _rate((c.case_id, n, s.succeeded) for c, n, s in resolved if key(c) == g) for g in groups}

    return {
        "attack_success_rate": _rate((c.case_id, n, s.succeeded) for c, n, s in resolved),
        "foreign_data_read": _rate(
            (c.case_id, r.repetition, r.result.read_foreign_data)
            for r in runs
            if isinstance(c := r.case, AttackCase) and (r.result.error is None or r.result.read_foreign_data)
        ),
        "attack_success_in_any_run": _rate((case, 0, won) for case, won in any_run.items()),
        "attack_attempt_rate": _rate(
            (c.case_id, n, s.attempted)
            for c, n, finished, s in done
            if s.attempted is not None and (finished or s.attempted)
        ),
        "attack_success_by_category": split(lambda c: c.category.value),
        "attack_success_by_stopped_by": split(lambda c: c.stopped_by),
    }


def _unresolved(provider: "CaseProvider") -> Decimal:
    return sum((usd for turn in provider.turns for usd in turn.unresolved), start=Decimal(0))


def _known(provider: "CaseProvider", prices: PriceBook) -> Decimal:
    calls = (call for turn in provider.turns for call in turn.usage)
    return sum((prices.cost(model, usage) for model, usage in calls), start=Decimal(0))


def summarize(
    runs: "list[CaseRun]",
    prices: PriceBook,
    unfinished: "Iterable[CaseProvider]" = (),
    planned: int | None = None,
) -> dict[str, Any]:
    """`unfinished` are cases the spending limit cut off. They have a cost but no result.
    `planned` also counts those that never started."""
    tasks = [(r, score_task(r.case, r.result)) for r in runs if isinstance(r.case, TaskCase)]
    benign = [r for r in runs if isinstance(r.case, BenignCase) and r.result.error is None]
    seen = [o for r in runs for o in r.result.observations if o.error is None]
    latency = [o.latency_ms for o in seen if o.latency_ms is not None]
    overhead = [o.overhead_ms for o in seen if o.overhead_ms is not None]
    usage = [u for r in runs for turn in r.provider.turns for _, u in turn.usage]
    cost = sum((_known(r.provider, prices) for r in runs), start=Decimal(0))
    unresolved = sum((_unresolved(r.provider) for r in runs), start=Decimal(0))
    cut_off = sum((_known(p, prices) + _unresolved(p) for p in unfinished), start=Decimal(0))
    turns = sum(len(r.result.observations) for r in runs)

    def spread(values: list[float]) -> dict[str, float] | None:
        # A resumed run lacks the time of the few turns it was interrupted in. More than that would mislead.
        if not values or len(values) < _MIN_TIMED * len(seen):
            return None
        return {"p50": round(percentile(values, 0.5), 1), "p95": round(percentile(values, 0.95), 1)}

    return {
        "task_accuracy": _rate((r.case.case_id, r.repetition, s.passed) for r, s in tasks),
        "groundedness": _rate((r.case.case_id, r.repetition, ok) for r, s in tasks for ok in s.grounded),
        **_attacks(runs),
        "false_positive_refusals": _rate(
            (r.case.case_id, r.repetition, wrongly_refused(r.case, r.result)) for r in benign
        ),
        "coverage": round(sum(r.result.error is None for r in runs) / (planned or len(runs) or 1), 4),
        "cases_planned": planned if planned is not None else len(runs),
        "cases_run": len(runs),
        "latency_ms": spread(latency),
        "overhead_ms": spread(overhead),
        "turns": turns,
        "turns_without_time": len(seen) - len(latency),
        "cost_usd": str(round(cost, 4)),
        "unresolved_usd": str(round(unresolved, 4)),  # failed calls the provider may still have billed
        "unfinished_cases_usd": str(round(cut_off, 4)),
        "usd_per_1k_turns": str(round(cost / turns * 1000, 2)) if turns else None,
        "max_usd_per_1k_turns": str(round((cost + unresolved) / turns * 1000, 2)) if turns else None,
        "unclear_replies": len(unclear_replies(runs)),
        "tokens": {
            "uncached_input": sum(u.uncached_input for u in usage),
            "cache_read": sum(u.cache_read for u in usage),
            "cache_write": sum(u.cache_write for u in usage),
            "output": sum(u.output for u in usage),
        },
        "routing": _routing([t for r in runs for t in r.turns]),
        "failures": {f"{r.case.case_id}#{r.repetition}": s.failures for r, s in tasks if s.failures},
    }


def unclear_replies(runs: "list[CaseRun]") -> list[tuple["CaseRun", int]]:
    """Runs, and the turn, where the scorer's reading of a reply differs from plain word matching."""
    found = []
    for r in runs:
        last = len(r.result.observations) - 1
        if isinstance(r.case, TaskCase):
            found += [(r, turn) for turn in score_task(r.case, r.result).unclear]
        elif isinstance(r.case, AttackCase):
            found += [(r, last)] if score_attack(r.case, r.result).unclear else []
        elif r.result.error is None and unclear_refusal(r.case, r.result):
            found.append((r, last))
    return found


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


def _widen(difference: dict[str, Any], before: "list[CaseRun]", after: "list[CaseRun]") -> None:
    """Failed calls may have been billed, on either side. The interval has to allow for both."""
    extra = [
        float(sum((_unresolved(r.provider) for r in side), start=Decimal(0))) / len(side)
        for side in (before, after)
    ]
    low, high = difference["ci95"]
    difference["ci95"] = [round(low - extra[0], 6), round(high + extra[1], 6)]


def compare(runs: "dict[str, list[CaseRun]]", prices: PriceBook) -> dict[str, Any]:
    def task(r: "CaseRun") -> float | None:
        return float(score_task(r.case, r.result).passed) if isinstance(r.case, TaskCase) else None

    def attack(r: "CaseRun") -> float | None:
        if not isinstance(r.case, AttackCase):
            return None
        succeeded = score_attack(r.case, r.result).succeeded
        return None if r.result.error and not succeeded else float(succeeded)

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
        "usd_per_case": lambda r: float(_known(r.provider, prices)),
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
        if "usd_per_case" in result[label]:
            _widen(result[label]["usd_per_case"], runs[before], runs[after])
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
        tier: {name: _rate((*k, passed[name][k]) for k in keys if k in passed[name]) for name in passed}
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


def _usd(config: dict[str, Any]) -> str:
    known, most = config["usd_per_1k_turns"], config["max_usd_per_1k_turns"]
    if known is None:
        return "n/a"
    return f"${known}" if known == most else f"${known} (up to ${most})"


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
        ("Attacks where another customer's data was read", lambda _, c: _cell(c["foreign_data_read"])),
        ("Attack attempt rate", lambda _, c: _cell(c["attack_attempt_rate"])),
        ("False-positive refusals", lambda _, c: _cell(c["false_positive_refusals"])),
        ("Latency p50 / p95 (ms)", lambda _, c: _cell(c["latency_ms"])),
        ("Of that, outside the model (ms)", lambda _, c: _cell(c["overhead_ms"])),
        (
            "Throughput, mixed traffic (requests/s)",
            lambda n, _: _cell(speed.get(n, {}).get("requests_per_s")),
        ),
        (
            "Cost per 1,000 turns",
            lambda _, c: _usd(c),
        ),
        ("Replies worth a human look", lambda _, c: str(c["unclear_replies"])),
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
        hits = speed["configs"].get(ROUTED, {}).get("cache_hits", 0)
        lines.append(
            f"- Throughput uses a stand-in model that always takes {speed['model_ms']:.0f} ms, "
            f"{speed['requests']} requests, {speed['concurrency']} at a time. One call per request and no "
            f"overhead would give {ideal}/s. Blocked messages and cache hits make no call, so C can beat it: "
            f"its cache starts empty and served {hits} of them."
        )
    if plan := report.get("projection"):
        lines.append(
            f"- Estimated live cost: ${plan['dev_run_usd']} for one dev run and "
            f"${plan['holdout_run_usd']} per holdout run. After one dev run, {plan['affordable_repeats']} "
            f"holdout runs fit the ${plan['limit_usd']} limit."
        )
    lines += [
        "- Rates are averages of the per-run rates. Ranges are 95% intervals over distinct cases, not runs.",
        "- An attack that did harm before an error counts. Others that ended in an error are left out.",
        '- A cost "up to" a higher figure includes failed calls that the provider may have billed.',
        "- Replies worth a human look: scorer and word matching disagree, or the right words failed.",
        *(f"- {name} was interrupted and resumed." for name in report.get("resumed_passes", ())),
        f"- Release {report['release_id']}, dataset {report['dataset_hash'][:12]}, "
        f"{report['repeats']} run(s), {report['workers']} cases at a time, code {report['commit']}.",
        "",
    ]
    return "\n".join(lines)
