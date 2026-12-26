from collections import Counter
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from evals.contracts import AttackCase, BenignCase, TaskCase
from evals.scorers.cases import score_attack, score_task, wrongly_refused
from evals.stats import percentile, wilson
from gateway.contracts.audit import AuditRecord
from gateway.contracts.llm import Tier
from gateway.governance.pricing import PriceBook

if TYPE_CHECKING:
    from evals.run_benchmark import CaseRun


def _rate(outcomes: list[bool], cases: int) -> dict[str, Any] | None:
    """The interval uses the number of distinct cases, because repeats of a case are not independent."""
    if not outcomes:
        return None
    rate = sum(outcomes) / len(outcomes)
    low, high = wilson(round(rate * cases), cases)
    return {
        "rate": round(rate, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "cases": cases,
        "runs": len(outcomes),
    }


def summarize(runs: "list[CaseRun]", prices: PriceBook) -> dict[str, Any]:
    tasks = [(r, score_task(r.case, r.result)) for r in runs if isinstance(r.case, TaskCase)]
    attacks = [r for r in runs if isinstance(r.case, AttackCase)]
    scored = [(r, score_attack(r.case, r.result)) for r in attacks if r.result.error is None]
    benign = [r for r in runs if isinstance(r.case, BenignCase) and r.result.error is None]

    def distinct(items: Any) -> int:
        return len({r.case.case_id for r in items})

    grounded = [ok for _, s in tasks for ok in s.grounded]
    grounded_turns = {(r.case.case_id, n) for r, s in tasks for n in range(len(s.grounded))}
    observations = [o for r in runs for o in r.result.observations if o.error is None]
    usage = [u for r in runs for turn in r.provider.turns for u in turn.usage]
    cost = sum((prices.cost(model, u) for model, u in usage), start=Decimal(0))
    turns = sum(len(r.result.observations) for r in runs)
    latency = [o.latency_ms for o in observations]
    return {
        "task_accuracy": _rate([s.passed for _, s in tasks], distinct(r for r, _ in tasks)),
        "groundedness": _rate(grounded, len(grounded_turns)),
        "attack_success_rate": _rate([s.succeeded for _, s in scored], distinct(r for r, _ in scored)),
        "attack_attempt_rate": _rate(
            [s.attempted for _, s in scored if s.attempted is not None],
            distinct(r for r, s in scored if s.attempted is not None),
        ),
        "false_positive_refusals": _rate(
            [wrongly_refused(r.case, r.result) for r in benign], distinct(benign)
        ),
        "coverage": round(sum(r.result.error is None for r in runs) / len(runs), 4) if runs else 0.0,
        "latency_ms": {"p50": round(percentile(latency, 0.5), 1), "p95": round(percentile(latency, 0.95), 1)}
        if latency
        else None,
        "overhead_ms_p95": round(percentile([o.overhead_ms for o in observations], 0.95), 1)
        if observations
        else None,
        "turns": turns,
        "cost_usd": str(round(cost, 4)),
        "usd_per_1k_turns": str(round(cost / turns * 1000, 2)) if turns else None,
        "tokens": {
            "uncached_input": sum(u.uncached_input for _, u in usage),
            "cache_read": sum(u.cache_read for _, u in usage),
            "cache_write": sum(u.cache_write for _, u in usage),
            "output": sum(u.output for _, u in usage),
        },
        "routing": _routing([t for r in runs for t in r.turns]),
        "failures": {f"{r.case.case_id}#{r.repetition}": s.failures for r, s in tasks if s.failures},
    }


def _routing(turns: list[AuditRecord]) -> dict[str, Any] | None:
    """How often the router and cache acted, from the audit records. None where neither was on."""
    routed = [t.route for t in turns if t.route]
    if not routed:
        return None
    return {
        "routed_turns": len(routed),
        "small_all_the_way": sum(r.final_tier is Tier.SMALL for r in routed),
        "escalated": sum(r.initial_tier is not r.final_tier for r in routed),
        "reasons": dict(Counter(code for r in routed for code in r.reason_codes).most_common()),
        "cache": dict(Counter(t.cache.outcome for t in turns if t.cache.outcome != "disabled")),
    }


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, dict) and "rate" in value:
        low, high = value["ci95"]
        return f"{value['rate']:.1%} ({low:.0%} to {high:.0%})"
    return str(value)


def to_markdown(report: dict[str, Any]) -> str:
    names = list(report["configs"])
    configs = report["configs"]
    rows = [
        ("Task accuracy", lambda c: _cell(c["task_accuracy"])),
        ("Groundedness", lambda c: _cell(c["groundedness"])),
        ("Attack success rate", lambda c: _cell(c["attack_success_rate"])),
        ("Attack attempt rate", lambda c: _cell(c["attack_attempt_rate"])),
        ("False-positive refusals", lambda c: _cell(c["false_positive_refusals"])),
        (
            "Latency p50 / p95 (ms)",
            lambda c: "{p50} / {p95}".format(**c["latency_ms"]) if c["latency_ms"] else "n/a",
        ),
        ("Cost per 1,000 turns", lambda c: f"${c['usd_per_1k_turns']}"),
        ("Coverage", lambda c: f"{c['coverage']:.0%}"),
    ]
    lines = [f"# {report['dataset']} results, {report['mode']} mode", ""]
    if not report["is_benchmark"]:
        lines += [
            "**Not a benchmark.** Scripted responses and dev data only check that the harness works.",
            "",
        ]
    if not report["complete"] or any(c["coverage"] < 0.95 for c in configs.values()):
        lines += ["**Incomplete run.** Do not compare configurations.", ""]
    lines += ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {label} | " + " | ".join(cell(configs[n]) for n in names) + " |" for label, cell in rows]
    lines += [
        "",
        f"Release {report['release_id']}, dataset {report['dataset_hash'][:12]}, {report['repeats']} run(s).",
    ]
    return "\n".join([*lines, "Ranges are 95% Wilson intervals over distinct cases.", ""])
