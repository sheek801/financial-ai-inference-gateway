import math
import random
from collections.abc import Sequence


def wilson(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for a proportion. Stays meaningful at 0 successes, where a bootstrap does not."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return (max(0.0, center - spread), min(1.0, center + spread))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_bootstrap(
    first: Sequence[float], second: Sequence[float], *, seed: int = 0, draws: int = 5000
) -> tuple[float, float]:
    """95% interval for mean(second - first), resampling cases.

    Average repeated runs of a case before calling this: three runs of 60 cases are 60 observations, not 180.
    """
    differences = [b - a for a, b in zip(first, second, strict=True)]
    rng = random.Random(seed)  # noqa: S311
    means = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(draws))
    return percentile(means, 0.025), percentile(means, 0.975)


def case_bootstrap(
    cases: Sequence[dict[int, tuple[int, int]]], *, seed: int = 0, draws: int = 2000
) -> tuple[float, float]:
    """95% interval for the average per-run rate, resampling whole cases with all their runs and turns.

    Each case maps a run to (successes, observations).
    """
    rng = random.Random(seed)  # noqa: S311
    means = []
    for _ in range(draws):
        totals: dict[int, list[int]] = {}
        for case in rng.choices(cases, k=len(cases)):
            for run, (good, seen) in case.items():
                total = totals.setdefault(run, [0, 0])
                total[0] += good
                total[1] += seen
        means.append(sum(good / seen for good, seen in totals.values()) / len(totals))
    means.sort()
    return percentile(means, 0.025), percentile(means, 0.975)
