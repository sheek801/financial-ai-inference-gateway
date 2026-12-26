"""What a live run would cost, estimated without calling anything.

Scripted responses carry no token counts, so they are estimated from text length, on the high side: three
characters per token, no prompt caching, and at least 150 output tokens per call.
"""

from collections.abc import Callable
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from evals.contracts import AttackCase, RecordingKey, TaskCase
from evals.ledger import LIMIT_USD
from gateway.contracts.llm import LLMRequest, LLMResponse, TokenUsage
from gateway.governance.pricing import PriceBook

if TYPE_CHECKING:
    from evals.run_benchmark import CaseRun

_CHARS_PER_TOKEN = 3
_MIN_OUTPUT = 150
Respond = Callable[[RecordingKey, LLMRequest], LLMResponse]


def with_estimated_usage(respond: Respond) -> Respond:
    def estimated(key: RecordingKey, request: LLMRequest) -> LLMResponse:
        response = respond(key, request)
        sent, received = len(request.model_dump_json()), len(response.model_dump_json())
        usage = TokenUsage(
            uncached_input=sent // _CHARS_PER_TOKEN, output=max(_MIN_OUTPUT, received // _CHARS_PER_TOKEN)
        )
        return response.model_copy(update={"usage": usage})

    return estimated


def _kind(run: "CaseRun") -> str:
    return (
        "tasks"
        if isinstance(run.case, TaskCase)
        else "attacks"
        if isinstance(run.case, AttackCase)
        else "benign"
    )


def project(
    runs: "dict[str, list[CaseRun]]", repeats: int, counts: dict[str, int], prices: PriceBook
) -> dict[str, Any]:
    """Scales the average cost of each kind of case to the holdout's case counts."""
    dev = holdout = Decimal(0)
    for done in runs.values():
        for kind, count in counts.items():
            cost = [
                prices.cost(model, usage)
                for r in done
                if _kind(r) == kind
                for turn in r.provider.turns
                for model, usage in turn.usage
            ]
            cases = sum(_kind(r) == kind for r in done)
            if cases:
                total = sum(cost, start=Decimal(0))
                dev += total / repeats
                holdout += total / cases * count
    fits = {n: dev + n * holdout <= LIMIT_USD for n in (3, 2)}
    return {
        "dev_run_usd": str(round(dev, 2)),
        "holdout_run_usd": str(round(holdout, 2)),
        "limit_usd": str(LIMIT_USD),
        "affordable_repeats": next(
            (n for n, ok in fits.items() if ok), 1 if dev + holdout <= LIMIT_USD else 0
        ),
    }
