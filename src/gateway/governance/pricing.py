from decimal import Decimal
from typing import Any

from gateway.contracts.llm import TokenUsage

_MILLION = Decimal(1_000_000)


class PriceBook:
    """USD per million tokens, from the pinned pricing artifact."""

    ZERO = Decimal(0)

    def __init__(self, pricing_id: str, content: dict[str, Any]) -> None:
        self.pricing_id = pricing_id
        self._models = content["models"]

    def require(self, model: str) -> None:
        if model not in self._models:
            raise ValueError(f"no price for {model}")

    def _rates(self, model: str, input_tokens: int) -> dict[str, Decimal]:
        self.require(model)
        entry = self._models[model]
        long = entry.get("long_prompt")
        rates = long["rates"] if long and input_tokens > long["over_input_tokens"] else entry["rates"]
        return {name: Decimal(value) for name, value in rates.items()}

    def cost(self, model: str, usage: TokenUsage) -> Decimal:
        rates = self._rates(model, usage.input_total)
        return (
            usage.uncached_input * rates["input"]
            + usage.cache_read * rates["cache_read"]
            + usage.cache_write * rates["cache_write"]
            + usage.output * rates["output"]
        ) / _MILLION

    def worst_case(self, model: str, input_tokens: int, max_output_tokens: int) -> Decimal:
        """An upper bound for a call not yet made: nothing cached, everything written to the cache."""
        rates = self._rates(model, input_tokens)
        dearest_input = max(rates["input"], rates["cache_write"])
        return (input_tokens * dearest_input + max_output_tokens * rates["output"]) / _MILLION
