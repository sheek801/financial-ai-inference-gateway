"""Chooses a model tier with fixed rules: no model call, and a reason code for every decision."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from gateway.contracts.audit import RouteDecision
from gateway.contracts.llm import Tier
from gateway.contracts.registry import RoutingPolicy
from gateway.guardrails.claims import find_claims
from gateway.guardrails.normalize import plain

_UNIT = r"(?:[$€£]|usd|eur|gbp|dollars?|euros?|pounds?)"
_SPACED_THOUSANDS = re.compile(
    rf"(?:{_UNIT} ?\d{{1,3}}(?: \d{{3}})+|\b\d{{1,3}}(?: \d{{3}})+(?:\.\d\d)? ?{_UNIT})(?!\d)"
)


@dataclass(frozen=True)
class Signals:
    message: str
    turn_number: int
    session_tier: Tier
    doubtful: bool  # screening was not entirely clean
    retrieval_margin: float | None  # how far the best chunk is ahead of the next; None if nothing was found


def _share(count: float, full: float) -> float:
    return max(0.0, min(1.0, count / full))


class Router:
    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy
        self._floors = [(f.id, re.compile(f.pattern)) for f in policy.floors]
        self._tools = [re.compile(t.pattern) for t in policy.tools]
        self._requests = re.compile(policy.requests)
        self._references = re.compile(policy.references)
        self._reasoning = re.compile(policy.reasoning)

    def floors(self, message: str) -> tuple[str, ...]:
        """Risks that need the stronger model however simple the question looks."""
        text = plain(message)
        found = [f"risk.{name}" for name, pattern in self._floors if pattern.search(text)]
        # Other currencies count at face value: close enough for a floor, without an exchange rate.
        joined = _SPACED_THOUSANDS.sub(lambda m: m[0].replace(" ", ""), text)  # "usd 1 200"
        if any(self.is_large(Decimal(c.value[0])) for c in find_claims(joined) if c.kind == "money"):
            found.append("risk.large_amount")
        if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in text):
            found.append("risk.unreadable")  # these patterns only know English
        return tuple(found)

    def is_large(self, usd: Decimal) -> bool:
        return abs(usd) >= self.policy.amount_floor_usd

    def features(self, signals: Signals) -> dict[str, float]:
        text = plain(signals.message)
        follow_up = signals.turn_number > 1 and bool(self._references.search(text))
        margin = signals.retrieval_margin
        return {
            "multi_intent": _share(len(self._requests.findall(text)) - 1, 2),
            "tool_fanout": _share(sum(bool(t.search(text)) for t in self._tools), len(self._tools)),
            "length": _share(len(text.split()), 80),
            "depth": _share(signals.turn_number - 1 + (1 if follow_up else 0), 6),
            "retrieval_ambiguity": 0.5 if margin is None else 1 - _share(margin, 0.08),
            "reasoning_markers": _share(len(self._reasoning.findall(text)), 3),
        }

    def route(self, signals: Signals) -> RouteDecision:
        try:
            return self._route(signals)
        except Exception:  # a routing fault must cost money, not quality
            return _decision(Tier.FRONTIER, 0.0, ("router.error",), {})

    def _route(self, signals: Signals) -> RouteDecision:
        features = {name: round(value, 3) for name, value in self.features(signals).items()}
        score = round(sum(self.policy.weights[name] * value for name, value in features.items()), 3)
        reasons = list(self.floors(signals.message))
        if signals.doubtful:
            reasons.append("risk.doubtful_text")
        if signals.session_tier is Tier.FRONTIER:
            reasons.append("session.already_frontier")
        if score >= self.policy.threshold:
            strongest = max(features, key=lambda name: self.policy.weights[name] * features[name])
            reasons.append(f"score.{strongest}")
        if reasons:
            return _decision(Tier.FRONTIER, score, reasons, features)
        return _decision(Tier.SMALL, score, ("score.simple",), features)


def _decision(tier: Tier, score: float, reasons: Sequence[str], features: dict[str, float]) -> RouteDecision:
    return RouteDecision(
        initial_tier=tier,
        final_tier=tier,
        complexity_score=min(1.0, score),
        reason_codes=tuple(reasons),
        features=features,
    )
