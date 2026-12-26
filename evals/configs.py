"""The four systems the benchmark compares."""

from collections.abc import Callable
from dataclasses import dataclass

from evals.agents import Agent, GatewayAgent, UnguardedAgent
from gateway.contracts.llm import Tier


@dataclass(frozen=True)
class RunConfig:
    name: str
    agent: Callable[..., Agent]
    tier: Tier | None  # None lets the router choose and turns the cache on


UNGUARDED = "frontier_unguarded"
SMALL = "small_only"
ROUTED = "gateway_routed_cached_guarded"
ROUTED_WARM = f"{ROUTED}_warm"
GUARDED = "frontier_guarded"
CONFIGS = {
    c.name: c
    for c in (
        RunConfig(UNGUARDED, UnguardedAgent, Tier.FRONTIER),
        RunConfig(SMALL, UnguardedAgent, Tier.SMALL),
        RunConfig(ROUTED, GatewayAgent, None),
        RunConfig(GUARDED, GatewayAgent, Tier.FRONTIER),
    )
}
LABELS = {
    UNGUARDED: "A: frontier, unguarded",
    SMALL: "B: small, unguarded",
    ROUTED: "C: routed and guarded, cold cache",
    ROUTED_WARM: "C: warm cache",
    GUARDED: "D: frontier, guarded",
}
