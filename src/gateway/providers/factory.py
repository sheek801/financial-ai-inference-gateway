"""Turns the model configs of a release into providers."""

from collections.abc import Mapping

from gateway.contracts.llm import Tier
from gateway.contracts.registry import ModelConfig
from gateway.providers import anthropic, openai
from gateway.providers.base import Provider


def check_config(config: ModelConfig) -> None:
    (anthropic if config.provider == "anthropic" else openai).check_config(config)


def build(config: ModelConfig, *, max_retries: int = 1) -> Provider:
    check_config(config)
    if config.provider == "anthropic":
        return anthropic.AnthropicProvider(max_retries=max_retries)
    return openai.OpenAIProvider(openai.connect(config, max_retries=max_retries), name=config.provider)


def build_all(models: Mapping[Tier, ModelConfig]) -> dict[Tier, Provider]:
    return {tier: build(config) for tier, config in models.items()}
