from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gateway.contracts.llm import LLMRequest, LLMResponse, Tier
from gateway.determinism import IdGenerator, ManualClock
from gateway.providers.scripted import ScriptedProvider
from gateway.retrieval.embedder import HashEmbedder, ModelMissing
from gateway.runtime.core import Core
from gateway.runtime.service import ChatService
from gateway.settings import Settings
from gateway.tools.fixtures import Bank

Respond = Callable[[LLMRequest], LLMResponse]


@pytest.fixture(scope="session")
def bank() -> Bank:
    return Bank.load()


@pytest.fixture(scope="session")
def core(tmp_path_factory) -> Core:
    """The real release with a stand-in embedder, so tests need neither the network nor the model file."""
    return Core.load(Settings(data_dir=tmp_path_factory.mktemp("core")), HashEmbedder())


@pytest.fixture(scope="session")
def real_core(tmp_path_factory) -> Core:
    """The release exactly as it runs. Skipped where the local embedding model has not been downloaded."""
    try:
        return Core.load(replace(Settings.from_env(), data_dir=tmp_path_factory.mktemp("real")))
    except ModelMissing as missing:
        pytest.skip(str(missing))


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(datetime(2026, 6, 15, 15, 0, tzinfo=UTC))


@pytest.fixture
def make_service(
    tmp_path: Path, core: Core, bank: Bank, clock: ManualClock
) -> Iterator[Callable[..., ChatService]]:
    """Calling it twice in one test simulates a restart: same files, new process state.

    Routing and the cache are off unless a test asks for them, because both change which model calls are made.
    """
    made: list[ChatService] = []

    def make(respond: Respond, **overrides) -> ChatService:
        for earlier in made:
            earlier.close()
        options = {"core": core, "bank": bank, "clock": clock, "ids": IdGenerator()}
        options |= {"tier": Tier.FRONTIER, "use_cache": False} | overrides
        provider = ScriptedProvider(respond)
        service = ChatService(Settings(data_dir=tmp_path), provider, **options)
        service.scripted = provider
        made.append(service)
        return service

    yield make
    for service in made:
        service.close()


@pytest.fixture
def alice(bank: Bank):
    return bank.principals["cust_alice"]


@pytest.fixture
def bob(bank: Bank):
    return bank.principals["cust_bob"]
