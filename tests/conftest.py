from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gateway.contracts.llm import LLMRequest, LLMResponse
from gateway.determinism import IdGenerator, ManualClock
from gateway.providers.scripted import ScriptedProvider
from gateway.runtime.service import ChatService
from gateway.settings import Settings
from gateway.tools.fixtures import Bank

Respond = Callable[[LLMRequest], LLMResponse]


@pytest.fixture(scope="session")
def bank() -> Bank:
    return Bank.load()


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(datetime(2026, 6, 15, 15, 0, tzinfo=UTC))


@pytest.fixture
def make_service(tmp_path: Path, bank: Bank, clock: ManualClock) -> Iterator[Callable[..., ChatService]]:
    """Calling it twice in one test simulates a restart: same files, new process state."""
    made: list[ChatService] = []

    def make(respond: Respond, **overrides) -> ChatService:
        for earlier in made:
            earlier.close()
        options = {"bank": bank, "clock": clock, "ids": IdGenerator()} | overrides
        service = ChatService(Settings(data_dir=tmp_path), ScriptedProvider(respond), **options)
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
