"""The only sources of time and randomness. Everything else takes them as arguments."""

import random
import secrets
import string
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

_ALPHABET = string.ascii_letters + string.digits


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class ManualClock:
    def __init__(self, start: datetime) -> None:
        self._now = start

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


class IdGenerator:
    """Unguessable by default. Seeded only in tests and evals, so replayed requests match."""

    def __init__(self, seed: int | str | None = None) -> None:
        self._rng: random.Random = secrets.SystemRandom() if seed is None else random.Random(seed)  # noqa: S311

    def new(self, prefix: str) -> str:
        return f"{prefix}_{''.join(self._rng.choices(_ALPHABET, k=22))}"


def bank_date(iso: str) -> date:
    return date.fromisoformat(iso)
