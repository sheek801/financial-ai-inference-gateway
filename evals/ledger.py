"""Every dollar spent on live calls, across all commands. The limit applies to the total."""

import fcntl
import json
import threading
from decimal import Decimal
from pathlib import Path

LIMIT_USD = Decimal(25)  # set by the project owner


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Reserves the worst case before each call, so concurrent calls cannot overshoot the limit.

    With a `path`, amounts are kept on disk. A reservation is written before the call, so if the process dies
    the call still counts, at its worst case.
    """

    def __init__(self, max_usd: Decimal, path: Path | None = None) -> None:
        self.max_usd = max_usd
        self._amounts: dict[int, Decimal] = {}
        self._lock = threading.Lock()
        self._file = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a+")
            try:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._file.close()
                raise RuntimeError(f"another command is spending from {path}") from None
            self._file.seek(0)
            for line in self._file:
                entry = json.loads(line)
                self._amounts[entry["call"]] = Decimal(entry["usd"])

    @property
    def spent(self) -> Decimal:
        """Settled calls at their real cost, unsettled ones at their worst case."""
        return sum(self._amounts.values(), start=Decimal(0))

    def reserve(self, amount: Decimal) -> int:
        with self._lock:
            if self.spent + amount > self.max_usd:
                raise BudgetExceeded(f"stopping before ${self.max_usd} is exceeded")
            call = max(self._amounts, default=0) + 1
            self._set(call, amount)
            return call

    def settle(self, call: int, actual: Decimal) -> None:
        with self._lock:
            self._set(call, actual)

    def _set(self, call: int, amount: Decimal) -> None:
        self._amounts[call] = amount
        if self._file:
            self._file.write(json.dumps({"call": call, "usd": str(amount)}) + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file:
            self._file.close()
