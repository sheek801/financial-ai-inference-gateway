"""Every dollar spent on live calls, across all commands. The limit applies to the total.

python -m evals.ledger                 shows what has been spent
python -m evals.ledger --raise-to 20   raises the limit, up to the project's $25
"""

import argparse
import fcntl
import json
import subprocess
import threading
import time
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path

from evals import jsonl

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "evals" / "recordings" / "spending.jsonl"
LIMIT_USD = Decimal(25)  # set by the project owner


class BudgetExceeded(RuntimeError):
    pass


class LedgerDamaged(RuntimeError):
    """What was spent is no longer known, so nothing more may be."""


def check_limit(usd: Decimal) -> Decimal:
    if not usd.is_finite() or not 0 <= usd <= LIMIT_USD:
        raise ValueError(f"the limit must be between $0 and the project's ${LIMIT_USD}")
    return usd


def _marker(path: Path) -> Path | None:
    """A line count kept inside .git, which shows if the ledger itself was deleted or shortened."""
    if not path.is_relative_to(ROOT):
        return None
    git = subprocess.run(
        ["git", "rev-parse", "--absolute-git-dir"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return Path(git.stdout.strip()) / "evals-spending-lines" if git.returncode == 0 else None


class Budget:
    """Reserves the worst case before each call, so concurrent calls cannot overshoot the limit.

    With a `path`, everything is kept on disk. A reservation is saved before its call is sent, so if the
    process dies the call still counts, at its worst case. The first limit is saved too, and later
    commands can only lower it.
    """

    def __init__(
        self,
        max_usd: Decimal | None = None,
        path: Path | None = None,
        *,
        marker: Path | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        if max_usd is not None:
            check_limit(max_usd)  # before anything is written
        self._path, self._now = path, now
        self._marker = marker or (_marker(path) if path else None)
        self._reserved: dict[int, Decimal] = {}
        self._settled: dict[int, Decimal] = {}
        self._labels: dict[int, str] = {}  # which recorded call each payment was for
        self._breached = False
        self._lock = threading.Lock()
        self._lines = 0
        self._held = None
        self.last_call_at: float | None = None
        saved: Decimal | None = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._held = path.with_suffix(".lock").open("w")
            try:
                fcntl.flock(self._held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._held.close()
                raise RuntimeError(f"another command is spending from {path}") from None
            try:
                saved = self._load(path)
            except BaseException:
                self.close()
                raise
        if saved is not None and max_usd is not None and max_usd > saved:
            self.close()
            raise LedgerDamaged(
                f"the limit was set to ${saved}. To raise it: python -m evals.ledger --raise-to {max_usd}"
            )
        self.max_usd = max_usd if max_usd is not None else saved if saved is not None else LIMIT_USD
        if self.max_usd != saved:
            self._write({"limit": str(self.max_usd)})

    def _load(self, path: Path) -> Decimal | None:
        lines = jsonl.read(path)
        known = int(self._marker.read_text()) if self._marker and self._marker.exists() else 0
        if len(lines) < known:
            raise LedgerDamaged(f"{path} is missing entries: {len(lines)} of {known} are left")
        if not lines and any(path.parent.rglob("rep*.jsonl")):
            raise LedgerDamaged(f"{path} is missing, but there are recordings of paid calls next to it")
        limit = None
        for number, line in enumerate(lines, 1):
            try:
                limit = self._apply(json.loads(line), limit)
            except (KeyError, TypeError, ValueError, InvalidOperation):
                raise LedgerDamaged(f"{path} line {number} is not valid") from None
        self._lines = len(lines)
        return limit

    def _apply(self, entry: dict[str, object], limit: Decimal | None) -> Decimal | None:
        def usd(name: str) -> Decimal:
            amount = Decimal(str(entry[name]))
            if not amount.is_finite() or amount < 0:
                raise ValueError(name)
            return amount

        if "limit" in entry:
            if usd("limit") > LIMIT_USD:
                raise ValueError("limit")
            return usd("limit")
        call = entry["call"]
        if not isinstance(call, int):
            raise TypeError("call")
        self.last_call_at = max(self.last_call_at or 0.0, float(str(entry["at"])))
        if "reserve" in entry:
            if call != len(self._reserved) + 1:
                raise ValueError("call")
            self._reserved[call] = usd("reserve")
            self._labels[call] = str(entry.get("for", ""))
        else:
            if call not in self._reserved or call in self._settled:
                raise ValueError("call")
            self._settled[call] = usd("settle")
            self._breached |= self._settled[call] > self._reserved[call]
        return limit

    def paid_for(self, label: str) -> Decimal:
        """What earlier attempts at this call cost, or may have cost."""
        with self._lock:
            calls = [c for c, name in self._labels.items() if name == label]
            return sum((self._settled.get(c, self._reserved[c]) for c in calls), start=Decimal(0))

    @property
    def spent(self) -> Decimal:
        """Settled calls at their real cost, unsettled ones at their worst case."""
        return sum((self._settled.get(c, r) for c, r in self._reserved.items()), start=Decimal(0))

    def reserve(self, amount: Decimal, label: str = "") -> int:
        with self._lock:
            if self._breached:
                raise BudgetExceeded(
                    "a call cost more than its worst case, so the limit cannot be guaranteed"
                )
            if self.spent + amount > self.max_usd:
                raise BudgetExceeded(f"stopping before ${self.max_usd} is exceeded")
            call = len(self._reserved) + 1
            entry = {"call": call, "reserve": str(amount), "at": self._now(), "for": label}
            self._write(entry, durable=True)
            self._reserved[call], self._labels[call] = amount, label
            return call

    def settle(self, call: int, actual: Decimal) -> None:
        with self._lock:
            self._settled[call] = actual
            self._breached |= actual > self._reserved[call]
            self._write({"call": call, "settle": str(actual), "at": self._now()})

    def raise_limit(self, usd: Decimal) -> None:
        self.max_usd = check_limit(usd)
        self._write({"limit": str(usd)}, durable=True)

    def _write(self, entry: dict[str, object], *, durable: bool = False) -> None:
        if self._path is None:
            return
        jsonl.append(self._path, json.dumps(entry), durable=durable)
        self._lines += 1
        if self._marker:
            self._marker.write_text(str(self._lines))

    def close(self) -> None:
        if self._held:
            self._held.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raise-to", type=Decimal)
    args = parser.parse_args()
    if args.raise_to is None and not LEDGER.exists():
        raise SystemExit("nothing has been spent")
    budget = Budget(None, LEDGER)
    if args.raise_to is not None:
        budget.raise_limit(args.raise_to)
    print(f"${budget.spent:.4f} of ${budget.max_usd} spent")
    budget.close()


if __name__ == "__main__":
    main()
