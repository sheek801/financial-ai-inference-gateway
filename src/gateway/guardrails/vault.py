import re
import threading
from collections.abc import Callable

from gateway.guardrails.normalize import normalize
from gateway.guardrails.pii import PiiKind, PiiMatch, redact, replace_pii

_LABELS = {PiiKind.ACCOUNT: "ACCT", PiiKind.EMAIL: "EMAIL", PiiKind.PHONE: "PHONE"}
PLACEHOLDER = re.compile(r"<(ACCT|EMAIL|PHONE)_\d+>")


class Vault:
    """Holds the raw values behind placeholders, in memory only.

    `next_number` must come from a counter saved with the session. After a restart the values are gone, and a
    reused number would make an old placeholder point at a different account.
    """

    def __init__(self) -> None:
        self._values: dict[str, dict[str, str]] = {}
        self._lock = threading.Lock()

    def tokenize(
        self, session_id: str, text: str, next_number: Callable[[str], int]
    ) -> tuple[str, tuple[PiiKind, ...]]:
        def replacement(match: PiiMatch) -> str:
            label = _LABELS.get(match.kind)
            if label is None:  # no tool needs SSNs or card numbers
                return f"[{match.kind.value.upper()} REDACTED]"
            with self._lock:
                values = self._values.setdefault(session_id, {})
                for placeholder, value in values.items():
                    if value == match.value and placeholder.startswith(f"<{label}_"):
                        return placeholder
                placeholder = f"<{label}_{next_number(label)}>"
                values[placeholder] = match.value
                return placeholder

        return replace_pii(normalize(text), replacement)

    def resolve(self, session_id: str, placeholder: str) -> str | None:
        with self._lock:
            return self._values.get(session_id, {}).get(placeholder)

    def render(self, session_id: str, text: str) -> str:
        """Prepare a reply for the user: placeholders become masked values, anything raw is redacted."""

        def mask(match: re.Match[str]) -> str:
            value = self.resolve(session_id, match[0])
            if value is None:
                return "(details no longer available)"
            if match[1] == "EMAIL":
                return f"{value[0]}***@***"  # a domain can identify someone too
            return f"(ending {value[-4:]})"

        return redact(PLACEHOLDER.sub(mask, redact(text)[0]))[0]

    def known(self, session_id: str) -> frozenset[str]:
        with self._lock:
            return frozenset(self._values.get(session_id, {}))

    def keep_only(self, session_id: str, placeholders: frozenset[str]) -> None:
        """Drop what a failed message added. Its placeholders were never shown to anyone."""
        with self._lock:
            kept = {k: v for k, v in self._values.pop(session_id, {}).items() if k in placeholders}
            if kept:
                self._values[session_id] = kept

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._values.pop(session_id, None)
