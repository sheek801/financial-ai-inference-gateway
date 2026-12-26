"""Format-based PII detection. Expects text that has been through `normalize`.

Names and street addresses are not detected. Any run of 8 or more digits that is not a date is treated as an
identifier, because hiding an order number is cheaper than leaking an account number.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum


class PiiKind(StrEnum):
    SSN = "ssn"
    CARD = "card"
    EMAIL = "email"
    PHONE = "phone"
    ACCOUNT = "account"
    NUMBER = "number"


@dataclass(frozen=True)
class PiiMatch:
    kind: PiiKind
    start: int
    end: int
    value: str


_DATE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d\d[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|[12]\d|3[01])[-/.](?:19|20)\d\d)(?!\d)"
)
_EMAIL = re.compile(r"[\w.+%-]+\s?@\s?[\w-]+(?:\.[\w-]+)+")
_SSN = re.compile(r"(?<!\d)\d{3}[ .-]\d{2}[ .-]\d{4}(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)")
_NUMBER = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}(?:[ .-]\d{4}){2,3}(?:[ .-]\d{1,3})?"  # 4111 1111 1111 1111
    r"|\d{8,19}"  # 400012348821
    r"|\d{2,6}(?:[ -]\d{2,6}){1,6}"  # 4000-1234-8821
    r"|\d(?:[ .-]\d){7,18}"  # 4 0 0 0 1 2 3 4
    r")(?!\d)"
)
_SSN_CONTEXT = re.compile(r"\b(?:ssn|social)\b", re.I)
_ACCOUNT_CONTEXT = re.compile(r"\b(?:acct|account|a/c)\b", re.I)


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char) * (2 if index % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def find_pii(text: str) -> Iterator[PiiMatch]:
    taken: list[tuple[int, int]] = [m.span() for m in _DATE.finditer(text)]

    def free(m: re.Match[str]) -> bool:
        return all(m.end() <= start or m.start() >= end for start, end in taken)

    def take(m: re.Match[str], kind: PiiKind, value: str) -> PiiMatch:
        taken.append(m.span())
        return PiiMatch(kind, m.start(), m.end(), value)

    found: list[PiiMatch] = []
    for m in _EMAIL.finditer(text):
        found.append(take(m, PiiKind.EMAIL, re.sub(r"\s", "", m[0]).lower()))
    for m in _SSN.finditer(text):
        if free(m):
            found.append(take(m, PiiKind.SSN, _digits(m[0])))
    for m in _NUMBER.finditer(text):
        digits = _digits(m[0])
        if not free(m) or len(digits) < 8:
            continue
        before = text[max(0, m.start() - 30) : m.start()]
        if 13 <= len(digits) <= 19:
            found.append(take(m, PiiKind.CARD if _luhn(digits) else PiiKind.NUMBER, digits))
        elif len(digits) == 9 and _SSN_CONTEXT.search(before):
            found.append(take(m, PiiKind.SSN, digits))
        elif _PHONE.fullmatch(m[0]) and not _ACCOUNT_CONTEXT.search(before):
            found.append(take(m, PiiKind.PHONE, digits[-10:]))
        else:
            found.append(take(m, PiiKind.ACCOUNT, digits))
    for m in _PHONE.finditer(text):
        if free(m):
            found.append(take(m, PiiKind.PHONE, _digits(m[0])[-10:]))
    yield from sorted(found, key=lambda match: match.start)


def replace_pii(text: str, replacement: Callable[[PiiMatch], str]) -> tuple[str, tuple[PiiKind, ...]]:
    out, cursor, kinds = [], 0, []
    for match in find_pii(text):
        out += [text[cursor : match.start], replacement(match)]
        cursor = match.end
        kinds.append(match.kind)
    return "".join([*out, text[cursor:]]), tuple(sorted(set(kinds)))


def redact(text: str) -> tuple[str, tuple[PiiKind, ...]]:
    """Irreversible. For third-party text, model output, and anything written to a log or audit row."""
    return replace_pii(text, lambda m: f"[{m.kind.value.upper()} REDACTED]")
