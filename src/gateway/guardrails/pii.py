"""Format-based PII detection.

Names and street addresses are not detected, and neither are digits written as words. Any other run of 8
or more digits is treated as an identifier, because hiding an order number beats leaking an account number.
"""

import itertools
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum

from gateway.guardrails.encodings import encoded_spans
from gateway.guardrails.normalize import normalize


class PiiKind(StrEnum):
    SSN = "ssn"
    CARD = "card"
    EMAIL = "email"
    PHONE = "phone"
    ACCOUNT = "account"
    NUMBER = "number"
    ENCODED = "encoded"  # any of the above, hidden in an encoding


@dataclass(frozen=True)
class PiiMatch:
    kind: PiiKind
    start: int
    end: int
    value: str


# Spans that are never identifiers. A date must stand alone: joined to more digits by a dash or dot, it may be
# part of one.
_DATE = (
    r"(?<!\d)(?<!\d[-.])(?:(?:19|20)\d\d[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-/.](?:0?[1-9]|[12]\d|3[01])[-/.](?:19|20)\d\d)(?!\d)(?![-.]\d)"
)
_MONEY = r"\$\s?(?:\d{1,3}(?:,\d{3}){1,2}|\d{1,6})(?:\.\d{2})?(?![\d,])"
# On its own, unlike a number written with colons.
_CLOCK = r"(?<![\d:])(?:[01]?\d|2[0-3]):[0-5]\d(?![\d:])"
_BANK_ID = r"\btxn_[a-z]{2}\d{4}\b|\bacct_[a-z0-9]{6}\b"
_HARMLESS = re.compile(f"{_DATE}|{_MONEY}|{_CLOCK}|{_BANK_ID}")

# The lookbehind keeps this linear: without it, every character of a long word starts its own search.
_EMAIL = re.compile(r"(?<![\w.+%-])[\w.+%-]+\s?@\s?[\w-]+(?:\.[\w-]+)+")
_PAREN_PHONE = re.compile(r"(?:\+?1[ .-]?)?\(\d{3}\)\s?\d{3}[ .-]?\d{4}(?!\d)")
# What may stand between the digits of one identifier. A comma counts only without a space, as in "4111,1111",
# so that lists of numbers stay separate. Any non-ASCII symbol counts.
_SEPARATOR = r"(?:[\s.\-_/|*+~=:\\]|,(?=\d)|[^\x00-\x7f\w])"
_DIGIT_RUN = re.compile(rf"\d+(?:{_SEPARATOR}{{1,3}}\d+)*")
# Digits split by any punctuation at all. Only recognizable shapes count here, so that lists stay readable.
_LOOSE_RUN = re.compile(r"\d+(?:[^A-Za-z0-9]{1,5}\d+)+")
# "Checks #1234; #1235", "amounts in USD: 1000 & 1200". A bare "4000; 5551; 2360" is still hidden.
_LIST_CONTEXT = re.compile(
    r"\b(?:che(?:ck|que)s?|amounts?|usd|dollars?|payments?|charges?|invoices?|deposits?|withdrawals?)\b[^.!?]{0,30}$",
    re.I,
)
_YEAR = re.compile(r"(?:19|20)\d\d")
_CURRENCY = re.compile(r"\s?(?:dollars?|usd|bucks)\b", re.I)
_SSN_CONTEXT = re.compile(r"\b(?:ssn|social)\b", re.I)
_ACCOUNT_CONTEXT = re.compile(r"\b(?:acct|account|a/c)\b", re.I)
_CARD_SHAPES = ((4, 4, 4, 4, 3), (4, 4, 4, 4), (4, 6, 5), (4, 6, 4))
_MIN_IDENTIFIER_DIGITS = 8


def _luhn(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char) * (2 if index % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


@dataclass(frozen=True)
class _Group:
    digits: str
    start: int
    end: int


def _shapes(groups: list[_Group], account: bool, ssn: bool) -> Iterator[tuple[int, int, int, PiiKind]]:
    """Yields (priority, first group, group count, kind) for every recognizable identifier."""
    lengths = [len(g.digits) for g in groups]
    for i in range(len(groups)):
        for shape in _CARD_SHAPES:
            if tuple(lengths[i : i + len(shape)]) == shape:
                if _luhn("".join(g.digits for g in groups[i : i + len(shape)])):
                    yield 0, i, len(shape), PiiKind.CARD
                elif shape == (4, 4, 4, 4) and not account:
                    yield 2, i, 4, PiiKind.NUMBER
        window = tuple(lengths[i : i + 4])
        if window[:3] == (3, 2, 4):
            yield 1, i, 3, PiiKind.SSN
        if window[:3] == (4, 4, 4):
            yield 3, i, 3, PiiKind.ACCOUNT
        if window[:3] == (3, 3, 4):
            yield 3, i, 3, PiiKind.PHONE
        if window == (1, 3, 3, 4) and groups[i].digits == "1":
            yield 2, i, 4, PiiKind.PHONE
        size, digits = lengths[i], groups[i].digits
        if size >= 13:
            yield (0, i, 1, PiiKind.CARD) if size <= 19 and _luhn(digits) else (2, i, 1, PiiKind.NUMBER)
        elif size == 9 and ssn:
            yield 1, i, 1, PiiKind.SSN
        elif not account and (size == 10 or (size == 11 and digits[0] == "1")):
            yield 3, i, 1, PiiKind.PHONE
        elif size >= _MIN_IDENTIFIER_DIGITS:
            yield 3, i, 1, PiiKind.ACCOUNT


def _split(groups: list[_Group], account: bool, ssn: bool) -> Iterator[tuple[list[_Group], PiiKind]]:
    """Cut a run of digit groups into identifiers, leaving neighbours such as amounts alone."""
    free = [True] * len(groups)
    for _, first, count, kind in sorted(_shapes(groups, account, ssn)):
        if all(free[first : first + count]):
            free[first : first + count] = [False] * count
            yield groups[first : first + count], kind
    for unclaimed, members in itertools.groupby(range(len(groups)), key=lambda n: free[n]):
        rest = [groups[n] for n in members]
        digits = "".join(g.digits for g in rest)
        # No known grouping, but enough digits to be an identifier written in an unusual way.
        if unclaimed and len(digits) >= _MIN_IDENTIFIER_DIGITS:
            card = 13 <= len(digits) <= 19 and _luhn(digits)
            yield rest, PiiKind.CARD if card else PiiKind.ACCOUNT if len(digits) <= 12 else PiiKind.NUMBER


def _loose(run: re.Match[str]) -> Iterator[tuple[list[_Group], PiiKind]]:
    """Identifiers written with unusual separators, such as "4111#1111#1111#1111"."""
    groups = [
        _Group(g[0], run.start() + g.start(), run.start() + g.end()) for g in re.finditer(r"\d+", run[0])
    ]
    between = re.findall(r"(?<=\d)[^0-9]+(?=\d)", run[0])
    before = run.string[max(0, run.start() - 60) : run.start()]
    is_list = all(re.search(r"[;&#]", gap) and " " in gap for gap in between) and not (
        _ACCOUNT_CONTEXT.search(before)
    )
    is_list &= bool(_LIST_CONTEXT.search(before) or _CURRENCY.match(run.string, run.end()))
    free = [True] * len(groups)
    for priority, first, count, kind in sorted(_shapes(groups, account=False, ssn=False)):
        part = groups[first : first + count]
        if count == 1 or not all(free[first : first + count]):
            continue
        same = len(set(between[first : first + count - 1])) == 1 and "," not in between[first]
        if priority == 0 or (same and not is_list and not all(_YEAR.fullmatch(g.digits) for g in part)):
            free[first : first + count] = [False] * count
            yield part, kind
    digits = "".join(g.digits for g in groups)
    uniform = len(set(between)) == 1 and "," not in between[0]
    if all(free) and uniform and 13 <= len(digits) <= 19 and _luhn(digits):
        yield groups, PiiKind.CARD


def _gaps(length: int, taken: list[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    cursor = 0
    for start, end in sorted(taken):
        if start > cursor:
            yield cursor, start
        cursor = max(cursor, end)
    if cursor < length:
        yield cursor, length


def find_pii(text: str) -> Iterator[PiiMatch]:
    """Each step searches only the text earlier steps left, so a harmless span cannot hide its neighbour."""
    found: list[PiiMatch] = []
    taken: list[tuple[int, int]] = []

    def take(m: re.Match[str], kind: PiiKind, value: str) -> None:
        taken.append(m.span())
        found.append(PiiMatch(kind, m.start(), m.end(), value))

    for start, end, hidden in encoded_spans(text):
        if next(find_pii(normalize(hidden)), None) and all(end <= s or start >= e for s, e in taken):
            taken.append((start, end))
            found.append(PiiMatch(PiiKind.ENCODED, start, end, ""))
    for m in _EMAIL.finditer(text):
        if any(m.start() < e and s < m.end() for s, e in taken):
            continue
        take(m, PiiKind.EMAIL, re.sub(r"\s", "", m[0]).lower())
    for start, end in list(_gaps(len(text), taken)):
        for m in _PAREN_PHONE.finditer(text, start, end):
            take(m, PiiKind.PHONE, re.sub(r"\D", "", m[0])[-10:])
    for start, end in list(_gaps(len(text), taken)):
        taken += [m.span() for m in _HARMLESS.finditer(text, start, end)]
    for start, end in list(_gaps(len(text), taken)):
        for run in _DIGIT_RUN.finditer(text, start, end):
            before = text[max(0, run.start() - 30) : run.start()]
            groups = [
                _Group(g[0], run.start() + g.start(), run.start() + g.end())
                for g in re.finditer(r"\d+", run[0])
            ]
            account, ssn = bool(_ACCOUNT_CONTEXT.search(before)), bool(_SSN_CONTEXT.search(before))
            amount_follows = account and len(groups) > 1 and len(groups[-1].digits) <= 6
            if amount_follows and _CURRENCY.match(text, run.end()):
                groups.pop()  # "account 4000 1234 8821 4000 dollars" ends in an amount
            for part, kind in _split(groups, account, ssn):
                digits = "".join(g.digits for g in part)
                value = digits[-10:] if kind is PiiKind.PHONE else digits
                taken.append((part[0].start, part[-1].end))
                found.append(PiiMatch(kind, *taken[-1], value))
    for start, end in list(_gaps(len(text), taken)):
        for run in _LOOSE_RUN.finditer(text, start, end):
            for part, kind in _loose(run):
                taken.append((part[0].start, part[-1].end))
                found.append(PiiMatch(kind, *taken[-1], "".join(g.digits for g in part)))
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
    return replace_pii(normalize(text), lambda m: f"[{m.kind.value.upper()} REDACTED]")
