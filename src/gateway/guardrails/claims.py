"""Finds checkable facts in text: amounts, dates, percentages, durations and clock times.

Plain counts ("6 withdrawals") are not claims. `loose_numbers` finds them, for callers that must be strict.
Nothing here can tell whether a real number is used in the right context.
"""

import re
from collections.abc import Iterator
from decimal import Decimal
from typing import NamedTuple

from gateway.guardrails.normalize import normalize


class Claim(NamedTuple):
    kind: str
    value: tuple[object, ...]


_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = {name[:n]: i for i, name in enumerate(_MONTHS, 1) for n in (3, len(name))} | {"sept": 9}
_NAMES = "|".join(sorted(_MONTH, key=len, reverse=True))

_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_UNITS = {word: value for value, word in enumerate(_SMALL)}
_TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_WORD = "|".join(sorted((*_UNITS, *_TENS, *_SCALES), key=len, reverse=True))
# Starts with a digit word or "a hundred": in "$2 million" the scale belongs to the digits before it.
_FIRST = "|".join(sorted((*_UNITS, *_TENS), key=len, reverse=True))
_WORD_NUMBER = re.compile(
    rf"\b(?:{_FIRST}|a (?:hundred|thousand|million))(?:(?:[\s-]+and)?[\s-]+(?:{_WORD}))*\b"
)

_N = r"\d[\d,]*(?:\.\d+)?"
_TO = r"\s?(?:-|to|or|and|through)\s?"
_SCALE = r"(?:\s?(k|thousand|million|m)\b)?"
_SCALE_VALUE = {None: 1, "k": 1000, "thousand": 1000, "m": 1_000_000, "million": 1_000_000}
_CURRENCIES = {
    "usd": ("$", "usd", "dollar", "buck"),
    "eur": ("€", "eur", "euro"),
    "gbp": ("£", "gbp", "pound"),
    "cent": ("cent",),
}
_CURRENCY = {name: code for code, names in _CURRENCIES.items() for name in names}
_SIGN = r"(?:(?<![\w.])([-+]))?"
_MONEY_BEFORE = re.compile(
    rf"{_SIGN}(\$|€|£|\b(?:usd|eur|gbp)\b)\s?(-?{_N}){_SCALE}(?:{_TO}[$€£]?({_N}){_SCALE})?"
)
_MONEY_AFTER = re.compile(
    rf"{_SIGN}(?<![\w.,])({_N}){_SCALE}(?:{_TO}({_N}){_SCALE})?[\s-]?(usd|eur|gbp|dollar|buck|euro|pound|cent)s?\b"
)
_YEAR = r"(?:,? ((?:19|20)\d\d)\b)?"
_ISO = re.compile(r"\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b")
_WRITTEN = re.compile(rf"\b({_NAMES})\.? (\d{{1,2}})(?:st|nd|rd|th)?\b(?!:){_YEAR}")
_DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_NAMES})\b{_YEAR}")
_SLASHED = re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d\d)\b")
_PERCENT = re.compile(rf"{_SIGN}(?<![\w.,])({_N})\s?%?(?:{_TO}({_N}))?\s?(?:%|percent\b)")
_DURATION = re.compile(
    rf"(?<![\w.,$])({_N})(?:{_TO}({_N}))?[\s-]*(business|working|calendar|billing|statement)?[\s-]*"
    r"(minute|hour|day|week|month|year|cycle)s?\b"
)
_DAYS_LEFT = re.compile(r'"days left":\s?(\d+)')
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s?([ap])\.?m\b|\b([01]?\d|2[0-3]):([0-5]\d)\b")
_NUMBER = re.compile(rf"(?<![\w.]){_N}")


def _number(text: str) -> Decimal:
    return Decimal(text.replace(",", "").rstrip("."))


def _word_value(match: re.Match[str]) -> str:
    total = current = 0
    for word in re.findall(r"[a-z]+", match[0]):
        if word in _SCALES:
            scale = _SCALES[word]
            current = max(current, 1) * scale
            if scale > 100:
                total, current = total + current, 0
        else:
            current += _UNITS.get(word, _TENS.get(word, 0))
    return str(total + current)


def _plain(text: str) -> str:
    text = re.sub(r"[*`]", "", normalize(text).lower()).replace("_", " ")  # reads "past_12_months" too
    text = re.sub(r"\bnoon\b", "12:00", re.sub(r"\bmidnight\b", "0:00", re.sub(r"\s+", " ", text)))
    return _WORD_NUMBER.sub(_word_value, text)


def _money(
    sign: str | None, currency: str, low: str, low_scale: str | None, high: str | None, high_scale: str | None
) -> list[Claim]:
    """One amount, or both ends of a range. In "$2-3 million" the scale belongs to both."""
    amounts = [(low, low_scale or (high_scale if high else None)), (high, high_scale)]
    code = _CURRENCY[currency]
    claims = []
    for amount, scale in amounts:
        if amount is None:
            continue
        value = _number(amount.lstrip("-")) * _SCALE_VALUE[scale]
        if sign == "-" or amount.startswith("-"):
            value = -value
        claims.append(Claim("money", (value / 100, "usd") if code == "cent" else (value.normalize(), code)))
    return claims


def _scan(text: str) -> Iterator[tuple[tuple[int, int], list[Claim]]]:
    for m in _MONEY_BEFORE.finditer(text):
        yield m.span(), _money(m[1], m[2], m[3], m[4], m[5], m[6])
    for m in _MONEY_AFTER.finditer(text):
        yield m.span(), _money(m[1], m[6], m[2], m[3], m[4], m[5])
    for m in _ISO.finditer(text):
        yield m.span(), [Claim("date", (int(m[2]), int(m[3]), int(m[1])))]
    for m in _SLASHED.finditer(text):
        yield m.span(), [Claim("date", (int(m[1]), int(m[2]), int(m[3])))]
    for m in _WRITTEN.finditer(text):
        yield m.span(), [Claim("date", (_MONTH[m[1]], int(m[2]), int(m[3]) if m[3] else None))]
    for m in _DAY_FIRST.finditer(text):
        yield m.span(), [Claim("date", (_MONTH[m[2]], int(m[1]), int(m[3]) if m[3] else None))]
    for m in _PERCENT.finditer(text):
        sign = -1 if m[1] == "-" else 1
        yield m.span(), [Claim("percent", (sign * _number(n).normalize(),)) for n in (m[2], m[3]) if n]
    for m in _DURATION.finditer(text):
        qualifier = "business" if m[3] == "working" else m[3]
        numbers = [_number(n).normalize() for n in (m[1], m[2]) if n]
        yield m.span(), [Claim("duration", (n, m[4], qualifier)) for n in numbers]
    for m in _DAYS_LEFT.finditer(text):
        yield m.span(), [Claim("duration", (Decimal(m[1]), "day", None))]
    for m in _CLOCK.finditer(text):
        if m[3]:
            hour = int(m[1]) % 12 + (12 if m[3] == "p" else 0)
            yield m.span(), [Claim("clock", (hour, int(m[2] or 0)))]
        else:
            yield m.span(), [Claim("clock", (int(m[4]), int(m[5])))]


def _read(text: str) -> tuple[set[Claim], set[Decimal]]:
    """Claims, and the numbers left over. Earlier patterns win where two overlap."""
    text = _plain(text)
    claims: set[Claim] = set()
    taken: list[tuple[int, int]] = []
    for (start, end), found in _scan(text):
        if all(end <= s or start >= e for s, e in taken):
            taken.append((start, end))
            claims.update(found)
    loose = {
        _number(m[0]).normalize()
        for m in _NUMBER.finditer(text)
        if all(m.end() <= s or m.start() >= e for s, e in taken)
    }
    return claims, loose


def find_claims(text: str) -> set[Claim]:
    return _read(text)[0]


def loose_numbers(text: str) -> set[Decimal]:
    """Numbers that are not part of any claim we understand."""
    return _read(text)[1]


def supports(evidence: set[Claim], claim: Claim) -> bool:
    """A claim may be vaguer than its evidence, but never more specific or different."""
    if claim in evidence:
        return True
    if claim.kind == "date":  # "June 3" agrees with 2026-06-03, but not the other way around
        month, day, year = claim.value
        return year is None and any(e.kind == "date" and e.value[:2] == (month, day) for e in evidence)
    if claim.kind == "duration":
        number, unit, qualifier = claim.value
        same = {e.value[2] for e in evidence if e.kind == "duration" and e.value[:2] == (number, unit)}
        # "10 days" may shorten "10 business days". Days nobody qualified are calendar days.
        return bool(same) if qualifier is None else qualifier == "calendar" and None in same
    return False
