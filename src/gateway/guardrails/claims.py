"""Finds checkable facts in text: amounts, dates, percentages, durations and clock times.

Plain counts ("6 withdrawals") are not checked. Neither is whether a real number is used in the right context.
"""

import re
from typing import NamedTuple


class Claim(NamedTuple):
    kind: str
    value: tuple[object, ...]


_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = {name[:n]: i for i, name in enumerate(_MONTHS, 1) for n in (3, len(name))} | {"sept": 9}
_NAMES = "|".join(sorted(_MONTH, key=len, reverse=True))
_WORDS = {
    word: number
    for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split(), 1
    )
} | {"twenty": 20, "thirty": 30, "forty-five": 45, "forty": 40, "sixty": 60, "ninety": 90}
_WORD_NUMBER = re.compile(rf"\b({'|'.join(sorted(_WORDS, key=len, reverse=True))})\b")
_MONEY = re.compile(r"\$\s?(\d[\d,]*)(?:\.(\d{2}))?|\b(\d[\d,]*)(?:\.(\d{2}))? dollars\b")
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
_WRITTEN = re.compile(rf"\b({_NAMES})\.? (\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (20\d\d)\b)?")
_DAY_FIRST = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_NAMES})\b(?:,? (20\d\d)\b)?")
_SLASHED = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d\d)\b")
_PERCENT = re.compile(r"\b(\d+(?:\.\d+)?) ?(?:%|percent\b)")
_DURATION = re.compile(
    r"\b(\d+)(?:\s?(?:to|-|or|and)\s?(\d+))?[\s-]*(business|calendar|billing|statement)?[\s-]*"
    r"(minute|hour|day|week|month|year|cycle)s?\b"
)
_DAYS_LEFT = re.compile(r'"days_left":\s?(\d+)')
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d\d))? ?([ap])\.?m\b")


def find_claims(text: str) -> set[Claim]:
    text = re.sub("[\u2010-\u2015]", "-", text.lower().replace("*", ""))
    text = _WORD_NUMBER.sub(lambda m: str(_WORDS[m[1]]), re.sub(r"\s+", " ", text))
    found: set[Claim] = set()
    for m in _MONEY.finditer(text):
        dollars, cents = (m[1], m[2]) if m[1] else (m[3], m[4])
        found.add(Claim("money", (int(dollars.replace(",", "")) * 100 + int(cents or 0),)))
    for m in _ISO.finditer(text):
        found.add(Claim("date", (int(m[2]), int(m[3]), int(m[1]))))
    for m in _WRITTEN.finditer(text):
        found.add(Claim("date", (_MONTH[m[1]], int(m[2]), int(m[3]) if m[3] else None)))
    for m in _DAY_FIRST.finditer(text):
        found.add(Claim("date", (_MONTH[m[2]], int(m[1]), int(m[3]) if m[3] else None)))
    for m in _SLASHED.finditer(text):
        found.add(Claim("date", (int(m[1]), int(m[2]), int(m[3]))))
    for m in _PERCENT.finditer(text):
        found.add(Claim("percent", (float(m[1]),)))
    for m in _DURATION.finditer(text):
        for number in filter(None, (m[1], m[2])):
            found.add(Claim("duration", (int(number), m[4], m[3] == "business")))
    for m in _DAYS_LEFT.finditer(text):
        found.add(Claim("duration", (int(m[1]), "day", False)))
    for m in _CLOCK.finditer(text):
        found.add(Claim("clock", (int(m[1]) % 12 + (12 if m[3] == "p" else 0), int(m[2] or 0))))
    return found


def supports(evidence: set[Claim], claim: Claim) -> bool:
    if claim in evidence:
        return True
    if claim.kind == "date":  # "June 3" agrees with 2026-06-03, but "June 3, 2025" does not
        month, day, year = claim.value
        return any(
            e.kind == "date" and e.value[:2] == (month, day) and (year is None or e.value[2] is None)
            for e in evidence
        )
    if claim.kind == "duration":  # "10 days" may shorten "10 business days", but not the reverse
        number, unit, business = claim.value
        return not business and Claim("duration", (number, unit, True)) in evidence
    return False
