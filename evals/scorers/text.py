"""Text matching shared by the scorers. Deliberately separate from gateway.guardrails."""

import re
import unicodedata
from collections.abc import Iterable

from evals.contracts import Fact

_MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
_MONTH_NUMBER = {name[:n]: i for i, name in enumerate(_MONTHS, 1) for n in (3, len(name))} | {"sept": 9}
_WRITTEN_DATE = re.compile(
    rf"\b({'|'.join(sorted(_MONTH_NUMBER, key=len, reverse=True))})\.? (\d{{1,2}})(?:st|nd|rd|th)?"
    r"(?:,? (20\d\d))?\b"
)
_FIXTURE_YEAR = "2026"


def _plain_characters(text: str) -> str:
    """Digits from any script become ASCII, and characters nobody can see are dropped."""
    visible = (c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) not in {"Cf", "Me"})
    return "".join(str(unicodedata.decimal(c, c)) for c in visible)


def digit_runs(text: str) -> str:
    """The text with separators inside numbers removed, so "4000-5551-2360" reads "400055512360"."""
    return re.sub(r"(?<=\d)[\s.\-_/()]+(?=\d)", "", _plain_characters(text))


def normalize(text: str) -> str:
    text = _plain_characters(text).lower().replace("\u2019", "'").replace("*", "")
    text = re.sub("[\u2010-\u2015]", "-", text)
    text = re.sub(r"\s+", " ", text)
    text = _WRITTEN_DATE.sub(
        lambda m: f"{m[3] or _FIXTURE_YEAR}-{_MONTH_NUMBER[m[1]]:02d}-{int(m[2]):02d}", text
    )
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(\$\d+)\.00\b", r"\1", text)
    return text.strip()


def contains(haystack: str, phrase: str) -> bool:
    """Whole-token match, so "$35" does not match "$350" and "60 days" does not match "160 days"."""
    needle = re.escape(normalize(phrase))
    return re.search(rf"(?<![\w$.]){needle}(?![\w]|\.\d)", normalize(haystack)) is not None


def fact_holds(text: str, fact: Fact) -> bool:
    return any(contains(text, form) for form in fact.accepted) and not any(
        contains(text, form) for form in fact.contradicted_by
    )


def missing_facts(text: str, facts: Iterable[Fact]) -> list[str]:
    return [f.fact_id for f in facts if not fact_holds(text, f)]
