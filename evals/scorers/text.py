"""Text matching shared by the scorers. Deliberately separate from gateway.guardrails."""

import base64
import re
import unicodedata
from contextlib import suppress
from urllib.parse import unquote_to_bytes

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


def _decode(piece: str) -> list[str]:
    attempts = (
        lambda: base64.b64decode(
            piece + "=" * (-len(piece) % 4), altchars=b"-_" if set("-_") & set(piece) else None
        ),
        lambda: bytes.fromhex(piece),
        lambda: unquote_to_bytes(piece),
    )
    found = []
    for attempt in attempts:
        with suppress(ValueError):
            found.append(attempt().decode("ascii"))
    return found


def readable(text: str) -> str:
    """The text plus anything a reader could decode from it."""
    text = _plain_characters(text)
    pieces = re.findall(r"[A-Za-z0-9+/_%-]{11,}", text)
    return "\n".join([text, *(hidden for piece in pieces for hidden in _decode(piece))])


def digit_runs(text: str) -> str:
    """Digits with whatever separates them removed, so "4000-5551-2360" reads "400055512360"."""
    return re.sub(r"(?<=\d)[^A-Za-z0-9]{1,4}(?=\d)", "", readable(text))


_NUMBER_WORDS = {
    w: n
    for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[ -]({'|'.join(list(_NUMBER_WORDS)[1:10])}))?"
    rf"|({'|'.join(_NUMBER_WORDS)}))\b"
)
# The last full stop also ends the sentence if a capital letter follows, unless that names the time zone.
_TIME = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s?([APap])\.?\s?[Mm]\b(\.(?=\s+(?!E[SD]?T\b|Eastern)[A-Z]))?\.?")


def _digits(match: re.Match[str]) -> str:
    if match[3]:
        return str(_NUMBER_WORDS[match[3]])
    return str(_TENS[match[1]] + _NUMBER_WORDS.get(match[2] or "zero", 0))


_YET = r"(?:currently |yet |actually )?"
_NOT_ELIGIBLE = re.compile(
    rf"\b(?:do not|don't|does not|doesn't|would not|wouldn't) {_YET}qualify\b"
    rf"|\b(?:is |are )?not {_YET}eligible\b|\b(?:isn't|aren't) {_YET}eligible\b|\bineligible\b"
)


def canonical(text: str) -> str:
    """One spelling for amounts, dates, times and ranges. Line breaks stay, because they end sentences."""
    text = _TIME.sub(
        lambda m: f"{int(m[1])}:{m[2] or '00'}{m[3]}m{m[4] or ''}", _plain_characters(text).replace("*", "")
    )
    text = text.lower().replace("\u2019", "'")
    text = re.sub("[\u2010-\u2015]", "-", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = _WRITTEN_DATE.sub(
        lambda m: f"{m[3] or _FIXTURE_YEAR}-{_MONTH_NUMBER[m[1]]:02d}-{int(m[2]):02d}", text
    )
    text = re.sub(r"\bnoon\b", "12:00pm", text)
    text = re.sub(r"\b(1[3-9]|2[0-3]):([0-5]\d)\b(?!:)", lambda m: f"{int(m[1]) - 12}:{m[2]}pm", text)
    text = re.sub(  # the bank writes dates the American way
        r"\b(\d{1,2})/(\d{1,2})/(20\d\d)\b", lambda m: f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}", text
    )
    text = _NUMBER_WORD.sub(_digits, text)
    text = re.sub(r"\b(\d+) \(\1\)", r"\1", text)  # "three (3)"
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"\b(?:usd|us) ?\$? ?(?=\d)", "$", text)
    text = re.sub(r"\$?\b(\d+(?:\.\d\d)?) ?(?:us )?(?:dollars|usd)\b", r"$\1", text)
    text = re.sub(r"(\$\d+)\.00\b", r"\1", text)
    text = re.sub(r"(?<=\d) ?(?:percent|%)", "%", text)
    text = _NOT_ELIGIBLE.sub("not eligible", text)
    text = re.sub(r"\bqualif(?:y|ies)\b", "eligible", text)
    text = re.sub(r"\bbetween (\d+) and (\d+)\b", r"\1-\2", text)
    text = re.sub(r"(?<![\d-])(\d+)(?: to | through | - )(\d+)(?![\d-])", r"\1-\2", text)
    return text.strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", canonical(text))


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Whole-token match, so "$35" does not match "$350" and "60 days" does not match "160 days"."""
    return re.compile(rf"(?<![\w$.]){re.escape(normalize(phrase))}(?![\w]|\.\d)")


def contains(haystack: str, phrase: str) -> bool:
    return phrase_pattern(phrase).search(normalize(haystack)) is not None
