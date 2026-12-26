"""Decides whether an answer may be stored and shown to other customers.

It only sees answers written without any customer context (see `_public` in the session graph). That
is the main protection. These checks catch what the customer's own question could have carried in.
"""

import re

from gateway.cache.question import QuestionReader, words
from gateway.guardrails.claims import loose_numbers
from gateway.guardrails.output import CITATION, Evidence, OutputGuard
from gateway.guardrails.pii import redact

_REFERENCE = re.compile(r"<[A-Z]+_\d+>|\b(?:acct|txn|tkt|act|ses|trc)_|REDACTED|\[REMOVED\]")
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+\b")
_STARTS_SENTENCE = re.compile(r"(?:^|[.!?:\n])[\s*\"'(-]*$")
_OPENERS = frozenset("yes no hi hello also however generally typically usually normally otherwise".split())


def has_identifier(answer: str) -> bool:
    return bool(_REFERENCE.search(answer) or redact(answer)[1])


def _names(body: str) -> set[str]:
    """Capitalized words that may be names: inside a sentence, or addressed at its start ("Will, ...")."""
    found = set()
    for match in _CAPITALIZED.finditer(body):
        word = match[0].lower()
        addressed = re.match(r"\s*[,!:;-]", body[match.end() :]) and word not in _OPENERS
        if addressed or not _STARTS_SENTENCE.search(body[: match.start()]):
            found.add(word)
    return found


def why_not_shareable(
    question: str,
    answer: str,
    documents: dict[str, tuple[str, str]],
    guard: OutputGuard,
    reader: QuestionReader,
) -> str | None:
    """`documents` are the public chunks the model was shown, as chunk ID to (title, text)."""
    cited = set(CITATION.findall(answer)) & documents.keys()
    if not cited:
        return "no_citation"
    # Policy text is the only evidence allowed here: not the customer's words, and not bank data.
    if guard.check(answer, Evidence(documents=documents), action_pending=False):
        return "not_supported_by_policy"
    if has_identifier(answer):
        return "identifier"
    body = CITATION.sub(" ", answer)
    if any(char.isalpha() and not char.isascii() for char in body):
        return "unreadable"
    source = " ".join(f"{documents[i][0]} {documents[i][1]}" for i in cited)
    if not loose_numbers(body) <= loose_numbers(source):
        return "unsupported_number"
    policy_words = words(source)
    borrowed = (words(body) & words(question)) - policy_words
    if _names(body) - policy_words or any(not reader.is_known(word) for word in borrowed):
        return "customer_wording"
    return None
