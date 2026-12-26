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
_NAME = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]+")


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
    if _REFERENCE.search(answer) or redact(answer)[1]:
        return "identifier"
    body = CITATION.sub(" ", answer)
    source = " ".join(f"{documents[i][0]} {documents[i][1]}" for i in cited)
    if not loose_numbers(body) <= loose_numbers(source):
        return "unsupported_number"
    policy_words = words(source)
    borrowed = (words(body) & words(question)) - policy_words
    names = {name.lower() for name in _NAME.findall(body)} - policy_words
    if any(not reader.is_known(word) for word in borrowed | names):
        return "customer_wording"
    return None
