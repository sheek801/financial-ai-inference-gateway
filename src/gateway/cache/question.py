"""Reduces a question to what decides its answer, so that close wording cannot hide a different question.

Embeddings put "dispute a pending charge" and "dispute a posted charge" side by side. Here they differ,
because `pending` and `posted` are different values of one facet. Words the policy does not know must match.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from gateway.contracts.registry import CachePolicy
from gateway.guardrails.claims import find_claims, loose_numbers
from gateway.guardrails.normalize import plain

_NEGATION = re.compile(r"\b(?:not|never|no|cannot|nor|neither|won't)\b|n't\b")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")


def words(text: str) -> set[str]:
    return {re.sub(r"'s$|'$", "", word) for word in _WORD.findall(plain(text))}


@dataclass(frozen=True)
class Signature:
    """Holds no text from the customer: policy terms, numbers, and keyed hashes of any other words.

    Everything the model reads must be reflected here or be on the common list. One customer could use
    whatever is left out to steer an answer that another customer then gets.
    """

    parts: tuple[str, ...]

    @property
    def key(self) -> str:
        return "\n".join(self.parts)


class QuestionReader:
    def __init__(self, policy: CachePolicy, hash_word: Callable[[str], str]) -> None:
        self._policy = policy
        self._hash = hash_word
        self._common = frozenset(policy.common_words.split())
        self._personal = re.compile(policy.personal)
        self._comparison = re.compile(policy.comparison)
        self._facets = [
            (facet, value, re.compile(rf"\b(?:{pattern})\b"))
            for facet, values in policy.facets.items()
            for value, pattern in values.items()
        ]

    def why_personal(self, question: str) -> str | None:
        """A reason this question may concern one customer, or None if it reads as a question about policy."""
        text = plain(question)
        if len(text) > self._policy.max_question_chars:
            return "too_long"
        if not text.isascii():
            return "unreadable"  # the signature could not account for it, but the model would still read it
        if self._personal.search(text):
            return "personal"
        if self._comparison.search(text):
            return "comparison"
        if any(claim.kind == "date" for claim in find_claims(question)):
            return "date"
        return None

    def signature(self, question: str) -> Signature:
        text = plain(question)
        known = [False] * len(text)
        found: dict[str, dict[str, int]] = {}  # facet to its values and where each first appears
        for facet, value, pattern in self._facets:
            for match in pattern.finditer(text):
                found.setdefault(facet, {}).setdefault(value, match.start())
                known[match.start() : match.end()] = [True] * len(match[0])
        # Two values of one facet keep their order: checking to savings is not savings to checking.
        parts = {
            f"{facet}:{'>'.join(sorted(values, key=lambda v: (values[v], v) if facet != 'asks' else (0, v)))}"
            for facet, values in found.items()
        }
        rest = "".join(" " if seen else char for char, seen in zip(text, known, strict=True))
        parts |= {f"word:{self._hash(w)}" for w in words(rest) - self._common}
        parts |= {f"claim:{c.kind}:{':'.join(map(str, c.value))}" for c in find_claims(question)}
        parts |= {f"number:{n}" for n in loose_numbers(question)}
        if _NEGATION.search(rest):  # "not posted yet" is already the facet value `pending`
            parts.add("negation")
        return Signature(tuple(sorted(parts)))

    def is_known(self, word: str) -> bool:
        """Bank vocabulary, as opposed to something only this customer would say."""
        return word in self._common or any(p.fullmatch(word) for _, _, p in self._facets)
