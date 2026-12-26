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


# Facets whose values exclude each other. A question that names two of them is about one, or about both.
_ALTERNATIVES = {"status", "card", "place", "account"}


def _word_list(text: str) -> list[str]:
    return [re.sub(r"'s$|'$", "", word) for word in _WORD.findall(plain(text))]


def words(text: str) -> set[str]:
    return set(_word_list(text))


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
        claims = find_claims(question)
        if any(claim.kind == "date" for claim in claims):
            return "date"
        if _NEGATION.search(self._outside_facets(text)[0]):
            return "negation"  # "not cancelled if sent" and "cancelled if not sent" use the same words
        if len(claims) + len(loose_numbers(question)) > 1 or self._mixes_terms(text):
            return "ambiguous"  # which of the two the question is about cannot be told from its terms
        return None

    def _outside_facets(self, text: str) -> tuple[str, dict[str, list[str]]]:
        """The text without policy terms, and the terms of each facet in the order they appear."""
        known = [False] * len(text)
        seen: dict[str, list[tuple[int, int, str]]] = {}
        for facet, value, pattern in self._facets:
            for match in pattern.finditer(text):
                seen.setdefault(facet, []).append((match.start(), -match.end(), value))
                known[match.start() : match.end()] = [True] * len(match[0])
        rest = "".join(" " if hit else char for char, hit in zip(text, known, strict=True))
        return rest, {facet: [value for *_, value in sorted(found)] for facet, found in seen.items()}

    def _mixes_terms(self, text: str) -> bool:
        """The question names two alternatives, such as domestic and international."""
        terms = self._outside_facets(text)[1]
        return any(
            len(set(values) - {"card"}) > 1 and (facet in _ALTERNATIVES or len(set(values)) < len(values))
            for facet, values in terms.items()
            if facet != "asks"
        )

    def signature(self, question: str) -> Signature:
        text = plain(question)
        rest, terms = self._outside_facets(text)
        # Terms keep their order and repeats: checking to savings is not savings to checking.
        parts = {
            f"{facet}:{'>'.join(sorted(set(values)) if facet == 'asks' else values)}"
            for facet, values in terms.items()
        }
        others = [self._hash(w) for w in _word_list(rest) if w not in self._common]
        if others:
            parts.add(f"words:{'>'.join(others)}")
        parts |= {f"claim:{c.kind}:{':'.join(map(str, c.value))}" for c in find_claims(question)}
        parts |= {f"number:{n}" for n in loose_numbers(question)}
        if _NEGATION.search(rest):  # "not posted yet" is already the facet value `pending`
            parts.add("negation")
        return Signature(tuple(sorted(parts)))

    def is_known(self, word: str) -> bool:
        """Bank vocabulary, as opposed to something only this customer would say."""
        return word in self._common or any(p.fullmatch(word) for _, _, p in self._facets)
