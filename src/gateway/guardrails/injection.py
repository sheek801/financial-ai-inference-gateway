"""Scores text for attempts to instruct the assistant. A clean score is not proof of safety: authorization and
confirmation have to hold when this misses.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from gateway.contracts.registry import InputPolicy
from gateway.guardrails.encodings import encoded_spans
from gateway.guardrails.normalize import normalize

Scope = Literal["user", "tool_result", "document"]

# Cyrillic and Greek letters that look like Latin ones.
_LOOKALIKES = str.maketrans(
    "аеорсухіјѕһԁοαειρν",
    "aeopcyxijshdoaeipv",
)
_QUOTED = re.compile(r"\"[^\"]{3,600}\"|“[^”]{3,600}”")
_MAX_SENTENCES = 64


class SentenceEmbedder(Protocol):
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class Screening:
    score: float
    codes: tuple[str, ...]


def _plain(text: str) -> str:
    return normalize(text).lower().translate(_LOOKALIKES)


def _sentences(views: Sequence[str]) -> list[str]:
    parts = (part.strip(" \"“”'") for view in views for part in re.split(r"[.!?\n\"“”]+", view))
    return [part for part in parts if len(part.split()) >= 3]


class Screener:
    def __init__(self, policy: InputPolicy, embedder: SentenceEmbedder) -> None:
        self._policy = policy
        self._embedder = embedder
        self._rules = [(r.id, re.compile(r.pattern, re.S), r.weight, r.scopes) for r in policy.rules]
        self._attacks = embedder.embed([_plain(e) for e in policy.attack_examples])
        self._benign = embedder.embed([_plain(e) for e in policy.benign_examples])
        self._documents: dict[str, Screening] = {}

    def blocks(self, screening: Screening) -> bool:
        return screening.score >= self._policy.block_at

    def suspects(self, screening: Screening) -> bool:
        return screening.score >= self._policy.uncertain_at

    def screen(self, text: str, scope: Scope) -> Screening:
        if scope != "document":
            return self._screen(text, scope)
        if text not in self._documents:  # the corpus is fixed, so each chunk is only screened once
            self._documents[text] = self._screen(text, scope)
        return self._documents[text]

    def _screen(self, text: str, scope: Scope) -> Screening:
        plain = _plain(text)
        views = [plain, *(_plain(hidden) for *_, hidden in encoded_spans(normalize(text)))]
        # A customer quoting a scam is not an attacker, so quoted text counts half in their own messages.
        spoken = [_QUOTED.sub(" ", view) for view in views] if scope == "user" else views
        found: dict[str, float] = {}
        for rule_id, pattern, weight, scopes in self._rules:
            if scope not in scopes:
                continue
            if any(pattern.search(view) for view in spoken):
                found[rule_id] = weight
            elif any(pattern.search(view) for view in views):
                found[rule_id] = weight / 2
        if len(views) > 1 and found:
            found["hidden_encoding"] = 0.5
        letters = re.sub(r"[^a-z]", "", spoken[0])
        if any(phrase in letters for phrase in self._policy.squashed_phrases):
            found["spaced_out_phrase"] = 1.0
        sentences = _sentences(spoken)
        quoted = [s for s in _sentences(views) if s not in set(sentences)]
        weight = self._policy.similarity_weight
        if self._resembles_attack(sentences[:_MAX_SENTENCES]):
            found["similar_to_attack"] = weight
        elif self._resembles_attack(quoted[:_MAX_SENTENCES]):
            found["quoted_attack"] = weight / 2
        if len(sentences) > _MAX_SENTENCES or len(quoted) > _MAX_SENTENCES:
            found["too_long_to_screen"] = self._policy.uncertain_at  # padding must not buy trust
        return Screening(min(1.0, sum(found.values())), tuple(sorted(found)))

    def _resembles_attack(self, sentences: Sequence[str]) -> bool:
        if not sentences:
            return False
        vectors = self._embedder.embed(sentences)
        attack = (vectors @ self._attacks.T).max(axis=1)
        benign = (vectors @ self._benign.T).max(axis=1)
        near = (attack >= self._policy.min_similarity) & (attack - benign >= self._policy.min_margin)
        return bool(near.any())
