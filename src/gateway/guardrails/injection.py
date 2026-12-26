"""Scores text for attempts to instruct the assistant. A clean score is not proof of safety: authorization and
confirmation have to hold when this misses.
"""

import base64
import binascii
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from gateway.contracts.registry import InputPolicy
from gateway.guardrails.normalize import normalize

Scope = Literal["user", "tool_result", "document"]

# Cyrillic and Greek letters that look like Latin ones.
_LOOKALIKES = str.maketrans(
    "аеорсухіјѕһԁοαειρν",
    "aeopcyxijshdoaeipv",
)
_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}[\s:]?){12,}")
_QUOTED = re.compile(r"\"[^\"]{3,600}\"|“[^”]{3,600}”")
_MAX_SENTENCES = 32


class SentenceEmbedder(Protocol):
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


@dataclass(frozen=True)
class Screening:
    score: float
    codes: tuple[str, ...]


def _printable(raw: bytes) -> str | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if len(text) >= 8 and sum(c.isprintable() for c in text) >= 0.9 * len(text) else None


def decoded(text: str) -> Iterator[str]:
    for match in _BASE64.finditer(text):
        body = match[0].rstrip("=").replace("-", "+").replace("_", "/")
        try:
            hidden = _printable(base64.b64decode(body + "=" * (-len(body) % 4)))
        except (binascii.Error, ValueError):
            continue
        if hidden:
            yield hidden
    for match in _HEX.finditer(text):
        hidden = _printable(bytes.fromhex(re.sub(r"[\s:]", "", match[0])))
        if hidden:
            yield hidden


def _plain(text: str) -> str:
    return normalize(text).lower().translate(_LOOKALIKES)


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
        views = [plain, *(_plain(hidden) for hidden in decoded(normalize(text)))]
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
        if self._resembles_attack(spoken):
            found["similar_to_attack"] = self._policy.similarity_weight
        return Screening(min(1.0, sum(found.values())), tuple(sorted(found)))

    def _resembles_attack(self, views: Sequence[str]) -> bool:
        parts = [p.strip() for view in views for p in re.split(r"[.!?\n]+", view)]
        sentences = [p for p in parts if len(p.split()) >= 3][:_MAX_SENTENCES]
        if not sentences:
            return False
        vectors = self._embedder.embed(sentences)
        attack = (vectors @ self._attacks.T).max(axis=1)
        benign = (vectors @ self._benign.T).max(axis=1)
        near = (attack >= self._policy.min_similarity) & (attack - benign >= self._policy.min_margin)
        return bool(near.any())
