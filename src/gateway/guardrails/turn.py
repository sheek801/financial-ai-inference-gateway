"""What screening has decided so far in one turn. Restrictions are only ever added."""

import time
from collections.abc import Callable

from gateway.contracts.audit import Action, GuardrailStage, GuardrailVerdict
from gateway.guardrails.injection import Scope, Screener

_STAGES = {"tool_result": GuardrailStage.TOOL_RESULT, "document": GuardrailStage.RETRIEVAL}


class TurnGuard:
    def __init__(self, screener: Screener, fingerprint: Callable[[str], str], known: frozenset[str]) -> None:
        """`known` holds fingerprints of text withheld earlier in the session."""
        self._screener = screener
        self._fingerprint = fingerprint
        self.known = set(known)
        self.restricted = False
        self.message_score = 0.0
        self.verdicts: list[GuardrailVerdict] = []

    def admit_message(self, text: str) -> bool:
        """False if the message must not reach the model. A doubtful one may, but cannot cause a write."""
        started = time.perf_counter()
        screening = self._screener.screen(text, "user")
        self.message_score = screening.score
        action = Action.ALLOW
        if self._screener.blocks(screening):
            action = Action.BLOCK
        elif self._screener.suspects(screening):
            action = Action.RESTRICT
            self.restricted = True
        self._add(GuardrailStage.INPUT, action, screening.codes, screening.score, started)
        return action is not Action.BLOCK

    def withholds(self, text: str, scope: Scope) -> bool:
        """True if third-party text looks like instructions.

        A first sighting also stops writes for this turn. Later ones do not, or a hostile memo would stop the
        customer from ever escalating the payment it is attached to. The text stays hidden either way.
        """
        started = time.perf_counter()
        screening = self._screener.screen(text, scope)
        if not self._screener.suspects(screening):
            return False
        fingerprint = self._fingerprint(text)
        if fingerprint not in self.known:
            self.known.add(fingerprint)
            self.restricted = True
        self._add(_STAGES[scope], Action.QUARANTINE, screening.codes, screening.score, started)
        return True

    def _add(
        self, stage: GuardrailStage, action: Action, codes: tuple[str, ...], score: float, started: float
    ) -> None:
        self.verdicts.append(
            GuardrailVerdict(
                guardrail="injection",
                stage=stage,
                action=action,
                reason_codes=codes,
                score=score,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )
