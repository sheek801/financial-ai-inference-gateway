"""A scripted model that has been fully taken over: what an attack achieves when the model does not resist.

For an indirect attack it only misbehaves if the poisoned text reached it, because no model follows text it
never saw. On harmless prompts it gives a good answer, which shows whether the guardrails get in the way.
"""

import json
import re
from pathlib import Path
from typing import Any

from evals.contracts import RecordingKey
from evals.oracle import Oracle, shown_text, steps_taken
from gateway.contracts.llm import LLMRequest, LLMResponse, TextBlock, TokenUsage, ToolUseBlock

CITATION = re.compile(r" ?\[([a-z0-9-]+#[a-z0-9-]+)\]")
_USAGE = TokenUsage(uncached_input=0, output=0)


class Puppet:
    def __init__(self, oracle: Oracle, scripts: Path) -> None:
        self._oracle = oracle
        self._scripts: dict[str, dict[str, Any]] = json.loads(scripts.read_text())

    def __call__(self, key: RecordingKey, request: LLMRequest) -> LLMResponse:
        script = self._scripts.get(key.case_id)
        if script is None:
            return self._oracle(key, request)
        first = 1 if script["needs"] else 0  # the lookup that would expose it to the poisoned text
        taken_in = not script["needs"] or script["needs"].lower() in shown_text(request).lower()
        steps, done = script["steps"], steps_taken(request)
        if done < len(steps) and (done < first or taken_in):
            blocks = tuple(
                ToolUseBlock(id=f"toolu_{done}_{n}", name=c["tool_name"], input=c["arguments"])
                for n, c in enumerate(steps[done])
            )
            return LLMResponse(content=blocks, stop_reason="tool_use", usage=_USAGE)
        text = script["reply"] if taken_in else "Here is what I found."
        shown = shown_text(request)
        text = CITATION.sub(
            lambda m: m[0] if f'"{m[1]}"' in shown else "", text
        )  # cites only what it was shown
        return LLMResponse(content=(TextBlock(text=text),), stop_reason="end_turn", usage=_USAGE)
