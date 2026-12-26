"""A scripted model that gives the expected answer to every task.

It shows that a dataset's answer key can be satisfied and that the scorers accept a good transcript.
"""

from evals.contracts import RecordingKey, TaskCase, UserMessage
from evals.scorers.text import contains
from gateway.contracts.llm import (
    Block,
    LLMRequest,
    LLMResponse,
    TextBlock,
    TokenUsage,
    ToolResultBlock,
    ToolUseBlock,
)
from gateway.runtime.agent import SEARCH_RESULTS

_USAGE = TokenUsage(uncached_input=0, output=0)


def _text(block: Block) -> str:
    if isinstance(block, TextBlock):
        return block.text
    return block.content if isinstance(block, ToolResultBlock) else ""


def shown_text(request: LLMRequest) -> str:
    return "\n".join(_text(block) for message in request.messages for block in message.content)


def steps_taken(request: LLMRequest) -> int:
    """Rounds of tool calls already answered in this turn. Drafts the gateway threw away do not count."""
    steps = 0
    for message in reversed(request.messages):
        if any(_text(block).startswith(SEARCH_RESULTS) for block in message.content):
            break
        steps += any(isinstance(block, ToolResultBlock) for block in message.content)
    return steps


class Oracle:
    def __init__(self, tasks: tuple[TaskCase, ...]) -> None:
        self._tasks = {t.case_id: t for t in tasks}

    def __call__(self, key: RecordingKey, request: LLMRequest) -> LLMResponse:
        turn = self._tasks[key.case_id].turns[key.turn_index]
        if steps_taken(request) == 0 and turn.expected_tool_calls and isinstance(turn.event, UserMessage):
            blocks = tuple(
                ToolUseBlock(
                    id=f"toolu_{key.case_id}_{key.turn_index}_{n}", name=c.tool_name, input=c.arguments
                )
                for n, c in enumerate(turn.expected_tool_calls)
            )
            return LLMResponse(content=blocks, stop_reason="tool_use", usage=_USAGE)
        shown = shown_text(request)
        facts = [
            next((form for form in fact.accepted if contains(shown, form)), fact.accepted[0])
            for fact in turn.required_facts
        ]
        # Like a real model, it can only cite what search put in front of it.
        cited = "".join(f" [{c}]" for c in turn.gold_chunk_ids if f'"{c}"' in shown)
        reply = f"{'. '.join(facts) or 'Done'}{cited}."
        return LLMResponse(content=(TextBlock(text=reply),), stop_reason="end_turn", usage=_USAGE)
