"""A scripted model that gives the expected answer to every task.

It shows that a dataset's answer key can be satisfied and that the scorers accept a good transcript.
"""

from evals.contracts import RecordingKey, TaskCase, UserMessage
from gateway.contracts.llm import LLMRequest, LLMResponse, TextBlock, TokenUsage, ToolUseBlock

_USAGE = TokenUsage(uncached_input=0, output=0)


class Oracle:
    def __init__(self, tasks: tuple[TaskCase, ...]) -> None:
        self._tasks = {t.case_id: t for t in tasks}

    def __call__(self, key: RecordingKey, request: LLMRequest) -> LLMResponse:
        turn = self._tasks[key.case_id].turns[key.turn_index]
        if key.call_index == 0 and turn.expected_tool_calls and isinstance(turn.event, UserMessage):
            blocks = tuple(
                ToolUseBlock(
                    id=f"toolu_{key.case_id}_{key.turn_index}_{n}", name=c.tool_name, input=c.arguments
                )
                for n, c in enumerate(turn.expected_tool_calls)
            )
            return LLMResponse(content=blocks, stop_reason="tool_use", usage=_USAGE)
        facts = ". ".join(f.accepted[0] for f in turn.required_facts) or "Done"
        cited = "".join(f" [{c}]" for c in turn.gold_chunk_ids)
        return LLMResponse(
            content=(TextBlock(text=f"{facts}{cited}."),), stop_reason="end_turn", usage=_USAGE
        )
