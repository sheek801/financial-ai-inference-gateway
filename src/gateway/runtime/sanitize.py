"""Cleans what the model writes before it is run, stored, or sent back to the provider."""

from typing import Any

from gateway.contracts.llm import Block, TextBlock, ToolUseBlock
from gateway.determinism import IdGenerator
from gateway.guardrails.pii import PiiKind, redact
from gateway.tools.schemas import ARGUMENTS

_REMOVED = "[REMOVED]"
_MAX_NUMBER = 10**7  # 8 digits or more could be an account number; this still allows $99,999.99 in cents


class ReplySanitizer:
    """Every part of a tool call is model output, including its ID, its name and its argument names."""

    def __init__(self, ids: IdGenerator) -> None:
        self._ids = ids
        self.found: set[PiiKind] = set()

    def __call__(self, content: tuple[Block, ...]) -> tuple[Block, ...]:
        cleaned: list[Block] = []
        for block in content:
            if isinstance(block, TextBlock):
                if text := self._text(block.text).strip():  # it may hold only invisible characters
                    cleaned.append(TextBlock(text=text))
            elif isinstance(block, ToolUseBlock):
                cleaned.append(self._call(block))
            # Other blocks, such as thinking, cannot be inspected, so they are dropped. `check_config`
            # refuses models that would need them sent back.
        return tuple(cleaned)

    def _text(self, text: str) -> str:
        clean, kinds = redact(text)
        self.found.update(kinds)
        return clean

    def _call(self, block: ToolUseBlock) -> ToolUseBlock:
        model = ARGUMENTS.get(block.name)
        known = model.model_fields if model else {}
        arguments = {name: self._value(value) for name, value in block.input.items() if name in known}
        if len(arguments) < len(block.input):
            arguments["unexpected_field"] = _REMOVED  # keeps the call invalid without repeating the name
        return ToolUseBlock(
            id=self._ids.new("toolu"), name=block.name if model else "unknown_tool", input=arguments
        )

    def _value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._text(value)
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int) and abs(value) < _MAX_NUMBER:
            return value
        return _REMOVED  # fails validation, so the model is told to correct it
