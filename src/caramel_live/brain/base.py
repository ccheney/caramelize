"""ReasoningBackend protocol and structured streaming event types."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass(frozen=True)
class BrainTextDelta:
    text: str


@dataclass(frozen=True)
class BrainToolCall:
    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class BrainUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    generation_tps: float | None = None


BrainEvent = BrainTextDelta | BrainToolCall | BrainUsage


class ReasoningBackend(Protocol):
    """Pluggable streaming reasoning and JSON Schema tool-calling backend."""

    def render_tool_prompt(self, instructions: str, tools: list[ToolDefinition]) -> str: ...

    def stream_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        instructions: str,
        tools: list[ToolDefinition],
        tool_instructions: str | None = None,
    ) -> AsyncIterator[BrainEvent]: ...
