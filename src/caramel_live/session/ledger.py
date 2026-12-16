"""Keep the local conversation in order, trimming interrupted speech to what played."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from caramel_live.audio.aligner import WordTimestamp

PARTIAL_WORD_MIN_HEARD_MS = 60.0
DEFAULT_MAX_HISTORY_CHARS = 24_000


@dataclass
class ConversationItem:
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    item_id: str = field(default_factory=lambda: f"item_{uuid.uuid4().hex[:16]}")
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str | None = None
    words: list[WordTimestamp] = field(default_factory=list)
    generated_audio_ms: float = 0.0


class ConversationLedger:
    def __init__(self, *, max_history_chars: int = DEFAULT_MAX_HISTORY_CHARS) -> None:
        self._items: dict[str, ConversationItem] = {}
        self.max_history_chars = max(1, int(max_history_chars))

    def add_user_message(self, text: str) -> ConversationItem:
        item = ConversationItem(role="user", text=text)
        self._items[item.item_id] = item
        return item

    def create_assistant_item(self) -> ConversationItem:
        item = ConversationItem(role="assistant")
        self._items[item.item_id] = item
        return item

    def append_assistant_clause(
        self,
        item_id: str,
        display_text: str,
        word_timestamps: list[WordTimestamp],
        duration_ms: float,
    ) -> None:
        item = self._items[item_id]
        item.text = f"{item.text} {display_text}".strip()
        item.words.extend(word_timestamps)
        item.generated_audio_ms += duration_ms

    def attach_tool_call(
        self,
        item_id: str,
        *,
        call_id: str,
        name: str,
        arguments_json: str,
    ) -> None:
        self._items[item_id].tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments_json},
            }
        )

    def add_tool_output(self, *, call_id: str, output: str) -> None:
        item = ConversationItem(role="tool", text=output, tool_call_id=call_id)
        self._items[item.item_id] = item

    def truncate_item(self, item_id: str, audio_end_ms: float) -> None:
        """Keep completed words and partial words heard for at least 60 ms."""
        item = self._items.get(item_id)
        if item is None or item.role != "assistant":
            raise KeyError(f"Assistant item {item_id!r} not found")

        end_ms = max(0.0, float(audio_end_ms))
        if item.words:
            heard = [
                word.word
                for word in item.words
                if word.end_ms <= end_ms or end_ms - word.start_ms >= PARTIAL_WORD_MIN_HEARD_MS
            ]
        elif item.generated_audio_ms > 0:
            words = item.text.split()
            ratio = min(1.0, end_ms / item.generated_audio_ms)
            heard = words[: round(len(words) * ratio)]
        else:
            heard = []
        item.text = " ".join([*heard, "[interrupted]"])
        item.words = [word for word in item.words if word.start_ms < end_ms]

    def to_chat_messages(
        self, *, exclude: str, max_chars: int | None = None
    ) -> list[dict[str, Any]]:
        """Skip the in-progress assistant item and bound history on whole-turn boundaries.

        Never separates an assistant message carrying `tool_calls` from its
        subsequent `role: "tool"` output messages.
        """
        raw: list[dict[str, Any]] = []
        for item in self._items.values():
            if item.item_id == exclude:
                continue
            message: dict[str, Any] = {"role": item.role, "content": item.text}
            if item.role == "assistant":
                message["content"] = item.text or None
                if item.tool_calls:
                    message["tool_calls"] = item.tool_calls
            elif item.role == "tool":
                message["tool_call_id"] = item.tool_call_id
            raw.append(message)

        if not raw:
            return []

        budget = self.max_history_chars if max_chars is None else max(1, int(max_chars))

        # Group messages into atomic turn blocks so trimming always starts on a
        # clean turn boundary and never orphans tool results from tool_calls.
        blocks: list[list[dict[str, Any]]] = []
        for msg in raw:
            if not blocks or (msg["role"] == "user" and blocks[-1][0]["role"] == "user"):
                blocks.append([msg])
            elif msg["role"] == "user":
                blocks.append([msg])
            else:
                blocks[-1].append(msg)

        def _block_chars(block: list[dict[str, Any]]) -> int:
            total = 0
            for m in block:
                total += len(m.get("content") or "")
                if "tool_calls" in m:
                    total += len(json.dumps(m["tool_calls"], separators=(",", ":")))
            return max(total, 1)

        kept_rev: list[list[dict[str, Any]]] = []
        used = 0
        for idx in range(len(blocks) - 1, -1, -1):
            blk = blocks[idx]
            cost = _block_chars(blk)
            if kept_rev and used + cost > budget:
                break
            kept_rev.append(blk)
            used += cost

        kept_rev.reverse()
        return [m for blk in kept_rev for m in blk]
