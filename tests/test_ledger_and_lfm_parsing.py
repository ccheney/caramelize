"""Tests for ConversationLedger bounds/truncation and LFMBackend unified single-pass logic."""

from __future__ import annotations

import json
import threading

import pytest

from caramel_live.audio.aligner import proportional_word_timestamps
from caramel_live.brain.base import BrainTextDelta, BrainToolCall, BrainUsage, ToolDefinition
from caramel_live.brain.lfm import (
    LFMBackend,
    _compose_system_prompt,
    _DecodePart,
    _InvalidCall,
    _Reply,
    _Tools,
)
from caramel_live.session.ledger import ConversationLedger


def test_ledger_truncates_on_heard_words_with_60ms_partial_rule() -> None:
    ledger = ConversationLedger()
    ledger.add_user_message("Tell me a story.")
    item = ledger.create_assistant_item()
    text = "Once upon a midnight dreary"
    words = proportional_word_timestamps(text, 2500.0, offset_ms=0.0)
    ledger.append_assistant_clause(item.item_id, text, words, 2500.0)

    # Cut right after second word ("upon") plus 70 ms into third word ("a")
    cut_ms = words[2].start_ms + 70.0
    ledger.truncate_item(item.item_id, cut_ms)
    msgs = ledger.to_chat_messages(exclude="")
    assert msgs[-1]["content"] == "Once upon a [interrupted]"


def test_ledger_sliding_window_never_orphans_tool_outputs() -> None:
    ledger = ConversationLedger(max_history_chars=120)

    # Turn 1 (old, should be evicted)
    ledger.add_user_message("Old question number one with plenty of filler text here.")
    a1 = ledger.create_assistant_item()
    ledger.append_assistant_clause(a1.item_id, "Old reply number one with plenty of filler text here.", [], 500.0)

    # Turn 2 (tool call + tool output + answer — atomic block!)
    ledger.add_user_message("Roll a die.")
    a2 = ledger.create_assistant_item()
    ledger.attach_tool_call(a2.item_id, call_id="c1", name="roll_die", arguments_json='{"sides":6}')
    ledger.add_tool_output(call_id="c1", output='{"roll":6}')
    a2_done = ledger.create_assistant_item()
    ledger.append_assistant_clause(a2_done.item_id, "You rolled a six.", [], 300.0)

    msgs = ledger.to_chat_messages(exclude="")
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "Roll a die."
    roles = [m["role"] for m in msgs]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert msgs[1]["tool_calls"][0]["id"] == "c1"
    assert msgs[2]["tool_call_id"] == "c1"


def test_tools_registry_validation_and_duplicate_call_guard() -> None:
    tool = ToolDefinition(
        name="roll-die",
        description="Roll a die",
        parameters={
            "type": "object",
            "properties": {"from": {"type": "integer"}, "sides": {"type": "integer"}},
            "required": ["sides"],
            "additionalProperties": False,
        },
    )
    reg_lfm = _Tools([tool], "lfm")
    assert reg_lfm.names["roll-die"] == "roll_die"
    assert reg_lfm.keys["roll-die"]["from"] == "_from"

    calls = list(reg_lfm.parse("[roll_die(_from=1, sides=6)]"))
    assert len(calls) == 1 and calls[0].name == "roll-die"
    assert json.loads(calls[0].arguments_json) == {"from": 1, "sides": 6}

    # History marks call as previously invoked; repeating identical call in same turn raises _InvalidCall
    reg_lfm.history(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "roll-die", "arguments": '{"from":1,"sides":6}'}}],
        }
    )
    with pytest.raises(_InvalidCall):
        list(reg_lfm.parse("[roll_die(_from=1, sides=6)]"))

    # Qwen family JSON parser
    reg_qwen = _Tools([tool], "qwen")
    q_calls = list(reg_qwen.parse('{"name": "roll-die", "arguments": {"sides": 20}}'))
    assert len(q_calls) == 1 and json.loads(q_calls[0].arguments_json) == {"sides": 20}


def test_reply_parser_hides_think_and_tool_markers_without_leaking() -> None:
    tool = ToolDefinition(
        name="roll_die",
        description="Roll a die",
        parameters={"type": "object", "properties": {"sides": {"type": "integer"}}, "required": []},
    )
    reg = _Tools([tool], "lfm")
    reply = _Reply(reg)
    out = []
    for piece in [
        "<think>secret reasoning</think>",
        "<|tool_call_",
        "start|>[roll_die(sides=6)]<|tool_",
        "call_end|>",
    ]:
        out.extend(reply.feed(piece))
    out.extend(reply.finish("stop"))

    assert not any(isinstance(e, BrainTextDelta) for e in out)
    calls = [e for e in out if isinstance(e, BrainToolCall)]
    assert len(calls) == 1 and calls[0].name == "roll_die"


def test_compose_system_prompt_strips_legacy_say_none_directive() -> None:
    composed = _compose_system_prompt(
        "Speak naturally.",
        "Decide whether the user needs a function. Say NONE for all casual or creative requests. Use a function only for a matching explicit request.",
        has_tools=True,
    )
    assert "Say NONE" not in composed
    assert "Speak naturally." in composed
    assert "matching explicit request" in composed


def test_unified_single_pass_generate_and_duplicate_tool_fallback() -> None:
    tool = ToolDefinition(
        name="roll_die",
        description="Roll a die",
        parameters={"type": "object", "properties": {"sides": {"type": "integer"}}, "required": []},
    )

    class _StubBackend(LFMBackend):
        def __init__(self, family: str, scripted_passes: list[list[_DecodePart]]):
            self._family = family
            self._tools_cache_key = None
            self._tools_cache_val = None
            self._empty_tools = _Tools([], family)
            self._closed = threading.Event()
            self._max_tokens = 128
            self._max_tool_tokens = 128
            self._scripted = list(scripted_passes)
            self.decode_calls = 0

        def _prompt(self, instructions, history, tools=None):
            return [1, 2, 3, 4]

        def _decode(self, stage, instr_key, prompt, stopped, **kwargs):
            self.decode_calls += 1
            for part in self._scripted.pop(0):
                yield part

    # Qwen family: single-pass handles casual speech without a second cache
    q1 = _StubBackend("qwen", [[_DecodePart("Mars has rusty dust.", 5, 115.0, finish_reason="stop")]])
    evs1 = list(q1._generate([{"role": "user", "content": "Fact?"}], "Speak.", [tool], threading.Event(), ""))
    assert q1.decode_calls == 1
    assert any(isinstance(e, BrainTextDelta) and "rusty dust" in e.text for e in evs1)
    assert any(isinstance(e, BrainUsage) for e in evs1)

    # Qwen family: single-pass handles tool call directly
    q2 = _StubBackend("qwen", [[_DecodePart('<tool_call>\n{"name": "roll_die", "arguments": {"sides": 6}}\n</tool_call>', 8, 115.0, finish_reason="stop")]])
    evs2 = list(q2._generate([{"role": "user", "content": "Roll a die."}], "Speak.", [tool], threading.Event(), ""))
    assert q2.decode_calls == 1
    assert any(isinstance(e, BrainToolCall) and e.name == "roll_die" for e in evs2)

    # Qwen family: duplicate tool proposal after tool output falls back cleanly to schema-free spoken reply
    history_with_tool = [
        {"role": "user", "content": "Roll a die."},
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "roll_die", "arguments": '{"sides":6}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"roll":6}'},
    ]
    q3 = _StubBackend(
        "qwen",
        [
            [_DecodePart('<tool_call>\n{"name": "roll_die", "arguments": {"sides": 6}}\n</tool_call>', 8, 115.0, finish_reason="stop")],
            [_DecodePart("You rolled a six.", 5, 115.0, finish_reason="stop")],
        ],
    )
    evs3 = list(q3._generate(history_with_tool, "Speak.", [tool], threading.Event(), ""))
    assert q3.decode_calls == 2
    assert any(isinstance(e, BrainTextDelta) and "six" in e.text for e in evs3)

    # LFM family: fast 1-token tool gate rejects casual query then speaks on clean schema-free prompt
    l1 = _StubBackend(
        "lfm",
        [
            [_DecodePart("Once", 1, 350.0, finish_reason=None)],
            [_DecodePart("Once upon a time, a brave lion roamed.", 9, 360.0, finish_reason="stop")],
        ],
    )
    evs_l1 = list(l1._generate([{"role": "user", "content": "Tell me a story."}], "Speak.", [tool], threading.Event(), "Use tools."))
    assert l1.decode_calls == 2
    assert any(isinstance(e, BrainTextDelta) and "brave lion" in e.text for e in evs_l1)

    # LFM family: explicit tool call fires directly from tool gate in 1 pass
    l2 = _StubBackend("lfm", [[_DecodePart("<|tool_call_start|>[roll_die(sides=6)]<|tool_call_end|>", 8, 360.0, finish_reason="stop")]])
    evs_l2 = list(l2._generate([{"role": "user", "content": "Roll a die."}], "Speak.", [tool], threading.Event(), "Use tools."))
    assert l2.decode_calls == 1
    assert any(isinstance(e, BrainToolCall) and e.name == "roll_die" for e in evs_l2)
