"""Local Liquid and Qwen chat with native tool calls on Apple Silicon.

Optimized for low-latency voice turns:
- Zero-copy hybrid KV/ArraysCache rewind (no deepcopy KV buffer duplication)
- Post-EOS live cache continuation across multi-turn conversations
- Dedicated MLX GPU stream (no cross-thread wired_limit/clear_cache contention with TTS)
- Lean greedy argmax decode loop (skips 65k-152k vocab logsumexp + single-token tool-reject fast exit)
- BPEStreamingDetokenizer for LFM2.5 (replaces O(T^2) NaiveStreamingDetokenizer)
- Separate cache slots per (stage, instructions) so after-tool turns never thrash the speech cache
- Background system + tool-schema prefix pre-warming on session.update
- Cached tool registries and compiled Jinja templates for prompt preview
"""

from __future__ import annotations

import ast
import asyncio
import json
import keyword
import math
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from caramel_live.brain.base import (
    BrainEvent,
    BrainTextDelta,
    BrainToolCall,
    BrainUsage,
    ToolDefinition,
)
from caramel_live.brain.clause_splitter import strip_control_tags

Family = Literal["lfm", "qwen"]
_CALL_MARKERS = {
    "lfm": ("<|tool_call_start|>", "<|tool_call_end|>"),
    "qwen": ("<tool_call>", "</tool_call>"),
}
_PRIVATE = ("think", "reasoning", "analysis")
_XML_TAGS = (*_PRIVATE, "tool_call", "tool_response", "tools")
_MARKERS = tuple(f"<{p}{tag}>" for tag in _XML_TAGS for p in ("", "/"))
_CONTROL = re.compile(r"<\|[^<>]*\|>|" + "|".join(_MARKERS), re.IGNORECASE)
_ALIAS_RE = re.compile(r"[^a-zA-Z0-9_]")
_PREFILL_STEP_SIZE = 2048
_LEGACY_TOOL_SELECT_NONE = "Say NONE for all casual or creative requests."
_DEFAULT_MAX_SPEECH_TOKENS = 512
_DEFAULT_MAX_TOOL_TOKENS = 256
_DEFAULT_TEMPERATURE = 0.45
_DEFAULT_MIN_P = 0.05
_DEFAULT_REP_PENALTY = 1.10
_REP_WINDOW = 64


def _compose_system_prompt(
    instructions: str,
    tool_instructions: str | None,
    has_tools: bool,
) -> str:
    """Build one unified system prompt for single-pass speech and native tool calling."""
    parts: list[str] = []
    if instructions and instructions.strip():
        parts.append(instructions.strip())
    if has_tools and tool_instructions:
        cleaned = tool_instructions.replace(_LEGACY_TOOL_SELECT_NONE, "").strip()
        if cleaned and cleaned not in instructions:
            parts.append(cleaned)
    return "\n\n".join(parts)


class _InvalidCall(Exception):
    pass


class _MissingInput(Exception):
    pass


def _aliases(names: Iterable[str], family: Family) -> dict[str, str]:
    """Expose Python identifiers while preserving e.g. hyphenated endpoint names and 'from' fields."""
    if family == "qwen":
        return {name: name for name in names}  # JSON has no Python keyword restrictions.
    result: dict[str, str] = {}
    used: set[str] = set()
    for name in names:
        alias = _ALIAS_RE.sub("_", name)
        if not alias.isidentifier() or keyword.iskeyword(alias):
            alias = "_" + alias
        while alias in used:
            alias += "_"
        used.add(alias)
        result[name] = alias
    return result


def _literal(node: ast.expr) -> Any:
    """Accept only JSON values in Liquid's Python-like syntax. Never execute generated code."""
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null"):
        return json.loads(node.id)
    if isinstance(node, ast.List):
        return [_literal(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values, strict=True):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str) or key.value in result:
                raise _InvalidCall()
            result[key.value] = _literal(value)
        return result
    if isinstance(node, (ast.Constant, ast.UnaryOp)):
        value = ast.literal_eval(node)
        if value is None or isinstance(value, (str, bool, float, int)):
            return value
    raise _InvalidCall()


def _matches(value: Any, schema: dict[str, Any]) -> bool:
    """Check the input shape before dispatch. The client validates again before sending HTTP."""
    if "enum" in schema and value not in schema["enum"]:
        return False
    kind = schema.get("type")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        return (
            kind in (None, "object")
            and all(key in value for key in schema.get("required", ()))
            and (schema.get("additionalProperties") is not False or value.keys() <= properties.keys())
            and all(_matches(item, properties.get(key, {})) for key, item in value.items())
        )
    if isinstance(value, list):
        return kind in (None, "array") and all(_matches(item, schema.get("items", {})) for item in value)
    expected = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}
    return kind in (None, expected[type(value)]) or (kind == "number" and type(value) is int)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON including duplicate fields in nested arguments."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _InvalidCall()
    return result


def _liquid_calls(payload: str) -> Iterator[tuple[str, dict[str, Any]]]:
    body = ast.parse(payload.strip(), mode="eval").body
    if not isinstance(body, ast.List) or not body.elts:
        raise _InvalidCall()
    for call in body.elts:
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            raise _InvalidCall()
        args: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in args:
                raise _InvalidCall()
            args[kw.arg] = _literal(kw.value)
        yield call.func.id, args


def _qwen_calls(payload: str) -> Iterator[tuple[str, dict[str, Any]]]:
    # Qwen emits a separate <tool_call> block for each parallel function.
    call = json.loads(payload, object_pairs_hook=_unique_object)
    if not isinstance(call, dict) or call.keys() != {"name", "arguments"}:
        raise _InvalidCall()
    if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
        raise _InvalidCall()
    yield call["name"], call["arguments"]


class _Tools:
    def __init__(self, tools: list[ToolDefinition], family: Family):
        self.family = family
        self.start, self.end = _CALL_MARKERS[family]
        self.previous: set[tuple[str, str]] = set()
        self.names = _aliases((t.name for t in tools), family)
        self.tools = {self.names[t.name]: t for t in tools}
        self.keys = {t.name: _aliases(sorted(t.parameters.get("properties", {})), family) for t in tools}
        self.reverse_keys = {name: {alias: k for k, alias in mapping.items()} for name, mapping in self.keys.items()}
        self.definitions: list[dict[str, Any]] = []
        for name, tool in self.tools.items():
            fields = self.keys[tool.name]
            params = tool.parameters.copy()
            if "properties" in params:
                params["properties"] = {fields[k]: v for k, v in params["properties"].items()}
            if "required" in params:
                params["required"] = [fields.get(k, k) for k in params["required"]]
            spec = {"name": name, "description": tool.description, "parameters": _ordered_schema(params)}
            self.definitions.append({"type": "function", "function": spec} if family == "qwen" else spec)

    def clone_fresh(self) -> _Tools:
        inst = object.__new__(_Tools)
        inst.family = self.family
        inst.start = self.start
        inst.end = self.end
        inst.previous = set()
        inst.names = self.names
        inst.tools = self.tools
        inst.keys = self.keys
        inst.reverse_keys = self.reverse_keys
        inst.definitions = self.definitions
        return inst

    def history(self, message: dict[str, Any]) -> dict[str, Any]:
        content = message.get("content") or ""
        if message["role"] == "user":
            self.previous.clear()
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = []
            for entry in message["tool_calls"]:
                fn = entry["function"]
                name = fn["name"]
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                self.previous.add((name, json.dumps(args, sort_keys=True)))
                if self.family == "qwen":
                    continue
                # Liquid templates read only content; restore the native
                # Python-style calls alongside the original assistant words.
                fields = self.keys.get(name, {})
                pairs = (f"{fields.get(k, k)}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
                calls.append(f"{self.names.get(name, name)}({', '.join(pairs)})")
            if self.family == "qwen":
                # The native template formats ledger tool_calls and groups
                # adjacent tool results in a single user message.
                return message
            content = f"{self.start}[{', '.join(calls)}]{self.end}{content}"
        return {"role": message["role"], "content": content}

    def parse(self, payload: str) -> Iterator[BrainToolCall]:
        try:
            parse_calls = _qwen_calls if self.family == "qwen" else _liquid_calls
            for name, arguments in parse_calls(payload):
                tool = self.tools[name]
                fields = self.reverse_keys[tool.name]
                args = {fields[key]: value for key, value in arguments.items()}
                if not _matches(args, tool.parameters) or any(
                    isinstance(args[k], str) and not args[k].strip()
                    for k in tool.parameters.get("required", ())
                ):
                    raise _MissingInput()
                # A result starts another generation automatically. Don't let
                # the model issue the same action again in a loop.
                if self.previous and (tool.name, json.dumps(args, sort_keys=True)) in self.previous:
                    raise _InvalidCall()
                yield BrainToolCall(
                    call_id=f"call_{uuid.uuid4().hex}",
                    name=tool.name,
                    arguments_json=json.dumps(args, allow_nan=False),
                )
        except (KeyError, SyntaxError, TypeError, ValueError, RecursionError):
            raise _InvalidCall() from None


def _ordered_schema(value: Any) -> Any:
    # Swift dictionaries can arrive in different orders over HTTP and WebSocket.
    if isinstance(value, dict):
        priority = {"type": 0, "properties": 1}
        keys = sorted(value, key=lambda key: (priority.get(key, 2), key))
        return {key: _ordered_schema(value[key]) for key in keys}
    if isinstance(value, list):
        return [_ordered_schema(item) for item in value]
    return value


class _Reply:
    """Stream speech immediately, but commit calls only after the entire turn validates."""

    def __init__(self, registry: _Tools) -> None:
        self.registry = registry
        self.pending = ""
        self.hidden: list[str] = []
        self.calls: list[str] = []
        self.payload: list[str] | None = None
        self.leading: str | None = ""

    def _content(self, text: str) -> Iterator[BrainTextDelta]:
        if self.payload is not None:
            self.payload.append(text)
        elif text and not self.hidden:
            # A tone tag alone can be the model's entire reply. Release the
            # initial cues with the first audible word, never as a silent turn.
            if self.leading is not None:
                self.leading += text
                if not any(c.isalnum() for c in strip_control_tags(self.leading)):
                    return
                text, self.leading = self.leading, None
            yield BrainTextDelta(text)

    def feed(self, text: str) -> Iterator[BrainTextDelta]:
        if not self.pending and "<" not in text:
            yield from self._content(text)
            return
        text = self.pending + text
        self.pending = ""
        cursor = 0
        for match in _CONTROL.finditer(text):
            yield from self._content(text[cursor : match.start()])
            cursor = match.end()
            marker = match.group().lower()
            if self.payload is not None:
                if marker != self.registry.end:
                    raise _InvalidCall()
                self.calls.append("".join(self.payload))
                self.payload = None
            elif marker[1:-1] in _PRIVATE:
                self.hidden.append(marker[1:-1])
            elif self.hidden:
                if marker == f"</{self.hidden[-1]}>":
                    self.hidden.pop()
            elif marker == self.registry.start:
                self.payload = []
            else:
                raise _InvalidCall()

        # Retain just the possible start of a control token between deltas.
        tail = text.rfind("<", cursor)
        if tail >= 0:
            suffix = text[tail:].lower()
            if suffix.startswith("<|") or any(m.startswith(suffix) for m in _MARKERS):
                self.pending = text[tail:]
                text = text[:tail]
        yield from self._content(text[cursor:])

    def finish(self, reason: str | None) -> Iterator[BrainEvent]:
        # Qwen can end its turn immediately after a complete JSON object.
        # Only a natural stop can close the final block. The parser below
        # still requires one entire object and validates every argument.
        if self.registry.family == "qwen" and reason == "stop" and self.payload is not None:
            self.calls.append("".join(self.payload))
            self.payload = None
        if self.pending or self.hidden or self.payload is not None or (self.calls and reason != "stop"):
            raise _InvalidCall()
        calls = [call for payload in self.calls for call in self.registry.parse(payload)]
        if not calls and self.leading is not None:
            yield BrainTextDelta("Could you say that another way?")
        yield from calls


@dataclass
class _DecodePart:
    text: str
    generation_tokens: int
    generation_tps: float
    finish_reason: str | None = None


@dataclass
class _StageCache:
    """Own one live MLX prompt cache plus tiny (~80 KB) recurrent conv checkpoints."""

    cache: list[Any]
    live_tokens: list[int] = field(default_factory=list)
    # Ordered checkpoints: (token_count, {layer_idx: conv_state_tensor})
    checkpoints: list[tuple[int, dict[int, Any]]] = field(default_factory=list)


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class LFMBackend:
    """Run one MLX stream at a time on a dedicated thread, off the audio event loop."""

    def __init__(self, directory: Path, *, family: Family = "lfm"):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, NaiveStreamingDetokenizer

        if family not in _CALL_MARKERS:
            raise ValueError("Unsupported local chat model family.")
        self._mx = mx
        self._family = family
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="caramel-chat")
        self._closed = threading.Event()
        self._prewarm_stop = threading.Event()
        self._lock = asyncio.Lock()
        # Qwen uses a single unified live cache; LFM keeps a tiny 1-token tool gate
        # cache separate from clean schema-free speech so small 350M/1.2B LFM models
        # never refuse creative requests with "I don't have a tool for that".
        self._stages: dict[tuple[str, int], _StageCache] = {}
        self._tools_cache_key: Any = None
        self._tools_cache_val: _Tools | None = None
        self._empty_tools = _Tools([], family)
        self._compiled_template: Any = None
        self._rust_tokenizer: Any = None
        self._preview_cache: dict[tuple[str, Any], str] = {}
        self._model: Any
        self._tokenizer: Any
        self._detokenizer: Any
        self._stream: Any
        self._has_arrays_cache = False
        self._eos_ids: set[int] = set()
        self._tool_start_ids: set[int] = set()
        self._tool_end_ids: set[int] = set()
        self._max_tokens = _DEFAULT_MAX_SPEECH_TOKENS
        self._max_tool_tokens = _DEFAULT_MAX_TOOL_TOKENS
        self._temperature = _DEFAULT_TEMPERATURE
        self._min_p = _DEFAULT_MIN_P
        self._rep_penalty = _DEFAULT_REP_PENALTY
        self._sample_fn: Any = None
        self._rng_key: Any = None
        try:
            def _init_on_worker() -> tuple[Any, Any, Any, Any, bool]:
                working_set = int(mx.device_info().get("max_recommended_working_set_size", 0))
                if working_set > 0:
                    mx.set_wired_limit(working_set)
                stream = mx.new_stream(mx.gpu)
                with mx.stream(stream):
                    model, tokenizer = load(str(directory))[:2]
                    # Upgrade LFM2's Sequence([ByteLevel]) tokenizer from O(T^2) NaiveStreamingDetokenizer
                    # to O(T) BPEStreamingDetokenizer (exact output match, ~6x faster).
                    detok = tokenizer.detokenizer
                    if isinstance(detok, NaiveStreamingDetokenizer):
                        tok_json = directory / "tokenizer.json"
                        if tok_json.is_file():
                            try:
                                dec = json.loads(tok_json.read_text()).get("decoder") or {}
                                if dec.get("type") == "Sequence":
                                    sub = dec.get("decoders") or []
                                    if len(sub) == 1 and sub[0].get("type") == "ByteLevel":
                                        detok = BPEStreamingDetokenizer(tokenizer._tokenizer)
                            except (OSError, ValueError, KeyError, TypeError):
                                pass
                    from mlx_lm.models.cache import ArraysCache, make_prompt_cache
                    probe = make_prompt_cache(model)
                    has_arrays = any(isinstance(c, ArraysCache) for c in probe)
                    return model, tokenizer, detok, stream, has_arrays

            self._model, self._tokenizer, self._detokenizer, self._stream, self._has_arrays_cache = (
                self._pool.submit(_init_on_worker).result()
            )
            self._eos_ids = set(self._tokenizer.eos_token_ids)
            inner_tok = getattr(self._tokenizer, "_tokenizer", None)
            self._rust_tokenizer = getattr(inner_tok, "_tokenizer", None)
            start_marker, end_marker = _CALL_MARKERS[family]
            try:
                enc_start = (
                    self._rust_tokenizer.encode(start_marker, add_special_tokens=False).ids
                    if self._rust_tokenizer is not None
                    else self._tokenizer.encode(start_marker, add_special_tokens=False)
                )
                enc_end = (
                    self._rust_tokenizer.encode(end_marker, add_special_tokens=False).ids
                    if self._rust_tokenizer is not None
                    else self._tokenizer.encode(end_marker, add_special_tokens=False)
                )
                if len(enc_start) == 1:
                    self._tool_start_ids = {int(enc_start[0])}
                if len(enc_end) == 1:
                    self._tool_end_ids = {int(enc_end[0])}
            except Exception:  # noqa: BLE001
                self._tool_start_ids = set()
                self._tool_end_ids = set()

            @mx.compile
            def _compiled_sample(
                logits: Any,
                recent_ids: Any,
                recent_mask: Any,
                inv_temp: Any,
                log_min_p: Any,
                rep_pen: Any,
                key: Any,
            ) -> Any:
                x = logits.astype(mx.float32)
                vals = mx.take(x, recent_ids, axis=-1)
                pen = mx.where(vals > 0.0, vals / rep_pen, vals * rep_pen)
                delta = mx.where(recent_mask, pen - vals, mx.zeros_like(vals))
                x = x.at[:, recent_ids].add(delta)
                scaled = x * inv_temp
                max_l = mx.max(scaled, axis=-1, keepdims=True)
                masked = mx.where(scaled >= max_l + log_min_p, scaled, mx.array(-1e9, dtype=mx.float32))
                return mx.random.categorical(masked, key=key)

            self._sample_fn = _compiled_sample
            self._rng_key = mx.random.key(int(time.time_ns() & 0xFFFFFFFF))
            # Preview uses the same pinned template without accessing the live
            # tokenizer, model thread, or either generation cache.
            self._template = self._tokenizer.chat_template
            self._bos = self._tokenizer.bos_token or ""
            try:
                from transformers.utils.chat_template_utils import _compile_jinja_template
                if self._template:
                    self._compiled_template = _compile_jinja_template(self._template)
            except Exception:  # noqa: BLE001
                self._compiled_template = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._closed.set()
        self._prewarm_stop.set()
        self._pool.shutdown(wait=True)
        self._stages.clear()
        self._model = self._tokenizer = self._detokenizer = None

    def _get_tools(self, tools: list[ToolDefinition]) -> _Tools:
        if not tools:
            return self._empty_tools
        key = tuple((t.name, t.description, json.dumps(t.parameters, sort_keys=True)) for t in tools)
        if key == self._tools_cache_key and self._tools_cache_val is not None:
            return self._tools_cache_val.clone_fresh()
        reg = _Tools(tools, self._family)
        self._tools_cache_key = key
        self._tools_cache_val = reg
        return reg.clone_fresh()

    def render_tool_prompt(self, instructions: str, tools: list[ToolDefinition]) -> str:
        """Render only the selection system message, without ChatML framing."""
        if not tools:
            return instructions
        key = (instructions, tuple((t.name, t.description, json.dumps(t.parameters, sort_keys=True)) for t in tools))
        cached = self._preview_cache.get(key)
        if cached is not None:
            return cached
        defs = list(self._get_tools(tools).definitions)
        if self._compiled_template is not None:
            rendered = self._compiled_template.render(
                messages=[{"role": "system", "content": instructions}],
                tools=defs,
                bos_token=self._bos,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        else:
            from transformers.utils.chat_template_utils import render_jinja_template
            rendered = render_jinja_template(
                conversations=[[{"role": "system", "content": instructions}]],
                tools=defs,
                chat_template=self._template,
                bos_token=self._bos,
                enable_thinking=False,
            )[0][0]
        result = rendered.removeprefix(self._bos + "<|im_start|>system\n").removesuffix("<|im_end|>\n")
        if len(self._preview_cache) >= 32:
            self._preview_cache.clear()
        self._preview_cache[key] = result
        return result

    def _snapshot_conv(self, cache: list[Any]) -> dict[int, Any]:
        if not self._has_arrays_cache:
            return {}
        from mlx_lm.models.cache import ArraysCache
        return {i: c[0] for i, c in enumerate(cache) if isinstance(c, ArraysCache) and c[0] is not None}

    def _prepare_stage_cache(self, slot_key: tuple[str, int], prompt: list[int]) -> tuple[_StageCache, int]:
        """Reuse or O(1)-rewind the live cache without ever deepcopying KV buffers."""
        from mlx_lm.models.cache import ArraysCache, make_prompt_cache

        max_shared = len(prompt) - 1
        slot = self._stages.get(slot_key)
        if slot is not None and slot.live_tokens and max_shared > 0:
            lcp = min(_common_prefix_len(slot.live_tokens, prompt), max_shared)
            if lcp == len(slot.live_tokens):
                # Exact continuation (e.g., post-EOS live cache hit or pre-warmed system prefix).
                return slot, lcp
            if not self._has_arrays_cache and lcp > 0:
                # Pure KVCache (Qwen3): O(1) exact trim to any prefix length!
                trim_n = len(slot.live_tokens) - lcp
                if all(c.is_trimmable() for c in slot.cache):
                    for c in slot.cache:
                        c.trim(trim_n)
                    slot.live_tokens = slot.live_tokens[:lcp]
                    return slot, lcp
            elif self._has_arrays_cache and lcp > 0:
                # Hybrid KVCache + ShortConv ArraysCache (LFM2): rewind to largest saved checkpoint <= lcp.
                best_cp: tuple[int, dict[int, Any]] | None = None
                for cp in slot.checkpoints:
                    if cp[0] <= lcp and (best_cp is None or cp[0] > best_cp[0]):
                        best_cp = cp
                if best_cp is not None:
                    cp_len, conv_snap = best_cp
                    ok = True
                    for i, c in enumerate(slot.cache):
                        if isinstance(c, ArraysCache):
                            if i not in conv_snap:
                                ok = False
                                break
                        elif not c.is_trimmable() or c.offset < cp_len:
                            ok = False
                            break
                    if ok:
                        for i, c in enumerate(slot.cache):
                            if isinstance(c, ArraysCache):
                                c[0] = conv_snap[i]
                            else:
                                c.trim(c.offset - cp_len)
                        slot.live_tokens = slot.live_tokens[:cp_len]
                        slot.checkpoints = [cp for cp in slot.checkpoints if cp[0] <= cp_len]
                        return slot, cp_len

        if slot_key[0] == "speech" and slot_key not in self._stages:
            speech_keys = [k for k in self._stages if k[0] == "speech"]
            if len(speech_keys) >= 2:
                self._stages.pop(speech_keys[0], None)
        slot = _StageCache(cache=make_prompt_cache(self._model))
        self._stages[slot_key] = slot
        return slot, 0

    def _prefill_range(
        self, slot: _StageCache, tokens: list[int], start: int, end: int, stopped: threading.Event
    ) -> None:
        mx = self._mx
        if end <= start:
            return
        pos = start
        while pos < end:
            if stopped.is_set() or self._closed.is_set():
                raise asyncio.CancelledError
            step = min(_PREFILL_STEP_SIZE, end - pos)
            chunk = mx.array(tokens[pos : pos + step], dtype=mx.int32)[None]
            self._model(chunk, cache=slot.cache)
            mx.eval([c.state for c in slot.cache])
            pos += step
            slot.live_tokens.extend(tokens[pos - step : pos])

    def _save_checkpoint(self, slot: _StageCache, token_count: int) -> None:
        if not self._has_arrays_cache or token_count <= 0:
            return
        snap = self._snapshot_conv(slot.cache)
        if not snap:
            return
        # Keep the earliest (system prefix) checkpoint plus the 2 most recent checkpoints.
        slot.checkpoints = [cp for cp in slot.checkpoints if cp[0] < token_count]
        slot.checkpoints.append((token_count, snap))
        if len(slot.checkpoints) > 3:
            slot.checkpoints = [slot.checkpoints[0], *slot.checkpoints[-2:]]

    def _sample_next(
        self,
        logits: Any,
        *,
        greedy: bool,
        recent_ids: list[int],
        inv_temp: Any,
        log_min_p: Any,
        rep_pen: Any,
    ) -> Any:
        mx = self._mx
        if greedy or self._temperature <= 0.0:
            return mx.argmax(logits, axis=-1)
        # Pack unique recent tokens into a fixed-shape (_REP_WINDOW,) buffer so
        # the compiled Metal sampler never recompiles on dynamic lengths.
        uniq = list(dict.fromkeys(recent_ids))
        n = min(len(uniq), _REP_WINDOW)
        ids_pad = uniq[:n] + [0] * (_REP_WINDOW - n)
        mask_pad = [True] * n + [False] * (_REP_WINDOW - n)
        k_use, self._rng_key = mx.random.split(self._rng_key)
        return self._sample_fn(
            logits,
            mx.array(ids_pad, dtype=mx.int32),
            mx.array([mask_pad], dtype=mx.bool_),
            inv_temp,
            log_min_p,
            rep_pen,
            k_use,
        )

    def _decode(
        self,
        stage: str,
        instr_key: int,
        prompt: list[int],
        stopped: threading.Event,
        *,
        max_tokens: int | None = None,
        allow_tools: bool = False,
        stop_on_non_tool: bool = False,
        tool_start: str = "",
        tool_end: str = "",
    ) -> Generator[_DecodePart, None, None]:
        mx = self._mx
        slot_key = (stage, instr_key)
        detok = self._detokenizer
        detok.reset()
        limit = self._max_tokens if max_tokens is None else max(1, int(max_tokens))
        recent: deque[int] = deque(maxlen=_REP_WINDOW)
        in_tool = False
        tool_tokens = 0
        tail_buf = ""
        inv_temp = mx.array(1.0 / max(self._temperature, 1e-6), dtype=mx.float32)
        log_min_p = mx.array(math.log(max(min(self._min_p, 1.0), 1e-6)), dtype=mx.float32)
        rep_pen = mx.array(max(self._rep_penalty, 1.0), dtype=mx.float32)

        with mx.stream(self._stream):
            slot, shared = self._prepare_stage_cache(slot_key, prompt)
            # Chunk ultra-long uncached prefixes (>2048 tokens), then fuse the final prefill chunk
            # directly with token-0 selection to eliminate an extra GPU pass and sync stall.
            if len(prompt) - shared > _PREFILL_STEP_SIZE:
                chunk_end = len(prompt) - _PREFILL_STEP_SIZE
                self._prefill_range(slot, prompt, shared, chunk_end, stopped)
                shared = chunk_end

            if stopped.is_set() or self._closed.is_set():
                raise asyncio.CancelledError

            # Use greedy argmax on token 0 when tools are enabled so tool-call
            # initiation stays deterministic; spoken tokens use compiled GPU min-p sampling.
            t_gen0 = time.perf_counter()
            tail = mx.array(prompt[shared:], dtype=mx.int32)[None]
            logits = self._model(tail, cache=slot.cache)[:, -1, :]
            y = self._sample_next(
                logits,
                greedy=allow_tools or stop_on_non_tool,
                recent_ids=[],
                inv_temp=inv_temp,
                log_min_p=log_min_p,
                rep_pen=rep_pen,
            )
            mx.async_eval(y)
            slot.live_tokens.extend(prompt[shared:])
            self._save_checkpoint(slot, len(prompt))

            if stop_on_non_tool and tool_start:
                # Fast 1-token tool-reject gate for LFM: inspect token 0 BEFORE queueing
                # token 1 so casual queries exit in ~15 ms and run clean schema-free speech.
                tok_id = int(y.item())
                if tok_id in self._eos_ids:
                    mx.synchronize(self._stream)
                    detok.finalize()
                    yield _DecodePart(detok.last_segment, 1, 0.0, finish_reason="stop")
                    return
                detok.add_token(tok_id)
                seg = detok.last_segment
                stripped = seg.lstrip()
                if (
                    tok_id not in self._tool_start_ids
                    and stripped
                    and not tool_start.startswith(stripped)
                    and not stripped.startswith(tool_start)
                ):
                    mx.synchronize(self._stream)
                    elapsed = max(time.perf_counter() - t_gen0, 1e-6)
                    yield _DecodePart(seg, 1, 1.0 / elapsed, finish_reason=None)
                    return
                in_tool = True
                tool_tokens = 1
                next_logits = self._model(y[None], cache=slot.cache)[:, -1, :]
                next_y = mx.argmax(next_logits, axis=-1)
                mx.async_eval(next_y)
                slot.live_tokens.append(tok_id)
                t_decode_start = time.perf_counter()
                yield _DecodePart(seg, 1, 0.0, finish_reason=None)
                y = next_y
                gen_count = 1
            else:
                gen_count = 0
                t_decode_start = 0.0

            # Double-buffered async-pipelined decode loop (2 steps in flight:
            # GPU executes step k+1 while CPU reads token k, detokenizes, and streams text).
            try:
                while True:
                    if stopped.is_set() or self._closed.is_set():
                        raise asyncio.CancelledError

                    next_logits = self._model(y[None], cache=slot.cache)[:, -1, :]
                    next_y = self._sample_next(
                        next_logits,
                        greedy=in_tool or (allow_tools and gen_count == 0),
                        recent_ids=list(recent),
                        inv_temp=inv_temp,
                        log_min_p=log_min_p,
                        rep_pen=rep_pen,
                    )
                    mx.async_eval(next_y)

                    tok_id = int(y.item())
                    # next_y already fed tok_id (including EOS) into slot.cache!
                    slot.live_tokens.append(tok_id)
                    if gen_count == 0:
                        t_decode_start = time.perf_counter()

                    if tok_id in self._eos_ids:
                        detok.finalize()
                        elapsed = max(time.perf_counter() - t_decode_start, 1e-6)
                        tps = gen_count / elapsed if gen_count > 0 else 0.0
                        yield _DecodePart(detok.last_segment, gen_count + 1, tps, finish_reason="stop")
                        return

                    detok.add_token(tok_id)
                    seg = detok.last_segment
                    gen_count += 1

                    tool_just_closed = False
                    if allow_tools:
                        if tok_id in self._tool_start_ids:
                            in_tool = True
                        elif in_tool and tok_id in self._tool_end_ids:
                            in_tool = False
                            tool_just_closed = True
                            tail_buf = ""
                        elif tool_start or tool_end:
                            tail_buf = (tail_buf + seg)[-48:]
                            low = tail_buf.lower()
                            if not in_tool and tool_start and tool_start in low:
                                in_tool = True
                            elif in_tool and tool_end and tool_end in low:
                                in_tool = False
                                tool_just_closed = True
                                tail_buf = ""
                    if in_tool:
                        tool_tokens += 1
                    else:
                        recent.append(tok_id)

                    elapsed = max(time.perf_counter() - t_decode_start, 1e-6)
                    tps = (gen_count - 1) / elapsed if gen_count > 1 else 0.0
                    # Liquid packs all parallel tool calls into one [...] block; stop right
                    # after <|tool_call_end|> to avoid redundant post-call filler text.
                    if tool_just_closed and self._family == "lfm":
                        detok.finalize()
                        yield _DecodePart(seg + detok.last_segment, gen_count, tps, finish_reason="stop")
                        return
                    hit_limit = gen_count >= limit or (in_tool and tool_tokens >= self._max_tool_tokens)
                    if hit_limit:
                        detok.finalize()
                        yield _DecodePart(seg + detok.last_segment, gen_count, tps, finish_reason="length")
                        return

                    yield _DecodePart(seg, gen_count, tps, finish_reason=None)
                    y = next_y
            finally:
                mx.synchronize(self._stream)

    def _prompt(
        self, instructions: str, history: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> list[int]:
        if self._compiled_template is not None and self._rust_tokenizer is not None:
            rendered = self._compiled_template.render(
                messages=[{"role": "system", "content": instructions}, *history],
                tools=tools,
                bos_token=self._bos,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return self._rust_tokenizer.encode(rendered, add_special_tokens=False).ids
        return self._tokenizer.apply_chat_template(
            [{"role": "system", "content": instructions}, *history],
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )

    def _system_prefix_tokens(self, instructions: str, tools: list[dict[str, Any]] | None = None) -> list[int]:
        if self._compiled_template is not None and self._rust_tokenizer is not None:
            rendered = self._compiled_template.render(
                messages=[{"role": "system", "content": instructions}],
                tools=tools,
                bos_token=self._bos,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            return self._rust_tokenizer.encode(rendered, add_special_tokens=False).ids
        return self._tokenizer.apply_chat_template(
            [{"role": "system", "content": instructions}],
            tools=tools,
            add_generation_prompt=False,
            enable_thinking=False,
            tokenize=True,
        )

    async def prewarm(
        self,
        *,
        instructions: str,
        tools: list[ToolDefinition],
        tool_instructions: str | None = None,
    ) -> None:
        """Asynchronously prefill static system + tool-schema prefixes while idle."""
        if self._closed.is_set() or self._lock.locked():
            return
        self._prewarm_stop.clear()
        stop = self._prewarm_stop

        def _work() -> None:
            with self._mx.stream(self._stream):
                if stop.is_set() or self._closed.is_set():
                    return
                reg = self._get_tools(tools)
                if self._family == "qwen":
                    unified = _compose_system_prompt(instructions, tool_instructions, bool(tools))
                    if unified or tools:
                        prefix_toks = self._system_prefix_tokens(unified, reg.definitions if tools else None)
                        if len(prefix_toks) > 1:
                            slot, shared = self._prepare_stage_cache(("unified", 0), prefix_toks + [0])
                            if len(prefix_toks) > shared:
                                self._prefill_range(slot, prefix_toks, shared, len(prefix_toks), stop)
                                self._save_checkpoint(slot, len(prefix_toks))
                else:
                    if instructions:
                        sp_toks = self._system_prefix_tokens(instructions)
                        if len(sp_toks) > 1:
                            slot, shared = self._prepare_stage_cache(("speech", hash(instructions)), sp_toks + [0])
                            if len(sp_toks) > shared:
                                self._prefill_range(slot, sp_toks, shared, len(sp_toks), stop)
                                self._save_checkpoint(slot, len(sp_toks))
                    if tools and not stop.is_set() and not self._closed.is_set():
                        tp_toks = self._system_prefix_tokens(tool_instructions or "", reg.definitions)
                        if len(tp_toks) > 1:
                            slot, shared = self._prepare_stage_cache(("tools", 0), tp_toks + [0])
                            if len(tp_toks) > shared:
                                self._prefill_range(slot, tp_toks, shared, len(tp_toks), stop)
                                self._save_checkpoint(slot, len(tp_toks))
                self._mx.synchronize(self._stream)

        async with self._lock:
            if stop.is_set() or self._closed.is_set():
                return
            try:
                await asyncio.get_running_loop().run_in_executor(self._pool, _work)
            except asyncio.CancelledError:
                pass

    def _select_tools_lfm(
        self, prompt: list[int], registry: _Tools, stopped: threading.Event
    ) -> tuple[list[BrainToolCall], int, float]:
        """Fast 1-token tool gate for LFM so speech never runs with tool schemas in context."""
        prefix = ""
        reply = _Reply(registry)
        part = None
        with closing(
            self._decode(
                "tools",
                0,
                prompt,
                stopped,
                max_tokens=self._max_tool_tokens,
                allow_tools=True,
                stop_on_non_tool=True,
                tool_start=registry.start,
                tool_end=registry.end,
            )
        ) as stream:
            for part in stream:
                if stopped.is_set() or self._closed.is_set():
                    raise asyncio.CancelledError
                if not reply.calls and reply.payload is None:
                    prefix = (prefix + part.text).lstrip()
                    if registry.start.startswith(prefix) and prefix != registry.start:
                        continue
                    if not prefix.startswith(registry.start):
                        return [], part.generation_tokens, part.generation_tps
                    fragment = prefix
                else:
                    fragment = part.text
                for _ in reply.feed(fragment):
                    pass
        if part is None:
            raise RuntimeError("The local model stopped before selecting a tool.")
        calls = [event for event in reply.finish(part.finish_reason) if isinstance(event, BrainToolCall)]
        return calls, part.generation_tokens, part.generation_tps

    def _run_pass(
        self,
        stage: str,
        instr_key: int,
        prompt: list[int],
        registry: _Tools,
        stopped: threading.Event,
        *,
        allow_tools: bool,
    ) -> Iterator[BrainEvent]:
        reply = _Reply(registry)
        part = None
        with closing(
            self._decode(
                stage,
                instr_key,
                prompt,
                stopped,
                max_tokens=self._max_tokens,
                allow_tools=allow_tools,
                tool_start=registry.start if allow_tools else "",
                tool_end=registry.end if allow_tools else "",
            )
        ) as stream:
            for part in stream:
                if stopped.is_set() or self._closed.is_set():
                    return
                yield from reply.feed(part.text)
            if part is None or part.finish_reason not in ("length", "stop"):
                raise RuntimeError("The local model stopped before completing the response.")
            yield from reply.finish(part.finish_reason)
        yield BrainUsage(len(prompt), part.generation_tokens, part.generation_tps)

    def _generate(
        self,
        messages: list[dict[str, Any]],
        instructions: str,
        tools: list[ToolDefinition],
        stopped: threading.Event,
        tool_instructions: str | None,
    ) -> Iterator[BrainEvent]:
        registry = self._get_tools(tools)
        history = [registry.history(m) for m in messages]
        has_tools = bool(tools)

        if stopped.is_set() or self._closed.is_set():
            return

        # Qwen3 (4B/30B) handles single-pass unified speech + tools cleanly on one KV cache.
        if self._family == "qwen":
            unified = _compose_system_prompt(instructions, tool_instructions, has_tools)
            prompt = self._prompt(unified, history, registry.definitions if has_tools else None)
            emitted_speech = False
            try:
                for ev in self._run_pass("unified", 0, prompt, registry, stopped, allow_tools=has_tools):
                    if isinstance(ev, BrainTextDelta):
                        emitted_speech = True
                    yield ev
                return
            except _MissingInput:
                if not emitted_speech:
                    yield BrainTextDelta("Could you give me the missing details?")
                return
            except _InvalidCall:
                if emitted_speech:
                    return
                if not has_tools or not registry.previous:
                    yield BrainTextDelta("I couldn't use that tool. Could you rephrase your request?")
                    return
            if stopped.is_set() or self._closed.is_set():
                return
            fallback_prompt = self._prompt(instructions, history)
            try:
                yield from self._run_pass(
                    "speech", hash(instructions), fallback_prompt, self._empty_tools, stopped, allow_tools=False
                )
            except (_MissingInput, _InvalidCall):
                yield BrainTextDelta("Could you say that another way?")
            return

        # LFM2.5 (350M/1.2B/24B): isolate tool schemas in a fast 1-token tool gate so
        # casual and creative speech runs on a clean schema-free prompt without tool refusals.
        selection_input = selection_output = 0
        if has_tools:
            gate_prompt = self._prompt(tool_instructions or "", history, registry.definitions)
            selection_input = len(gate_prompt)
            try:
                calls, selection_output, tps = self._select_tools_lfm(gate_prompt, registry, stopped)
            except _MissingInput:
                yield BrainTextDelta("Could you give me the missing details?")
                return
            except _InvalidCall:
                if not registry.previous:
                    yield BrainTextDelta("I couldn't use that tool. Could you rephrase your request?")
                    return
                calls = []
            if calls:
                yield from calls
                yield BrainUsage(selection_input, selection_output, tps)
                return

        if stopped.is_set() or self._closed.is_set():
            return
        speech_prompt = self._prompt(instructions, history)
        try:
            for ev in self._run_pass(
                "speech", hash(instructions), speech_prompt, self._empty_tools, stopped, allow_tools=False
            ):
                if isinstance(ev, BrainUsage):
                    yield BrainUsage(
                        selection_input + ev.input_tokens,
                        selection_output + ev.output_tokens,
                        ev.generation_tps,
                    )
                else:
                    yield ev
        except _MissingInput:
            yield BrainTextDelta("Could you give me the missing details?")
        except _InvalidCall:
            yield BrainTextDelta("I couldn't use that tool. Could you rephrase your request?")

    async def stream_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        instructions: str,
        tools: list[ToolDefinition],
        tool_instructions: str | None = None,
    ) -> AsyncIterator[BrainEvent]:
        loop = asyncio.get_running_loop()
        stopped = threading.Event()
        events: asyncio.Queue[BrainEvent | None] = asyncio.Queue()

        def run() -> None:
            try:
                for event in self._generate(messages, instructions, tools, stopped, tool_instructions):
                    loop.call_soon_threadsafe(events.put_nowait, event)
            except asyncio.CancelledError:
                if not (stopped.is_set() or self._closed.is_set()):
                    raise
            finally:
                loop.call_soon_threadsafe(events.put_nowait, None)

        # Immediately abort any idle prewarm so live user turns never wait behind it.
        self._prewarm_stop.set()
        async with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Local chat has been closed.")
            worker = loop.run_in_executor(self._pool, run)
            try:
                while (event := await events.get()) is not None:
                    yield event
            finally:
                stopped.set()
                await worker
