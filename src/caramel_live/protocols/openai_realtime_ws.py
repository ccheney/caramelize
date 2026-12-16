"""Private /v1/realtime WebSocket used by the Mac voice assistant."""

from __future__ import annotations

import base64
import binascii
import json
import math
import struct
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from starlette.websockets import WebSocket, WebSocketDisconnect

from caramel_live.audio.resampler import MICROPHONE_RATE, float32_to_pcm16_bytes
from caramel_live.brain.base import ToolDefinition
from caramel_live.session.events import (
    AssistantAudioDeltaEvent,
    AssistantAudioDoneEvent,
    AssistantTranscriptDeltaEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    SessionConfig,
    SessionErrorEvent,
    SessionEvent,
    SpeechStartedEvent,
    ToolCallRequestedEvent,
    UserTranscriptCompletedEvent,
    UserTranscriptDeltaEvent,
)
from caramel_live.session.runtime import LiveVoiceSession
from caramel_live.tts.tokenizer import SAMPLE_RATE, VOICES

Frame = dict[str, Any]
_INPUT_FORMAT = {"type": "audio/pcm", "rate": MICROPHONE_RATE}
_OUTPUT_FORMAT = {"type": "audio/pcm", "rate": SAMPLE_RATE}
_BIN_MIC_AUDIO = 0x01
_BIN_TTS_AUDIO = 0x02


class _InvalidFrame(ValueError):
    """A local validation error safe to display without echoing the payload."""


def parse_realtime_tools(value: Any) -> list[ToolDefinition]:
    """Read only the function declarations shared by session.update and prompt preview."""
    if not isinstance(value, list):
        raise _InvalidFrame("Expected a list of functions.")
    tools = []
    names: set[str] = set()
    for item in value:
        if not isinstance(item, dict) or item.get("type", "function") != "function":
            raise _InvalidFrame("Expected a function definition.")
        name = item.get("name")
        description = item.get("description", "")
        parameters = item.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(name, str) or not name.strip() or name in names:
            raise _InvalidFrame("Function names must be unique and nonempty.")
        if not isinstance(description, str) or not isinstance(parameters, dict):
            raise _InvalidFrame("Invalid function description or parameters.")
        properties = parameters.get("properties", {})
        required = parameters.get("required", [])
        if (
            parameters.get("type", "object") != "object"
            or not isinstance(properties, dict)
            or not all(isinstance(field, dict) for field in properties.values())
            or not isinstance(required, list)
            or not all(isinstance(key, str) for key in required)
        ):
            raise _InvalidFrame("Expected an object schema for the function parameters.")
        names.add(name)
        tools.append(ToolDefinition(name=name, description=description, parameters=parameters))
    return tools


def _object(value: Any) -> Frame:
    if not isinstance(value, dict):
        raise _InvalidFrame("Expected a JSON object.")
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise _InvalidFrame("Expected text.")
    return value


class OpenAIRealtimeProtocolHandler:
    """Bridge the Mac client's ordered Realtime frames and the local session."""

    def __init__(
        self,
        *,
        send_json: Callable[[Frame], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]] | None = None,
    ):
        self._send_json = send_json
        self._send_bytes = send_bytes
        self.session: LiveVoiceSession

    def bind(self, session: LiveVoiceSession) -> None:
        self.session = session

    async def send_session(self, event: str) -> None:
        cfg = self.session.config
        detection = None
        if cfg.turn_detection_mode != "none":
            detection = {
                "type": cfg.turn_detection_mode,
                "silence_duration_ms": cfg.silence_duration_ms,
            }
        await self._send_json(
            {
                "type": event,
                "session": {
                    "id": self.session.session_id,
                    "model": cfg.model,
                    "audio": {
                        "input": {"format": _INPUT_FORMAT, "turn_detection": detection},
                        "output": {"format": _OUTPUT_FORMAT, "voice": cfg.voice},
                    },
                },
            }
        )

    async def send_error(self, code: str, message: str) -> None:
        await self._send_json({"type": "error", "error": {"code": code, "message": message}})

    async def handle_session_event(self, ev: SessionEvent) -> None:
        if isinstance(ev, SpeechStartedEvent):
            await self._send_json(
                {
                    "type": "input_audio_buffer.speech_started",
                    "item_id": ev.item_id,
                    "audio_start_ms": round(ev.audio_start_ms),
                }
            )
        elif isinstance(ev, UserTranscriptDeltaEvent):
            await self._send_json(
                {
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": ev.item_id,
                    "delta": ev.delta,
                }
            )
        elif isinstance(ev, UserTranscriptCompletedEvent):
            await self._send_json(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": ev.item_id,
                    "transcript": ev.transcript,
                }
            )
        elif isinstance(ev, ResponseCreatedEvent):
            await self._send_json(
                {
                    "type": "response.created",
                    "response": {"id": ev.response_id, "status": "in_progress"},
                }
            )
        elif isinstance(ev, AssistantAudioDeltaEvent):
            # VoicePCM plays the native 48 kHz timeline. No output resampling,
            # buffered tail, or offset correction is necessary.
            if not ev.pcm_48k.size:
                return
            pcm_bytes = float32_to_pcm16_bytes(ev.pcm_48k)
            if self._send_bytes is not None:
                meta: Frame = {"response_id": ev.response_id, "item_id": ev.item_id}
                if ev.caption is not None:
                    meta["caramel_caption"] = ev.caption
                header = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                if len(header) <= 0xFFFF:
                    await self._send_bytes(
                        bytes((_BIN_TTS_AUDIO,)) + struct.pack(">H", len(header)) + header + pcm_bytes
                    )
                    return
            await self._send_json(
                {
                    "type": "response.output_audio.delta",
                    "response_id": ev.response_id,
                    "item_id": ev.item_id,
                    "delta": base64.b64encode(pcm_bytes).decode("ascii"),
                    **({"caramel_caption": ev.caption} if ev.caption is not None else {}),
                }
            )
        elif isinstance(ev, AssistantAudioDoneEvent):
            await self._send_json(
                {
                    "type": "response.output_audio.done",
                    "response_id": ev.response_id,
                    "item_id": ev.item_id,
                }
            )
        elif isinstance(ev, AssistantTranscriptDeltaEvent):
            await self._send_json(
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": ev.response_id,
                    "item_id": ev.item_id,
                    "delta": ev.delta,
                    "caramel_word_ms": ev.word_starts_ms or [],
                }
            )
        elif isinstance(ev, ToolCallRequestedEvent):
            await self._send_json(
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": ev.response_id,
                    "item_id": ev.item_id,
                    "call_id": ev.call_id,
                    "name": ev.name,
                    "arguments": ev.arguments_json,
                }
            )
        elif isinstance(ev, ResponseDoneEvent):
            await self._send_json(
                {
                    "type": "response.done",
                    "response": {"id": ev.response_id, "status": ev.status},
                }
            )
        elif isinstance(ev, SessionErrorEvent):
            await self.send_error(ev.code, ev.message)

    async def handle_client_message(self, data: Frame) -> None:
        kind = data.get("type")
        if kind == "session.update":
            self._update_session(_object(data.get("session")))
            await self.send_session("session.updated")
        elif kind == "input_audio_buffer.append":
            try:
                raw = base64.b64decode(_text(data.get("audio")), validate=True)
            except (binascii.Error, ValueError):
                raise _InvalidFrame("Invalid base64 microphone audio.") from None
            if len(raw) % 2:
                raise _InvalidFrame("Expected complete PCM16 samples.")
            await self.session.ingest_audio_bytes(raw)
        elif kind == "input_audio_buffer.commit":
            await self.session.commit_input_audio()
        elif kind == "conversation.item.create":
            self._add_item(_object(data.get("item")))
        elif kind == "conversation.item.truncate":
            heard = data.get("audio_end_ms")
            if not isinstance(heard, (int, float)) or not math.isfinite(heard) or heard < 0:
                raise _InvalidFrame("Expected a nonnegative playback offset.")
            try:
                await self.session.truncate_item(_text(data.get("item_id")), heard)
            except KeyError:
                await self.send_error("item_not_found", "This response is no longer available.")
        elif kind == "response.create":
            override = _object(data.get("response", {})).get("instructions")
            if override is not None:
                override = _text(override)
            await self.session.start_response(instructions_override=override)
        elif kind == "response.cancel":
            await self.session.interrupt()
        else:
            await self.send_error("unsupported_event", "Unknown voice session event.")

    def _update_session(self, data: Frame) -> None:
        audio = _object(data.get("audio", {}))
        microphone = _object(audio.get("input", {}))
        playback = _object(audio.get("output", {}))
        if microphone.get("format", _INPUT_FORMAT) != _INPUT_FORMAT:
            raise _InvalidFrame("Expected 24 kHz PCM16 microphone audio.")
        if playback.get("format", _OUTPUT_FORMAT) != _OUTPUT_FORMAT:
            raise _InvalidFrame("Expected 48 kHz PCM16 playback audio.")
        voice = playback.get("voice")
        if voice is not None and voice not in VOICES:
            raise _InvalidFrame("Unknown Caramel voice.")

        mode: Literal["semantic_vad", "none"] | None = None
        silence_ms = None
        if "turn_detection" in microphone:
            detection = microphone["turn_detection"]
            if detection is None:
                mode = "none"  # Push-to-talk uses an explicit commit.
            else:
                if _object(detection).get("type") != "semantic_vad":
                    raise _InvalidFrame("Unknown turn detection mode.")
                mode = "semantic_vad"
                silence_ms = detection.get("silence_duration_ms")
                if silence_ms is not None and (type(silence_ms) is not int or silence_ms < 0):
                    raise _InvalidFrame("Expected a nonnegative silence duration.")

        self.session.update_config(
            instructions=_text(data["instructions"]) if "instructions" in data else None,
            tool_instructions=(
                _text(data["caramel_tool_instructions"]) if "caramel_tool_instructions" in data else None
            ),
            tools=parse_realtime_tools(data["tools"]) if "tools" in data else None,
            voice=voice,
            turn_detection_mode=mode,
            silence_duration_ms=silence_ms,
        )

    def _add_item(self, item: Frame) -> None:
        # The client explicitly sends response.create after the text or after
        # every result in a batch has arrived, including its new instructions.
        if item.get("type") == "function_call_output":
            self.session.submit_tool_result(
                call_id=_text(item.get("call_id")),
                output=_text(item.get("output")),
            )
            return
        if item.get("type") != "message" or item.get("role") != "user":
            raise _InvalidFrame("Expected a user message or tool result.")
        parts = item.get("content")
        if not isinstance(parts, list) or not parts:
            raise _InvalidFrame("Expected a text message.")
        text = " ".join(_text(_object(part).get("text")) for part in parts).strip()
        if not text:
            raise _InvalidFrame("Expected a nonempty text message.")
        self.session.submit_user_text(text)


    async def handle_binary_message(self, payload: bytes) -> None:
        if not payload or payload[0] != _BIN_MIC_AUDIO:
            raise _InvalidFrame("Unknown binary voice frame.")
        raw = payload[1:]
        if len(raw) % 2:
            raise _InvalidFrame("Expected complete PCM16 samples.")
        if raw:
            await self.session.ingest_audio_bytes(raw)


async def run_openai_realtime_ws(
    websocket: WebSocket,
    *,
    session_factory,
    model: str,
) -> None:
    """Serve one authenticated connection to the Mac voice runtime."""
    await websocket.accept()
    use_binary = websocket.query_params.get("binary") == "1"
    handler = OpenAIRealtimeProtocolHandler(
        send_json=websocket.send_json,
        send_bytes=websocket.send_bytes if use_binary else None,
    )
    session = session_factory(SessionConfig(model=model), handler.handle_session_event)
    handler.bind(session)
    try:
        await handler.send_session("session.created")
        while True:
            try:
                raw_msg = await websocket.receive()
                if raw_msg.get("type") == "websocket.disconnect":
                    break
                if (raw_bytes := raw_msg.get("bytes")) is not None:
                    await handler.handle_binary_message(raw_bytes)
                elif (raw_text := raw_msg.get("text")) is not None:
                    data = json.loads(raw_text)
                    await handler.handle_client_message(_object(data))
            except json.JSONDecodeError:
                await handler.send_error("invalid_json", "Message must be valid JSON.")
            except _InvalidFrame as exc:
                await handler.send_error("invalid_value", str(exc))
            except (ValueError, RecursionError, OverflowError):
                await handler.send_error("invalid_value", "Invalid voice session input.")
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
