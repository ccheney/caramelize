"""Settings and events shared by the Mac voice session and its loopback connection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from caramel_live.brain.base import ToolDefinition


@dataclass
class SessionConfig:
    model: str
    instructions: str = ""
    tool_instructions: str | None = None
    voice: str = "caramel-2-female"
    turn_detection_mode: Literal["semantic_vad", "none"] = "semantic_vad"
    silence_duration_ms: int = 500
    tools: list[ToolDefinition] = field(default_factory=list)
    playback_captions: bool = False


@dataclass(frozen=True)
class SpeechStartedEvent:
    item_id: str
    audio_start_ms: float


@dataclass(frozen=True)
class UserTranscriptDeltaEvent:
    item_id: str
    delta: str


@dataclass(frozen=True)
class UserTranscriptCompletedEvent:
    item_id: str
    transcript: str


@dataclass(frozen=True)
class ResponseCreatedEvent:
    response_id: str
    item_id: str


@dataclass(frozen=True)
class AssistantAudioDeltaEvent:
    response_id: str
    item_id: str
    pcm_48k: np.ndarray
    caption: str | None = None


@dataclass(frozen=True)
class AssistantAudioDoneEvent:
    response_id: str
    item_id: str


@dataclass(frozen=True)
class AssistantTranscriptDeltaEvent:
    response_id: str
    item_id: str
    delta: str
    word_starts_ms: list[int] | None = None


@dataclass(frozen=True)
class ToolCallRequestedEvent:
    response_id: str
    item_id: str
    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ResponseDoneEvent:
    response_id: str
    item_id: str
    status: Literal["completed", "cancelled", "failed"]


@dataclass(frozen=True)
class SessionErrorEvent:
    code: str
    message: str


SessionEvent = (
    SpeechStartedEvent
    | UserTranscriptDeltaEvent
    | UserTranscriptCompletedEvent
    | ResponseCreatedEvent
    | AssistantAudioDeltaEvent
    | AssistantAudioDoneEvent
    | AssistantTranscriptDeltaEvent
    | ToolCallRequestedEvent
    | ResponseDoneEvent
    | SessionErrorEvent
)
