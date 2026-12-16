"""Integration tests for loopback security, JSON realtime mode, and binary=1 PCM framing."""

from __future__ import annotations

import asyncio
import base64
import json
import struct

import numpy as np
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from caramel_live.app import create_app
from caramel_live.audio.resampler import MICROPHONE_RATE, float32_to_pcm16_bytes
from caramel_live.brain.base import BrainTextDelta, BrainUsage
from caramel_live.tts.chunk import SynthesizedAudioChunk


class _MockBrain:
    def render_tool_prompt(self, instructions: str, tools) -> str:
        return f"PREVIEW:{instructions}:{len(tools)}"

    async def stream_turn(self, **kwargs):
        yield BrainTextDelta("Hello from Caramelize.")
        yield BrainUsage(10, 5, 360.0)


class _MockSTT:
    label = "Apple Speech (Test)"

    async def transcribe(self, pcm_16k: np.ndarray, *, language: str = "en") -> str:
        return "Hi there"


class _MockTTS:
    def submit(self, text, *, voice, style, turn_epoch, clause_index, vocoder_state):
        q: asyncio.Queue[SynthesizedAudioChunk | None] = asyncio.Queue()
        # Deterministic sine pattern so we can verify exact PCM round-trip across binary & JSON!
        pcm = (np.sin(np.linspace(0, 6.28, 7680, dtype=np.float32)) * 0.5).astype(np.float32)
        q.put_nowait(
            SynthesizedAudioChunk(
                request_id="req_1",
                turn_epoch=turn_epoch,
                clause_index=clause_index,
                patch_index=0,
                text=text,
                pcm_48k=pcm,
                duration_ms=160.0,
                is_final_patch=True,
            )
        )
        q.put_nowait(None)
        return "req_1", q

    def cancel(self, request_id: str) -> None:
        return None


def _make_client() -> tuple[TestClient, str]:
    api_key = "test-secret-key-123"
    app = create_app(
        tts=_MockTTS(),
        stt=_MockSTT(),  # type: ignore[arg-type]
        brain=_MockBrain(),  # type: ignore[arg-type]
        api_key=api_key,
        desktop_instance="inst-test",
        llm_model="lfm-1b",
    )
    return TestClient(app, client=("127.0.0.1", 50000)), api_key


def test_http_healthz_and_prompt_preview_security() -> None:
    client, key = _make_client()

    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["desktop_instance"] == "inst-test"

    # Unauthorized prompt preview rejected
    assert client.post("/desktop/prompt-preview", json={"instructions": "hi", "tools": []}).status_code == 401
    # Cross-origin rejected even with valid key
    assert (
        client.post(
            "/desktop/prompt-preview",
            headers={"Authorization": f"Bearer {key}", "Origin": "https://evil.example"},
            json={"instructions": "hi", "tools": []},
        ).status_code
        == 401
    )
    # Valid loopback authorized call succeeds
    ok = client.post(
        "/desktop/prompt-preview",
        headers={"Authorization": f"Bearer {key}"},
        json={"instructions": "Speak clearly.", "tools": []},
    )
    assert ok.status_code == 200
    assert ok.json()["prompt"] == "PREVIEW:Speak clearly.:0"


def test_ws_rejects_unauthorized_connection() -> None:
    client, _ = _make_client()
    try:
        with client.websocket_connect("/v1/realtime"):
            assert False, "Expected unauthorized websocket close"
    except WebSocketDisconnect as exc:
        assert exc.code == 4401


def test_ws_json_mode_compatibility() -> None:
    client, key = _make_client()
    with client.websocket_connect("/v1/realtime?captions=1", headers={"Authorization": f"Bearer {key}"}) as ws:
        created = ws.receive_json()
        assert created["type"] == "session.created"

        ws.send_json(
            {
                "type": "session.update",
                "session": {"audio": {"input": {"turn_detection": None}}},
            }
        )
        assert ws.receive_json()["type"] == "session.updated"

        mic_pcm = float32_to_pcm16_bytes(np.ones(MICROPHONE_RATE // 10, dtype=np.float32) * 0.05)
        ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(mic_pcm).decode("ascii")})
        ws.send_json({"type": "input_audio_buffer.commit"})

        seen_types = []
        audio_b64 = None
        for _ in range(12):
            msg = ws.receive_json()
            seen_types.append(msg["type"])
            if msg["type"] == "response.output_audio.delta":
                audio_b64 = msg["delta"]
                assert msg["caramel_caption"] == "Hello from Caramelize."
            if msg["type"] == "response.done":
                break
        assert "conversation.item.input_audio_transcription.completed" in seen_types
        assert "response.output_audio.delta" in seen_types
        assert audio_b64 is not None and len(base64.b64decode(audio_b64)) == 7680 * 2


def test_ws_binary_framing_round_trip() -> None:
    client, key = _make_client()
    with client.websocket_connect(
        "/v1/realtime?binary=1&captions=1",
        headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        assert ws.receive_json()["type"] == "session.created"

        ws.send_json(
            {
                "type": "session.update",
                "session": {"audio": {"input": {"turn_detection": None}}},
            }
        )
        assert ws.receive_json()["type"] == "session.updated"

        # Send binary [0x01][PCM16 24kHz] mic frame without Base64!
        mic_pcm = float32_to_pcm16_bytes(np.ones(MICROPHONE_RATE // 10, dtype=np.float32) * 0.05)
        ws.send_bytes(b"\x01" + mic_pcm)
        ws.send_json({"type": "input_audio_buffer.commit"})

        got_binary_tts = False
        got_done = False
        for _ in range(12):
            raw = ws.receive()
            if (payload := raw.get("bytes")) is not None:
                assert payload[0] == 0x02
                (header_len,) = struct.unpack(">H", payload[1:3])
                meta = json.loads(payload[3 : 3 + header_len].decode("utf-8"))
                pcm_bytes = payload[3 + header_len :]
                assert meta["caramel_caption"] == "Hello from Caramelize."
                assert "response_id" in meta and "item_id" in meta
                assert len(pcm_bytes) == 7680 * 2
                got_binary_tts = True
            elif (txt := raw.get("text")) is not None:
                msg = json.loads(txt)
                if msg["type"] == "response.done":
                    got_done = True
                    break
        assert got_binary_tts and got_done
