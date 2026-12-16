"""Private loopback API for the Caramelize macOS app."""

from __future__ import annotations

import re
from collections.abc import Callable
from secrets import compare_digest

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from caramel_live.audio.apple_speech import AppleSpeechSTT
from caramel_live.brain.base import ReasoningBackend
from caramel_live.protocols.openai_realtime_ws import parse_realtime_tools, run_openai_realtime_ws
from caramel_live.session.events import SessionConfig
from caramel_live.session.runtime import EventCallback, LiveVoiceSession, TTSSchedulerProtocol
from caramel_live.tts.tokenizer import SAMPLE_RATE

_LOOPBACK_ORIGIN = re.compile(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?")


def _desktop_speech_check() -> Callable[[np.ndarray], bool]:
    # Screen obvious noise before Apple Speech checks the words. At 16 kHz,
    # two consecutive 32 ms windows fit even a short "stop" command.
    window = np.hanning(512).astype(np.float32)
    energy_thresh = np.float32((0.005**2) * 512)

    def has_speech(pcm: np.ndarray) -> bool:
        count = pcm.size // window.size
        if count < 2:
            return False
        frames = pcm[: count * window.size].reshape(count, window.size)
        # Fast energy screen before any FFT: skip rfft completely on silent/quiet audio
        # and only transform frames belonging to adjacent energetic pairs.
        energetic = np.einsum("ij,ij->i", frames, frames) > energy_thresh
        pair_mask = energetic[1:] & energetic[:-1]
        if not np.any(pair_mask):
            return False
        active = np.zeros(count, dtype=bool)
        active[:-1] |= pair_mask
        active[1:] |= pair_mask
        idx = np.flatnonzero(active)
        spec = np.fft.rfft(frames[idx] * window, axis=1)
        power = spec.real * spec.real + spec.imag * spec.imag
        total = power.sum(axis=1)
        # A voiced sound has a distinct peak around 90-4000 Hz. Broadband
        # noise lacks one, while a pure tone puts nearly all energy in one
        # peak. Sum adjacent bins to accommodate off-bin frequencies.
        peaks = power[:, :-2] + power[:, 1:-1] + power[:, 2:]
        sub_voiced = (peaks[:, 2:128].max(axis=1) > 0.15 * total) & (peaks.max(axis=1) < 0.97 * total)
        voiced = np.zeros(count, dtype=bool)
        voiced[idx] = sub_voiced
        return bool(np.any(voiced[1:] & voiced[:-1]))

    return has_speech


def _loopback(connection: Request | WebSocket) -> bool:
    return connection.client is not None and connection.client.host in ("127.0.0.1", "::1")


def _authorized(connection: Request | WebSocket, api_key: str) -> bool:
    origin = connection.headers.get("origin")
    if origin and not _LOOPBACK_ORIGIN.fullmatch(origin):
        return False
    parts = connection.headers.get("authorization", "").split()
    return (
        len(parts) == 2
        and parts[0].lower() == "bearer"
        and compare_digest(parts[1].encode(), api_key.encode())
    )


def create_app(
    *,
    tts: TTSSchedulerProtocol,
    stt: AppleSpeechSTT,
    brain: ReasoningBackend,
    api_key: str,
    desktop_instance: str,
    llm_model: str,
) -> Starlette:
    """The Mac launcher loads and owns all three services before serving requests."""
    if not api_key.strip() or not desktop_instance.strip():
        raise ValueError("The private voice service requires a session key and an instance identifier.")
    speech_check = _desktop_speech_check()

    async def healthz(request: Request) -> JSONResponse:
        # Swift verifies the instance before sending its private session key.
        if not _loopback(request):
            return JSONResponse({"detail": "Loopback only"}, status_code=403)
        return JSONResponse(
            {
                "status": "ok",
                "ready": True,
                "runtime": "mac",
                "desktop_instance": desktop_instance,
                "device": "mlx",
                "tts_sample_rate": SAMPLE_RATE,
                "speech_recognition": stt.label,
                "llm_model": llm_model,
            }
        )

    async def prompt_preview(request: Request) -> JSONResponse:
        if not _loopback(request):
            return JSONResponse({"detail": "Loopback only"}, status_code=403)
        if not _authorized(request, api_key):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        # Authenticate before parsing, and never echo private prompt data in errors.
        try:
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("instructions"), str):
                raise ValueError
            tools = parse_realtime_tools(body.get("tools"))
            prompt = brain.render_tool_prompt(body["instructions"], tools)
            prompt.encode("utf-8")
        except (ValueError, RecursionError):
            return JSONResponse({"detail": "Invalid prompt or tool definitions"}, status_code=422)
        return JSONResponse({"prompt": prompt}, headers={"Cache-Control": "no-store"})

    async def realtime(websocket: WebSocket) -> None:
        if not _loopback(websocket) or not _authorized(websocket, api_key):
            await websocket.close(code=4401)
            return

        async def send_trace(response_id: str, delta: str) -> None:
            await websocket.send_json(
                {"type": "caramel.transcript.delta", "response_id": response_id, "delta": delta}
            )

        async def send_speed(response_id: str, tokens_per_second: float) -> None:
            await websocket.send_json(
                {
                    "type": "caramel.generation.speed",
                    "response_id": response_id,
                    "tokens_per_second": round(tokens_per_second, 1),
                }
            )

        def session_factory(config: SessionConfig, emit: EventCallback) -> LiveVoiceSession:
            params = websocket.query_params
            config.playback_captions = params.get("captions") == "1"
            return LiveVoiceSession(
                config=config,
                tts=tts,
                stt=stt,
                brain=brain,
                emit=emit,
                speech_check=speech_check,
                trace_transcript=send_trace if params.get("trace") == "1" else None,
                trace_speed=send_speed if params.get("speed") == "1" else None,
            )

        await run_openai_realtime_ws(websocket, session_factory=session_factory, model=llm_model)

    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/desktop/prompt-preview", prompt_preview, methods=["POST"]),
            WebSocketRoute("/v1/realtime", realtime),
        ]
    )
