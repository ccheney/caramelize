"""Stream upstream Caramel-2 on a single, thread-affine MLX worker."""

from __future__ import annotations

import asyncio
import ctypes
import math
import queue
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from caramel_live.tts.chunk import SynthesizedAudioChunk, VocoderState
from caramel_live.tts.tokenizer import SAMPLE_RATE, SCHEDULES, STYLES, resolve_voice

_STEPS = 16
_SEED = 697
_SCHEDULE = "cosine125_180"
_PATCH_SAMPLES = 7680  # Four frames at 48 kHz, 160 ms.

# Zero-latency streaming voice conditioning matching Cloudy's EQ curve
# (72 Hz 2nd-order Butterworth high-pass + +1 dB @ 2.7 kHz, Q=0.8) and
# -16 LUFS nominal gain with a smooth -1.35 dBFS true-peak soft limiter.
_STREAM_GAIN = 10.0 ** (4.2 / 20.0)
_LIMIT_KNEE = 0.70
_LIMIT_CEILING = 10.0 ** (-1.35 / 20.0)
_LIMIT_SPAN = _LIMIT_CEILING - _LIMIT_KNEE


def _voice_biquad_coeffs(fs: float = float(SAMPLE_RATE)) -> tuple[float, ...]:
    # Section 1: 2nd-order Butterworth high-pass at 72 Hz
    k = math.tan(math.pi * 72.0 / fs)
    inv = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    hp = (inv, -2.0 * inv, inv, 2.0 * (k * k - 1.0) * inv, (1.0 - math.sqrt(2.0) * k + k * k) * inv)
    # Section 2: +1 dB peaking presence EQ at 2.7 kHz (Q = 0.8)
    w = 2.0 * math.pi * 2700.0 / fs
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    a0 = 1.0 + alpha / a
    eq = ((1.0 + alpha * a) / a0, mid / a0, (1.0 - alpha * a) / a0, mid / a0, (1.0 - alpha / a) / a0)
    return (*hp, *eq)


class _StreamingVoiceConditioner:
    """Stateful 2-stage biquad EQ (Accelerate vDSP) + smooth true-peak limiter."""

    def __init__(self) -> None:
        self._coeffs = _voice_biquad_coeffs()
        self._accel: Any = None
        self._setup: Any = None
        self._delays: dict[int, Any] = {}
        try:
            lib = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
            lib.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
            lib.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
            lib.vDSP_biquad.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.c_long,
                ctypes.POINTER(ctypes.c_float), ctypes.c_long,
                ctypes.c_size_t,
            ]
            lib.vDSP_biquad.restype = None
            arr = (ctypes.c_double * 10)(*self._coeffs)
            setup = lib.vDSP_biquad_CreateSetup(arr, 2)
            if setup:
                self._accel = lib
                self._setup = setup
        except OSError:
            self._accel = None
            self._setup = None

    def process(self, pcm: np.ndarray, stream_key: int | None) -> np.ndarray:
        x = np.ascontiguousarray(pcm, dtype=np.float32)
        if not x.size:
            return x
        if self._accel is not None and self._setup is not None:
            if stream_key is None:
                delay = (ctypes.c_float * 6)()
            else:
                delay = self._delays.get(stream_key)
                if delay is None:
                    if len(self._delays) >= 8:
                        self._delays.pop(next(iter(self._delays)))
                    delay = (ctypes.c_float * 6)()
                    self._delays[stream_key] = delay
            y = np.empty_like(x)
            self._accel.vDSP_biquad(
                self._setup,
                delay,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
                x.size,
            )
        else:
            y = x.copy()
        y *= _STREAM_GAIN
        mag = np.abs(y)
        over = mag > _LIMIT_KNEE
        if np.any(over):
            excess = (mag[over] - _LIMIT_KNEE) / _LIMIT_SPAN
            y[over] = np.sign(y[over]) * (_LIMIT_KNEE + _LIMIT_SPAN * np.tanh(excess))
        return y


_CONDITIONER = _StreamingVoiceConditioner()


def _load(weights_dir: Path) -> tuple[Any, Any]:
    # Import and initialize MLX on the same thread that will use the model.
    import mlx.core as mx

    from caramel_live.tts.upstream_mlx import CaramelEngine

    engine = CaramelEngine(weights_dir)
    # Compile the streaming flow, AR step, and 1-patch + 2-patch vocoder paths before advertising readiness.
    # These warmup blocks stay on the worker and never reach the audio queue.
    gen = engine.stream("Hello.")
    next(gen)
    next(gen, None)
    gen.close()
    mx.synchronize(engine._stream)
    return engine, mx


@dataclass
class _Request:
    text: str
    voice: str
    style: str
    steps: int
    schedule: str
    seed: int
    turn_epoch: int
    clause_index: int
    chunk_patches: int
    state: VocoderState | None
    loop: asyncio.AbstractEventLoop
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    output: asyncio.Queue[SynthesizedAudioChunk | None] = field(default_factory=asyncio.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    closed: bool = False

    def deliver(self, chunk: SynthesizedAudioChunk | None) -> None:
        """Called only on the consumer's event loop, including during cancellation."""
        if self.closed:
            return
        if self.cancelled.is_set():
            while not self.output.empty():
                self.output.get_nowait()
            chunk = None
        self.closed = chunk is None
        self.output.put_nowait(chunk)

    def post(self, chunk: SynthesizedAudioChunk | None) -> None:
        try:
            self.loop.call_soon_threadsafe(self.deliver, chunk)
        except RuntimeError:
            # The client event loop has already shut down.
            self.cancelled.set()

    def cancel(self) -> None:
        self.cancelled.set()
        self.post(None)


def _audio(engine: Any, mx: Any, req: _Request, limit: int, spoken_ids: list[int]) -> Iterator[np.ndarray]:
    if (
        req.style == "normal"
        and req.state is None
        and req.chunk_patches == 2
        and req.steps == _STEPS
        and req.seed == _SEED
        and req.schedule == _SCHEDULE
    ):
        yield from engine.stream(req.text, req.voice)
        return

    # Upstream stream() hardcodes normal delivery and resets convolution
    # history. For styled and multi-clause turns use its exact patch pipeline.
    text = req.text
    pass_ids = spoken_ids if req.style == "normal" else None
    if req.style != "normal" and text[:1].islower():
        text = " " + text
    state = req.state if req.state is not None else {}
    pending = []
    emitted_chunks = 0
    patches = engine._patches(
        text, req.voice, req.seed, req.steps, req.style, req.schedule,
        max_patches=limit, spoken_ids=pass_ids,
    )
    for i, patch in enumerate(patches, 1):
        if req.cancelled.is_set():
            return
        pending.append(patch)
        if req.chunk_patches == 2:
            target = 1 if emitted_chunks == 0 else (2 if emitted_chunks == 1 else 4)
        else:
            target = 1 if emitted_chunks == 0 else req.chunk_patches
        if len(pending) == target or i == limit:
            lat = pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
            yield engine.decode_vocoder(lat, state)
            pending.clear()
            emitted_chunks += 1
        if i == limit or req.cancelled.is_set():
            return
    if pending and not req.cancelled.is_set():
        lat = pending[0] if len(pending) == 1 else mx.concatenate(pending, axis=1)
        yield engine.decode_vocoder(lat, state)


class MLXTTSScheduler:
    def __init__(self, weights_dir: Path):
        self._weights_dir = weights_dir
        self._inbound: queue.SimpleQueue[_Request | None] = queue.SimpleQueue()
        self._pending: dict[str, _Request] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ready: Future[None] = Future()
        self._closed = False
        self.total_patches_generated = 0
        self.active_slot_count = 0
        self.last_tick_ms = 0.0

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("The speech scheduler has stopped.")
            if self._thread is None:
                self._thread = threading.Thread(target=self._worker, name="caramel-mlx-tts", daemon=True)
                self._thread.start()
        self._ready.result()

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for req in self._pending.values():
                req.cancel()
            self._inbound.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def submit(
        self,
        text: str,
        *,
        voice: str = "caramel-2-female",
        style: str = "normal",
        steps: int | None = None,
        schedule: str | None = None,
        seed: int = _SEED,
        turn_epoch: int = 0,
        clause_index: int = 0,
        chunk_patches: int = 2,
        vocoder_state: VocoderState | None = None,
    ) -> tuple[str, asyncio.Queue[SynthesizedAudioChunk | None]]:
        steps = _STEPS if steps is None else steps
        schedule = _SCHEDULE if schedule is None else schedule
        if not text.strip() or style not in STYLES or schedule not in SCHEDULES or steps < 2:
            raise ValueError("Invalid Caramel speech request.")
        req = _Request(
            text,
            resolve_voice(voice),
            style,
            steps,
            schedule,
            seed,
            turn_epoch,
            clause_index,
            max(1, chunk_patches),
            vocoder_state,
            asyncio.get_running_loop(),
        )
        with self._lock:
            if self._closed or not self._ready.done() or self._ready.exception() is not None:
                raise RuntimeError("The speech scheduler is not running.")
            self._pending[req.id] = req
            self._inbound.put(req)
        return req.id, req.output

    def cancel(self, request_id: str) -> None:
        with self._lock:
            if req := self._pending.get(request_id):
                req.cancel()

    def _worker(self) -> None:
        try:
            engine, mx = _load(self._weights_dir)
        except Exception as exc:
            self._ready.set_exception(exc)
            return
        self._ready.set_result(None)
        while (req := self._inbound.get()) is not None:
            try:
                if not req.cancelled.is_set():
                    self.active_slot_count = 1
                    self._render(engine, mx, req)
            except Exception as exc:
                req.post(
                    SynthesizedAudioChunk(
                        request_id=req.id,
                        turn_epoch=req.turn_epoch,
                        clause_index=req.clause_index,
                        patch_index=0,
                        text=req.text,
                        pcm_48k=np.empty(0, np.float32),
                        duration_ms=0,
                        is_final_patch=True,
                        failed=f"Local speech synthesis failed ({type(exc).__name__}).",
                    )
                )
            finally:
                self.active_slot_count = 0
                req.post(None)
                with self._lock:
                    self._pending.pop(req.id, None)

    def _render(self, engine: Any, mx: Any, req: _Request) -> None:
        # Count spoken tokens only. Descriptive style prefixes can otherwise
        # grant a two-word fragment over twenty seconds of acoustic decoding.
        spoken_ids = engine.tokenizer.encode(req.text)
        limit = min(4096, 4 * (len(spoken_ids) - 1) + 8)
        count = 0
        start = time.perf_counter()
        stream_key = id(req.state) if req.state is not None else id(req)
        for samples in _audio(engine, mx, req, limit, spoken_ids):
            if req.cancelled.is_set():
                return
            pcm = _CONDITIONER.process(np.asarray(samples, dtype=np.float32), stream_key)
            if pcm.ndim != 1 or not len(pcm) or len(pcm) % _PATCH_SAMPLES or not np.isfinite(pcm).all():
                raise ValueError("Invalid waveform")
            patches = len(pcm) // _PATCH_SAMPLES
            if req.chunk_patches == 2:
                target = 1 if count == 0 else (2 if count == 1 else 4)
            else:
                target = 1 if count == 0 else req.chunk_patches
            count += patches
            now = time.perf_counter()
            self.last_tick_ms = (now - start) * 1000 / patches
            self.total_patches_generated += patches
            start = now
            # Upstream gives no stop flag for a full final block. None is
            # authoritative EOS; never hold audio waiting for a later block.
            req.post(
                SynthesizedAudioChunk(
                    request_id=req.id,
                    turn_epoch=req.turn_epoch,
                    clause_index=req.clause_index,
                    patch_index=count - 1,
                    text=req.text,
                    pcm_48k=pcm,
                    duration_ms=len(pcm) * 1000 / SAMPLE_RATE,
                    is_final_patch=patches < target or count >= limit,
                )
            )
            if count >= limit or req.cancelled.is_set():
                break
        if req.cancelled.is_set():
            return
        if not count:
            raise RuntimeError("Empty speech")
