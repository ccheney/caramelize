"""Tests for queued same-style clause coalescing, barge-in truncation, and live streaming STT."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from caramel_live.audio.resampler import MICROPHONE_RATE, float32_to_pcm16_bytes
from caramel_live.brain.base import BrainTextDelta
from caramel_live.session.events import (
    AssistantAudioDeltaEvent,
    AssistantTranscriptDeltaEvent,
    ResponseDoneEvent,
    SessionConfig,
    UserTranscriptCompletedEvent,
    UserTranscriptDeltaEvent,
)
from caramel_live.session.runtime import LiveVoiceSession
from caramel_live.tts.chunk import SynthesizedAudioChunk


class _FakeBrain:
    def __init__(self, deltas: list[str]):
        self.deltas = deltas

    async def stream_turn(self, **kwargs):
        for delta in self.deltas:
            yield BrainTextDelta(text=delta)
            await asyncio.sleep(0)


class _FakeStreamSession:
    def __init__(self, partials: list[str], final: str, on_partial):
        self._partials = list(partials)
        self._final = final
        self._on_partial = on_partial
        self._partial = ""
        self.pushed_samples = 0
        self.cancelled = False
        self.finished = False

    @property
    def partial(self) -> str:
        return self._partial

    async def push_audio(self, pcm_16k: np.ndarray) -> None:
        self.pushed_samples += pcm_16k.size
        if self._partials:
            self._partial = self._partials.pop(0)
            if self._on_partial:
                self._on_partial(self._partial)

    async def finish(self) -> str:
        self.finished = True
        return self._final

    async def cancel(self) -> None:
        self.cancelled = True


class _FakeStreamingSTT:
    def __init__(self, partials: list[str], final: str):
        self.partials = partials
        self.final = final
        self.sessions: list[_FakeStreamSession] = []
        self.batch_calls = 0

    async def open_stream(self, *, on_partial=None, language: str = "en"):
        sess = _FakeStreamSession(self.partials, self.final, on_partial)
        self.sessions.append(sess)
        return sess

    async def transcribe(self, pcm_16k: np.ndarray, *, language: str = "en") -> str:
        self.batch_calls += 1
        return self.final


class _FakeTTS:
    def __init__(self, *, delay_per_chunk: float = 0.02, chunks_per_call: int = 2):
        self.calls: list[tuple[int, str, str]] = []
        self.cancelled: list[str] = []
        self.delay_per_chunk = delay_per_chunk
        self.chunks_per_call = chunks_per_call

    def submit(self, text, *, voice, style, turn_epoch, clause_index, vocoder_state):
        req_id = f"req_{len(self.calls)}"
        self.calls.append((clause_index, style, text))
        q: asyncio.Queue[SynthesizedAudioChunk | None] = asyncio.Queue()

        async def _produce() -> None:
            for p in range(self.chunks_per_call):
                await asyncio.sleep(self.delay_per_chunk)
                if req_id in self.cancelled:
                    q.put_nowait(None)
                    return
                pcm = np.zeros(7680 * 4, dtype=np.float32)  # 640 ms @ 48 kHz
                q.put_nowait(
                    SynthesizedAudioChunk(
                        request_id=req_id,
                        turn_epoch=turn_epoch,
                        clause_index=clause_index,
                        patch_index=p,
                        text=text,
                        pcm_48k=pcm,
                        duration_ms=640.0,
                        is_final_patch=(p == self.chunks_per_call - 1),
                    )
                )
            q.put_nowait(None)

        asyncio.create_task(_produce())
        return req_id, q

    def cancel(self, request_id: str) -> None:
        self.cancelled.append(request_id)


def _voiced_24k_pcm16(seconds: float, amplitude: float = 0.09) -> bytes:
    n = int(MICROPHONE_RATE * seconds)
    t = np.arange(n, dtype=np.float32) / MICROPHONE_RATE
    sig = (
        0.5 * np.sin(2 * np.pi * 160.0 * t)
        + 0.4 * np.sin(2 * np.pi * 520.0 * t)
        + 0.3 * np.sin(2 * np.pi * 1300.0 * t)
    )
    rms = float(np.sqrt(np.mean(sig * sig))) + 1e-8
    return float32_to_pcm16_bytes((sig * (amplitude / rms)).astype(np.float32))


def test_coalescing_preserves_fast_clause0_style_splits_and_captions() -> None:
    async def _run() -> None:
        deltas = [
            "Clause zero starts immediately right here. ",
            "Sentence one sits in the queue while clause zero plays aloud. ",
            "Sentence two shares the exact same normal tone so it merges smoothly. ",
            "Sentence three also shares the normal tone and fits within fifty five words easily. ",
            "[excited] Now we switch to an excited style right away! ",
            "And this second excited sentence merges right into the excited batch too! ",
            "[normal] Back to normal with a very long paragraph that intentionally pushes past fifty five words so we verify the word cap splits cleanly into two separate coalesced batches. ",
            "Here is another long sentence adding twenty more words to guarantee we exceed the fifty five word coalescing window cleanly without losing a single sentence. ",
            "And one final trailing sentence at the very end to confirm the end sentinel is never dropped.",
        ]
        tts = _FakeTTS(delay_per_chunk=0.02, chunks_per_call=2)
        events = []

        async def _emit(ev) -> None:
            events.append(ev)

        sess = LiveVoiceSession(
            config=SessionConfig(model="lfm-1b", playback_captions=True),
            tts=tts,
            stt=_FakeStreamingSTT([], ""),
            brain=_FakeBrain(deltas),
            emit=_emit,
            speech_check=lambda _: True,
        )
        sess.submit_user_text("Go.")
        await sess.start_response()
        assert sess._active_task is not None
        await sess._active_task

        assert tts.calls[0] == (0, "normal", "Clause zero starts immediately right here.")
        assert tts.calls[1][1] == "normal"
        assert "Sentence one" in tts.calls[1][2] and "Sentence three" in tts.calls[1][2]
        assert tts.calls[2][1] == "excited"
        assert "Now we switch" in tts.calls[2][2] and "second excited" in tts.calls[2][2]
        assert "sentinel is never dropped" in " ".join(t for _, _, t in tts.calls)
        for _, _, txt in tts.calls[1:]:
            assert len(txt.split()) <= 55 and len(txt) <= 400

        t_evs = [e for e in events if isinstance(e, AssistantTranscriptDeltaEvent)]
        captions = [e.caption for e in events if isinstance(e, AssistantAudioDeltaEvent) and e.caption is not None]
        assert len(t_evs) == len(tts.calls) == len(captions)
        for tev, cap in zip(t_evs, captions, strict=True):
            assert tev.delta == cap
            assert tev.word_starts_ms is not None
            assert len(tev.word_starts_ms) == len(tev.delta.split())
            assert tev.word_starts_ms == sorted(tev.word_starts_ms)
        await sess.close()

    asyncio.run(_run())


def test_barge_in_mid_coalesced_clause_preserves_heard_prefix() -> None:
    async def _run() -> None:
        deltas = [
            "Clause zero starts immediately right here. ",
            "Sentence one sits in the queue while clause zero plays aloud. ",
            "Sentence two shares the exact same normal tone so it merges smoothly. ",
            "Sentence three should be trimmed away when interrupted early.",
        ]
        tts = _FakeTTS(delay_per_chunk=0.04, chunks_per_call=10)
        sess = LiveVoiceSession(
            config=SessionConfig(model="lfm-1b", playback_captions=True),
            tts=tts,
            stt=_FakeStreamingSTT([], ""),
            brain=_FakeBrain(deltas),
            emit=lambda _: asyncio.sleep(0),
            speech_check=lambda _: True,
        )
        sess.submit_user_text("Start.")
        await sess.start_response()
        # Clause 0 = 10*0.04 = 0.40s (6400 ms audio); wait 0.52s so coalesced Clause 1 is mid-synthesis
        await asyncio.sleep(0.52)
        assert len(tts.calls) == 2
        await sess.interrupt(explicit_audio_end_ms=7600.0)
        asst = sess.ledger.to_chat_messages(exclude="")[-1]["content"]
        assert "Clause zero" in asst
        assert "Sentence one" in asst
        assert "trimmed away" not in asst
        assert asst.endswith("[interrupted]")
        await sess.close()

    asyncio.run(_run())


def test_streaming_stt_emits_live_deltas_and_commits_without_batch_pass() -> None:
    async def _run() -> None:
        stt = _FakeStreamingSTT(
            partials=["Hello", "Hello there."],
            final="Hello there.",
        )
        tts = _FakeTTS(delay_per_chunk=0.01, chunks_per_call=1)
        events = []

        async def _emit(ev) -> None:
            events.append(ev)

        sess = LiveVoiceSession(
            config=SessionConfig(model="lfm-1b", turn_detection_mode="semantic_vad", silence_duration_ms=500),
            tts=tts,
            stt=stt,
            brain=_FakeBrain(["Hi! Good to hear you."]),
            emit=_emit,
            speech_check=lambda _: True,
        )

        # Feed 400 ms of speech in 100 ms packets, then 700 ms of silence (past 500 ms silence_duration_ms)
        speech_chunk = _voiced_24k_pcm16(0.10)
        silence_chunk = float32_to_pcm16_bytes(np.zeros(MICROPHONE_RATE // 10, dtype=np.float32))
        for _ in range(4):
            await sess.ingest_audio_bytes(speech_chunk)
            await asyncio.sleep(0)
        for _ in range(7):
            await sess.ingest_audio_bytes(silence_chunk)
            await asyncio.sleep(0)
        if sess._active_task is not None:
            await sess._active_task

        deltas = [e.delta for e in events if isinstance(e, UserTranscriptDeltaEvent)]
        completed = [e.transcript for e in events if isinstance(e, UserTranscriptCompletedEvent)]
        assert "Hello" in deltas or "Hello there." in deltas
        assert completed == ["Hello there."]
        assert stt.batch_calls == 0  # Finalized directly via streaming session, no redundant batch STT!
        await sess.close()

    asyncio.run(_run())


def test_barge_in_before_first_partial_keeps_streaming_stt_alive_and_replies() -> None:
    """Reproduces interrupting mid-story before Apple Speech emits its first volatile partial."""

    class _TurnBrain:
        def __init__(self) -> None:
            self.turns = 0

        async def stream_turn(self, **kwargs):
            self.turns += 1
            if self.turns == 1:
                yield BrainTextDelta("Once upon a time a very sleepy astronaut floated past Mars in a tiny capsule. ")
                await asyncio.sleep(0.05)
                yield BrainTextDelta("She sipped warm cocoa and watched the quiet stars drift past the window.")
            else:
                yield BrainTextDelta("Sure! A neon-green T-Rex just floated right past her window!")

    class _LatePartialStream:
        def __init__(self, final: str, on_partial):
            self._final = final
            self._on_partial = on_partial
            self._partial = ""
            self._closed = False
            self.pushed_chunks = 0

        @property
        def partial(self) -> str:
            return self._partial

        @property
        def is_active(self) -> bool:
            return not self._closed

        async def push_audio(self, pcm_16k: np.ndarray) -> None:
            if self._closed:
                return
            self.pushed_chunks += 1
            # Simulate Apple Speech emitting its first partial AFTER 400 ms (after HARD_BARGE_IN!)
            if self.pushed_chunks >= 5 and not self._partial:
                self._partial = self._final
                if self._on_partial:
                    self._on_partial(self._partial)

        async def finish(self) -> str:
            if self._closed:
                raise RuntimeError("cancelled")
            self._closed = True
            return self._final

        async def cancel(self) -> None:
            self._closed = True

    class _LatePartialSTT:
        def __init__(self, final: str):
            self.final = final
            self.active: _LatePartialStream | None = None
            self.batch_calls = 0

        async def open_stream(self, *, on_partial=None, language: str = "en"):
            self.active = _LatePartialStream(self.final, on_partial)
            return self.active

        async def transcribe(self, pcm_16k: np.ndarray, *, language: str = "en") -> str:
            self.batch_calls += 1
            if self.active is not None:
                await self.active.cancel()
            return self.final

    async def _run() -> None:
        brain = _TurnBrain()
        stt = _LatePartialSTT("Add a dinosaur to the story.")
        tts = _FakeTTS(delay_per_chunk=0.05, chunks_per_call=6)
        events = []

        async def _emit(ev) -> None:
            events.append(ev)

        sess = LiveVoiceSession(
            config=SessionConfig(model="lfm-1b", turn_detection_mode="semantic_vad", silence_duration_ms=500),
            tts=tts,
            stt=stt,
            brain=brain,
            emit=_emit,
            speech_check=lambda _: True,
        )
        # Turn 1: assistant starts telling a story
        sess.submit_user_text("Tell me a story about a sleepy astronaut.")
        await sess.start_response()
        await asyncio.sleep(0.12)
        assert sess.assistant_speaking

        # User interrupts mid-story with 600 ms of speech (HARD_BARGE_IN fires at ~320 ms before first partial!)
        speech_chunk = _voiced_24k_pcm16(0.10)
        silence_chunk = float32_to_pcm16_bytes(np.zeros(MICROPHONE_RATE // 10, dtype=np.float32))
        for _ in range(6):
            await sess.ingest_audio_bytes(speech_chunk)
            await asyncio.sleep(0)
        # Stream MUST still be active after HARD_BARGE_IN (never killed by batch transcribe!)
        assert stt.batch_calls == 0
        assert stt.active is not None and stt.active.is_active

        # User finishes speaking and pauses -> Turn 2 commits and assistant replies!
        for _ in range(7):
            await sess.ingest_audio_bytes(silence_chunk)
            await asyncio.sleep(0)
        assert sess._active_task is not None
        await sess._active_task

        completed = [e.transcript for e in events if isinstance(e, UserTranscriptCompletedEvent)]
        assert completed == ["Add a dinosaur to the story."]
        assert brain.turns == 2
        assert any("T-Rex" in t for _, _, t in tts.calls)
        await sess.close()

    asyncio.run(_run())


def test_throat_clear_or_non_speech_sound_never_interrupts_assistant() -> None:
    """A voiced throat clear or cough with no recognized words must let the assistant keep talking."""

    async def _run() -> None:
        # Streaming STT hears a 500 ms voiced throat clear and transcribes no words ("")
        stt = _FakeStreamingSTT(partials=[], final="")
        tts = _FakeTTS(delay_per_chunk=0.04, chunks_per_call=8)
        events = []

        async def _emit(ev) -> None:
            events.append(ev)

        sess = LiveVoiceSession(
            config=SessionConfig(model="lfm-1b", turn_detection_mode="semantic_vad", silence_duration_ms=500),
            tts=tts,
            stt=stt,
            brain=_FakeBrain(["Once upon a time a friendly dinosaur walked across Mars and waved hello."]),
            emit=_emit,
            speech_check=lambda _: True,  # Throat clears have vocal-cord formants!
        )
        sess.submit_user_text("Tell me a story.")
        await sess.start_response()
        await asyncio.sleep(0.08)
        assert sess.assistant_speaking

        # Feed 500 ms of voiced throat-clear audio (past 320 ms HARD_BARGE_IN), then 700 ms silence
        throat_chunk = _voiced_24k_pcm16(0.10)
        silence_chunk = float32_to_pcm16_bytes(np.zeros(MICROPHONE_RATE // 10, dtype=np.float32))
        for _ in range(5):
            await sess.ingest_audio_bytes(throat_chunk)
            await asyncio.sleep(0.01)
        for _ in range(7):
            await sess.ingest_audio_bytes(silence_chunk)
            await asyncio.sleep(0.01)

        assert sess._active_task is not None
        await sess._active_task

        # Assistant must finish the story cleanly with zero cancellations and zero empty user bubbles
        done_statuses = [e.status for e in events if isinstance(e, ResponseDoneEvent)]
        assert done_statuses == ["completed"]
        assert not [e for e in events if isinstance(e, UserTranscriptCompletedEvent)]
        assert not [e for e in events if isinstance(e, UserTranscriptDeltaEvent)]
        await sess.close()

    asyncio.run(_run())
