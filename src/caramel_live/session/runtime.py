"""Duplex speech, text generation and interruption handling for the Mac app."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

import numpy as np

from caramel_live.audio.aligner import proportional_word_timestamps
from caramel_live.audio.resampler import MICROPHONE_RATE, StatefulResampler, pcm16_bytes_to_float32
from caramel_live.audio.stt import LiveSTTSession, StreamingSTTBackend
from caramel_live.audio.vad import (
    FRAME_SAMPLES_16K,
    SAMPLE_RATE_16K,
    TurnManager,
    TurnSignal,
    TurnSignalKind,
    has_hard_stop_phrase,
    is_backchannel_phrase,
)
from caramel_live.brain.base import (
    BrainTextDelta,
    BrainToolCall,
    BrainUsage,
    ReasoningBackend,
    ToolDefinition,
)
from caramel_live.brain.clause_splitter import ClauseSplitter, SpokenClause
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
from caramel_live.session.ledger import ConversationLedger
from caramel_live.tts.chunk import SynthesizedAudioChunk, VocoderState
from caramel_live.tts.tokenizer import SAMPLE_RATE

EventCallback = Callable[[SessionEvent], Awaitable[None]]


_SPEECH_WORDS_RE = re.compile(r"[a-z0-9]+")
# Coalesce already-queued same-style clauses after Clause 0 into longer continuous
# Caramel-2 calls (~50-60 words / ~400 chars) to avoid prosody resets between sentences.
_COALESCE_MAX_WORDS = 55
_COALESCE_MAX_CHARS = 400


def _speech_words(text: str) -> str:
    return " ".join(_SPEECH_WORDS_RE.findall(text.casefold()))


def _estimate_clause_duration_ms(display_text: str) -> float:
    """Match VoiceCaptions' unaligned per-word clock for mid-clause barge-in."""
    total = 0.0
    for word in display_text.split():
        punct = 95.0 if word[-1] in ".,!?" else 0.0
        total += 105.0 + min(12, len(word)) * 42.0 + punct
    return total


class TTSSchedulerProtocol(Protocol):
    def submit(
        self,
        text: str,
        *,
        voice: str,
        style: str,
        turn_epoch: int,
        clause_index: int,
        vocoder_state: VocoderState,
    ) -> tuple[str, asyncio.Queue[SynthesizedAudioChunk | None]]: ...

    def cancel(self, request_id: str) -> None: ...


class LiveVoiceSession:
    def __init__(
        self,
        *,
        config: SessionConfig,
        tts: TTSSchedulerProtocol,
        stt: StreamingSTTBackend,
        brain: ReasoningBackend,
        emit: EventCallback,
        speech_check: Callable[[np.ndarray], bool],
        trace_transcript: Callable[[str, str], Awaitable[None]] | None = None,
        trace_speed: Callable[[str, float], Awaitable[None]] | None = None,
    ):
        self.session_id = f"sess_{uuid.uuid4().hex[:16]}"
        self.config = config
        self.tts = tts
        self.stt = stt
        self.brain = brain
        self._emit = emit
        self._trace_transcript = trace_transcript
        self._trace_speed = trace_speed
        self._speech_check = speech_check
        self._speech_overlap = False
        self._playback_until = 0.0
        self._recent_speech = ""
        self.turn_manager = TurnManager(
            mode=config.turn_detection_mode,
            server_vad_silence_ms=config.silence_duration_ms,
            backchannel_max_ms=320,
        )
        self.ledger = ConversationLedger()
        self._in_resampler = StatefulResampler(MICROPHONE_RATE, SAMPLE_RATE_16K)
        self.turn_epoch = 0
        self.closed = False

        self._active_task: asyncio.Task[None] | None = None
        self._active_response_id: str | None = None
        self._active_item_id: str | None = None
        self._active_tts_id: str | None = None
        self._first_audio_sent_mono: float | None = None
        self._generated_audio_ms = 0.0
        self._pending_tools: dict[str, int] = {}
        self._prewarm_task: asyncio.Task[None] | None = None
        self._stt_stream: LiveSTTSession | None = None
        self._stt_item_id: str | None = None
        self._partial_transcript = ""
        self._partial_emitted = False
        self._barge_in_interrupted = False
        self._bg_tasks: set[asyncio.Task[None]] = set()

    @property
    def assistant_speaking(self) -> bool:
        # A microphone turn can overlap generation before the first block, or
        # buffered playback for a while after the last block has been sent.
        if time.monotonic() < self._playback_until + 0.3:
            return True
        return (
            self._active_task is not None
            and not self._active_task.done()
            and self._first_audio_sent_mono is None
        )

    def estimated_played_ms(self) -> float:
        if self._first_audio_sent_mono is None:
            return 0.0
        elapsed_ms = max(0.0, (time.monotonic() - self._first_audio_sent_mono) * 1000.0)
        return min(self._generated_audio_ms, elapsed_ms)

    def update_config(
        self,
        *,
        instructions: str | None = None,
        tool_instructions: str | None = None,
        voice: str | None = None,
        turn_detection_mode: Literal["semantic_vad", "none"] | None = None,
        silence_duration_ms: int | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> None:
        prompt_changed = False
        if instructions is not None and instructions != self.config.instructions:
            self.config.instructions = instructions
            prompt_changed = True
        if tool_instructions is not None and tool_instructions != self.config.tool_instructions:
            self.config.tool_instructions = tool_instructions
            prompt_changed = True
        if voice is not None:
            self.config.voice = voice
        if turn_detection_mode is not None:
            self.config.turn_detection_mode = turn_detection_mode
            self.turn_manager.mode = turn_detection_mode
        if silence_duration_ms is not None:
            self.config.silence_duration_ms = silence_duration_ms
            self.turn_manager.server_vad_silence_ms = silence_duration_ms
        if tools is not None:
            new_tools = list(tools)
            if new_tools != self.config.tools:
                self.config.tools = new_tools
                prompt_changed = True
        if prompt_changed and hasattr(self.brain, "prewarm"):
            self._schedule_prewarm()

    def _schedule_prewarm(self) -> None:
        if self.closed or (self._active_task is not None and not self._active_task.done()):
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        prewarm_fn = getattr(self.brain, "prewarm", None)
        if prewarm_fn is None:
            return
        self._prewarm_task = asyncio.create_task(
            prewarm_fn(
                instructions=self.config.instructions,
                tools=self.config.tools,
                tool_instructions=self.config.tool_instructions,
            )
        )

    async def _recognize(self, pcm: np.ndarray) -> str:
        if self.turn_manager.mode != "none":
            if not pcm.size:
                return ""
            # Short utterances (<3 s) take <0.1 ms; skip threadpool dispatch overhead.
            ok = self._speech_check(pcm) if pcm.size <= 48_000 else await asyncio.to_thread(self._speech_check, pcm)
            if not ok:
                return ""
        return (await self.stt.transcribe(pcm)).strip()

    def _empty_or_echo(self, text: str) -> bool:
        # A recognizer may split one played phrase over several microphone turns.
        # Match whole words, and never filter a deliberate stop command.
        words = _speech_words(text)
        return not words or (
            self._speech_overlap
            and not (has_hard_stop_phrase(text) and len(words.split()) <= 2)
            and f" {words} " in f" {self._recent_speech} "
        )

    async def _confirmed_interruption(self, sig: TurnSignal) -> bool:
        # Test one prefix without committing a partial question. If the mic was
        # just opened, supply missing pre-roll for the on-device recognizer.
        epoch = self.turn_epoch
        pcm = self.turn_manager.current_utterance_audio()
        preroll = self.turn_manager.preroll_frames - self.turn_manager.onset_frames
        target = preroll * FRAME_SAMPLES_16K + int(sig.speech_duration_ms * SAMPLE_RATE_16K / 1000)
        if 0 < pcm.size < target:
            pcm = np.pad(pcm, (target - pcm.size, 0))
        try:
            candidate = await self._recognize(pcm)
        except (RuntimeError, ValueError, OSError):
            # A clipped prefix may be undecodable. Retry on the full turn.
            return False
        return (
            epoch == self.turn_epoch
            and self.assistant_speaking
            and not self._empty_or_echo(candidate)
            and not is_backchannel_phrase(candidate)
        )

    def _schedule_bg(self, coro: Awaitable[None]) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _interrupt_if_epoch(self, epoch: int) -> None:
        if not self.closed and self.turn_epoch == epoch and self.assistant_speaking:
            await self.interrupt()

    async def _start_stt_stream(self, item_id: str, initial_pcm: np.ndarray) -> None:
        open_fn = getattr(self.stt, "open_stream", None)
        if open_fn is None or self.closed:
            return
        if self._stt_stream is not None:
            await self._cancel_stt_stream(clear_ui=False)
        self._stt_item_id = item_id
        self._partial_transcript = ""
        self._partial_emitted = False
        self._barge_in_interrupted = False

        def _on_partial(text: str) -> None:
            if self.closed or self._stt_item_id != item_id:
                return
            self._partial_transcript = text
            if (
                text
                and not self._empty_or_echo(text)
                and not (self.assistant_speaking and is_backchannel_phrase(text))
            ):
                self._partial_emitted = True
                if (
                    self.assistant_speaking
                    and not self._barge_in_interrupted
                    and self.turn_manager.mode != "none"
                ):
                    self._barge_in_interrupted = True
                    self._schedule_bg(self._interrupt_if_epoch(self.turn_epoch))
                self._schedule_bg(self._emit(UserTranscriptDeltaEvent(item_id=item_id, delta=text)))

        try:
            stream = await open_fn(on_partial=_on_partial)
        except Exception:  # noqa: BLE001 - Fall back to turn-end batch STT if streaming fails.
            self._stt_item_id = None
            return
        if self.closed or self._stt_item_id != item_id:
            await stream.cancel()
            return
        self._stt_stream = stream
        if initial_pcm.size:
            try:
                await stream.push_audio(initial_pcm)
            except Exception:  # noqa: BLE001
                await self._cancel_stt_stream(clear_ui=False)

    async def _cancel_stt_stream(self, *, clear_ui: bool = True) -> None:
        stream, self._stt_stream = self._stt_stream, None
        item_id, self._stt_item_id = self._stt_item_id, None
        had_emitted, self._partial_emitted = self._partial_emitted, False
        self._partial_transcript = ""
        if stream is not None:
            try:
                await stream.cancel()
            except Exception:  # noqa: BLE001
                pass
        if clear_ui and had_emitted and item_id is not None and not self.closed:
            await self._emit(UserTranscriptDeltaEvent(item_id=item_id, delta=""))

    async def _finish_stt_stream(self, pcm_16k: np.ndarray) -> tuple[str, str | None, bool]:
        stream, self._stt_stream = self._stt_stream, None
        item_id, self._stt_item_id = self._stt_item_id, None
        had_emitted, self._partial_emitted = self._partial_emitted, False
        partial = self._partial_transcript
        self._partial_transcript = ""
        if stream is None or not getattr(stream, "is_active", True):
            return await self._recognize(pcm_16k), item_id, had_emitted
        if self.turn_manager.mode != "none" and not partial and not stream.partial:
            ok = self._speech_check(pcm_16k) if pcm_16k.size <= 48_000 else await asyncio.to_thread(self._speech_check, pcm_16k)
            if not ok:
                await stream.cancel()
                return "", item_id, had_emitted
        try:
            return (await stream.finish()).strip(), item_id, had_emitted
        except Exception:  # noqa: BLE001
            return await self._recognize(pcm_16k), item_id, had_emitted

    async def ingest_audio_bytes(self, raw_bytes: bytes) -> None:
        if self.closed or not raw_bytes:
            return
        pcm = self._in_resampler.process(pcm16_bytes_to_float32(raw_bytes))
        if not pcm.size:
            return

        if self.turn_manager.mode == "none":
            if self._stt_stream is None:
                await self._start_stt_stream(f"item_{uuid.uuid4().hex[:12]}", pcm)
            else:
                try:
                    await self._stt_stream.push_audio(pcm)
                except Exception:  # noqa: BLE001
                    await self._cancel_stt_stream(clear_ui=False)
            self.turn_manager.feed_audio(
                pcm,
                assistant_speaking=self.assistant_speaking,
                partial_transcript=self._partial_transcript,
            )
            return

        had_stream = self._stt_stream is not None
        signals = self.turn_manager.feed_audio(
            pcm,
            assistant_speaking=self.assistant_speaking,
            partial_transcript=self._partial_transcript,
        )
        started_now = any(sig.kind == TurnSignalKind.SPEECH_STARTED for sig in signals)
        if had_stream and not started_now and self._stt_stream is not None:
            try:
                await self._stt_stream.push_audio(pcm)
            except Exception:  # noqa: BLE001
                await self._cancel_stt_stream(clear_ui=False)

        for sig in signals:
            if sig.kind == TurnSignalKind.SPEECH_STARTED:
                self._speech_overlap = self.assistant_speaking
                item_id = f"item_{uuid.uuid4().hex[:12]}"
                await self._emit(SpeechStartedEvent(item_id=item_id, audio_start_ms=sig.offset_ms))
                await self._start_stt_stream(item_id, self.turn_manager.current_utterance_audio())
            elif sig.kind == TurnSignalKind.HARD_BARGE_IN:
                hint = sig.transcript_hint or self._partial_transcript
                if hint:
                    if not self._empty_or_echo(hint) and not is_backchannel_phrase(hint):
                        if not self._barge_in_interrupted:
                            self._barge_in_interrupted = True
                            await self.interrupt()
                elif self._stt_stream is None and await self._confirmed_interruption(sig):
                    # When live streaming STT is active, wait for its first recognized
                    # word in _on_partial (or turn completion) so throat clears, coughs,
                    # and non-speech sounds never cut off the assistant.
                    await self.interrupt()
            elif sig.kind in (TurnSignalKind.TURN_COMMITTED, TurnSignalKind.BACKCHANNEL):
                # A short turn might be "stop" or "wait". Classify after STT.
                await self._handle_committed_audio(sig)

    async def commit_input_audio(self) -> None:
        sig = self.turn_manager.force_commit()
        if sig is not None:
            await self._handle_committed_audio(sig)
        elif self._stt_stream is not None:
            await self._cancel_stt_stream(clear_ui=True)

    async def _handle_committed_audio(self, sig: TurnSignal) -> None:
        if sig.pcm_16k is None:
            await self._cancel_stt_stream(clear_ui=True)
            return
        transcript, stream_item_id, had_emitted = await self._finish_stt_stream(sig.pcm_16k)
        hands_free = self.turn_manager.mode != "none"
        if not transcript or (hands_free and self._empty_or_echo(transcript)):
            if had_emitted and stream_item_id is not None and not self.closed:
                await self._emit(UserTranscriptDeltaEvent(item_id=stream_item_id, delta=""))
            return

        overlap = (hands_free and self._speech_overlap) or (
            self.assistant_speaking and sig.speech_duration_ms < self.turn_manager.backchannel_max_ms
        )
        if overlap and is_backchannel_phrase(transcript):
            if had_emitted and stream_item_id is not None and not self.closed:
                await self._emit(UserTranscriptDeltaEvent(item_id=stream_item_id, delta=""))
            return

        if self._active_task is not None and (
            not self._active_task.done() or (hands_free and self.assistant_speaking)
        ):
            await self.interrupt()

        item = self.ledger.add_user_message(transcript)
        await self._emit(UserTranscriptCompletedEvent(item_id=item.item_id, transcript=transcript))
        await self.start_response()

    def submit_user_text(self, text: str) -> None:
        self.ledger.add_user_message(text)

    def submit_tool_result(self, *, call_id: str, output: str) -> None:
        # Swift sends the whole batch before explicitly requesting a continuation.
        epoch = self._pending_tools.pop(call_id, None)
        if epoch is not None and epoch != self.turn_epoch:
            return
        self.ledger.add_tool_output(call_id=call_id, output=output)

    async def truncate_item(self, item_id: str, audio_end_ms: float) -> None:
        if self._active_item_id == item_id and self._active_task is not None and not self._active_task.done():
            await self.interrupt(explicit_audio_end_ms=audio_end_ms)
        else:
            self.ledger.truncate_item(item_id, audio_end_ms)

    async def interrupt(self, *, explicit_audio_end_ms: float | None = None) -> None:
        """Fence stale generation, stop the active clause and keep only the heard words."""
        self.turn_epoch += 1
        if self._active_tts_id is not None:
            self.tts.cancel(self._active_tts_id)
            self._active_tts_id = None
        self._pending_tools.clear()

        task = self._active_task
        resp_id = self._active_response_id
        item_id = self._active_item_id
        played_ms = explicit_audio_end_ms if explicit_audio_end_ms is not None else self.estimated_played_ms()
        self._active_task = None
        self._active_response_id = None
        self._active_item_id = None
        self._first_audio_sent_mono = None
        self._playback_until = 0.0

        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if item_id is not None:
            self.ledger.truncate_item(item_id, played_ms)
        if not self.closed and resp_id is not None and item_id is not None:
            await self._emit(ResponseDoneEvent(resp_id, item_id, "cancelled"))

    async def start_response(self, *, instructions_override: str | None = None) -> str:
        if self._active_task is not None and not self._active_task.done():
            await self.interrupt()

        self.turn_epoch += 1
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        item = self.ledger.create_assistant_item()
        self._active_response_id = resp_id
        self._active_item_id = item.item_id
        self._generated_audio_ms = 0.0
        self._first_audio_sent_mono = None
        self._active_task = asyncio.create_task(
            self._run_brain_response(
                epoch=self.turn_epoch,
                response_id=resp_id,
                item_id=item.item_id,
                instructions=instructions_override
                if instructions_override is not None
                else self.config.instructions,
            )
        )
        return resp_id

    async def _run_brain_response(
        self,
        *,
        epoch: int,
        response_id: str,
        item_id: str,
        instructions: str,
    ) -> None:
        splitter = ClauseSplitter()
        clause_queue: asyncio.Queue[SpokenClause | None] = asyncio.Queue()

        async def _tts_consumer() -> None:
            # Share vocoder history across clauses within one response.
            vstate: VocoderState = {}
            pending: SpokenClause | None = None
            eof = False
            while True:
                if pending is not None:
                    clause: SpokenClause | None = pending
                    pending = None
                elif eof:
                    break
                else:
                    clause = await clause_queue.get()
                if clause is None:
                    break
                if epoch != self.turn_epoch:
                    return
                # Keep Clause 0 fast for ~120 ms TTFA, then coalesce any queued
                # same-style clauses so Caramel-2 speaks continuous multi-sentence spans.
                if clause.clause_index > 0 and not eof:
                    merged_display = clause.display_text
                    merged_spoken = clause.spoken_text
                    while True:
                        try:
                            nxt = clause_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if nxt is None:
                            eof = True
                            break
                        if nxt.style != clause.style:
                            pending = nxt
                            break
                        cand_spoken = f"{merged_spoken} {nxt.spoken_text}"
                        if (
                            len(cand_spoken.split()) > _COALESCE_MAX_WORDS
                            or len(cand_spoken) > _COALESCE_MAX_CHARS
                        ):
                            pending = nxt
                            break
                        merged_display = f"{merged_display} {nxt.display_text}"
                        merged_spoken = cand_spoken
                    if merged_spoken != clause.spoken_text or merged_display != clause.display_text:
                        clause = SpokenClause(
                            clause_index=clause.clause_index,
                            display_text=merged_display,
                            spoken_text=merged_spoken,
                            style=clause.style,
                        )
                await self._synthesize_clause(
                    epoch=epoch,
                    response_id=response_id,
                    item_id=item_id,
                    clause=clause,
                    vocoder_state=vstate,
                )

        consumer = asyncio.create_task(_tts_consumer())
        try:
            await self._emit(ResponseCreatedEvent(response_id, item_id))
            async for ev in self.brain.stream_turn(
                messages=self.ledger.to_chat_messages(exclude=item_id),
                instructions=instructions,
                tools=self.config.tools,
                tool_instructions=self.config.tool_instructions,
            ):
                if epoch != self.turn_epoch:
                    return
                if consumer.done():
                    await consumer  # Surface synthesis failures without waiting for more text.
                if isinstance(ev, BrainTextDelta):
                    if self._trace_transcript is not None and ev.text:
                        await self._trace_transcript(response_id, ev.text)
                    for clause in splitter.feed(ev.text):
                        await clause_queue.put(clause)
                elif isinstance(ev, BrainToolCall):
                    self.ledger.attach_tool_call(
                        item_id,
                        call_id=ev.call_id,
                        name=ev.name,
                        arguments_json=ev.arguments_json,
                    )
                    self._pending_tools[ev.call_id] = epoch
                    await self._emit(
                        ToolCallRequestedEvent(
                            response_id=response_id,
                            item_id=item_id,
                            call_id=ev.call_id,
                            name=ev.name,
                            arguments_json=ev.arguments_json,
                        )
                    )
                elif isinstance(ev, BrainUsage) and self._trace_speed is not None and ev.generation_tps:
                    await self._trace_speed(response_id, ev.generation_tps)

            for clause in splitter.flush():
                await clause_queue.put(clause)
            await clause_queue.put(None)
            await consumer
            if epoch != self.turn_epoch:
                return
            if self._generated_audio_ms > 0.0:
                await self._emit(AssistantAudioDoneEvent(response_id, item_id))
            await self._emit(ResponseDoneEvent(response_id, item_id, "completed"))
        except asyncio.CancelledError:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            raise
        except Exception as exc:  # noqa: BLE001 - A failed model turn must not end the live session.
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
            await self._emit(SessionErrorEvent(code="brain_error", message=str(exc)))
            await self._emit(ResponseDoneEvent(response_id, item_id, "failed"))

    async def _synthesize_clause(
        self,
        *,
        epoch: int,
        response_id: str,
        item_id: str,
        clause: SpokenClause,
        vocoder_state: VocoderState,
    ) -> None:
        req_id, chunk_q = self.tts.submit(
            clause.spoken_text,
            voice=self.config.voice,
            style=clause.style,
            turn_epoch=epoch,
            clause_index=clause.clause_index,
            vocoder_state=vocoder_state,
        )
        self._active_tts_id = req_id
        clause_start_ms = self._generated_audio_ms
        samples = 0
        recorded = False
        delta = (" " if clause.clause_index else "") + clause.display_text
        caption = delta if self.config.playback_captions else None

        def _record_partial_clause() -> None:
            nonlocal recorded
            if recorded or not samples:
                return
            recorded = True
            synthesized_ms = samples / SAMPLE_RATE * 1000.0
            estimated_total_ms = max(synthesized_ms, _estimate_clause_duration_ms(clause.display_text))
            words = proportional_word_timestamps(
                clause.display_text, estimated_total_ms, offset_ms=clause_start_ms
            )
            self.ledger.append_assistant_clause(item_id, clause.display_text, words, synthesized_ms)

        try:
            while (chunk := await chunk_q.get()) is not None:
                if epoch != self.turn_epoch:
                    self.tts.cancel(req_id)
                    _record_partial_clause()
                    return
                if chunk.failed:
                    raise RuntimeError(chunk.failed)

                now = time.monotonic()
                if self._first_audio_sent_mono is None:
                    self._first_audio_sent_mono = now
                # A completed response can still have several seconds queued on the Mac.
                if not samples:
                    if now > self._playback_until + 0.3:
                        self._recent_speech = ""
                    text = self._recent_speech + " " + _speech_words(clause.display_text)
                    self._recent_speech = text[-2048:].strip()
                self._playback_until = max(now, self._playback_until) + chunk.duration_ms / 1000
                self._generated_audio_ms += chunk.duration_ms
                samples += len(chunk.pcm_48k)
                await self._emit(AssistantAudioDeltaEvent(response_id, item_id, chunk.pcm_48k, caption))
                caption = None

            if epoch != self.turn_epoch:
                _record_partial_clause()
                return
            # Align by character weight over the exact sample duration. No need
            # to retain the audio after it has been handed to the client.
            recorded = True
            words = proportional_word_timestamps(
                clause.display_text, samples / SAMPLE_RATE * 1000.0, offset_ms=clause_start_ms
            )
            self.ledger.append_assistant_clause(
                item_id, clause.display_text, words, self._generated_audio_ms - clause_start_ms
            )
            await self._emit(
                AssistantTranscriptDeltaEvent(
                    response_id=response_id,
                    item_id=item_id,
                    delta=delta,
                    word_starts_ms=(
                        [round(word.start_ms - clause_start_ms) for word in words]
                        if self.config.playback_captions
                        else None
                    ),
                )
            )
        except asyncio.CancelledError:
            if self._active_tts_id == req_id:
                self.tts.cancel(req_id)
            _record_partial_clause()
            raise
        finally:
            if self._active_tts_id == req_id:
                self._active_tts_id = None

    async def close(self) -> None:
        self.closed = True
        await self._cancel_stt_stream(clear_ui=False)
        for bg in list(self._bg_tasks):
            bg.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        if self._active_task is not None and not self._active_task.done():
            await self.interrupt()
