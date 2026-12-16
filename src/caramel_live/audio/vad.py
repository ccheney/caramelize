"""300 ms pre-roll ring buffer, adaptive speech VAD, and backchannel/barge-in gate."""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

SAMPLE_RATE_16K = 16_000
FRAME_MS = 20
FRAME_SAMPLES_16K = SAMPLE_RATE_16K * FRAME_MS // 1000  # 320 samples (20 ms)

BACKCHANNEL_LEXICON: frozenset[str] = frozenset(
    {
        "uh-huh",
        "uh huh",
        "mm-hmm",
        "mm hmm",
        "mhm",
        "yeah",
        "yep",
        "yup",
        "yes",
        "okay",
        "ok",
        "right",
        "got it",
        "sure",
        "nice",
        "cool",
        "hmm",
        "ah",
        "oh",
        "i see",
    }
)

HARD_STOP_WORDS: frozenset[str] = frozenset(
    {
        "stop",
        "wait",
        "hold on",
        "no",
        "actually",
        "cancel",
        "pause",
        "quiet",
        "never mind",
        "nevermind",
        "hang on",
        "excuse me",
    }
)

class TurnSignalKind(StrEnum):
    SPEECH_STARTED = "speech_started"
    POTENTIAL_BARGE_IN = "potential_barge_in"
    HARD_BARGE_IN = "hard_barge_in"
    BACKCHANNEL = "backchannel"
    SPEECH_STOPPED = "speech_stopped"
    TURN_COMMITTED = "turn_committed"


@dataclass(frozen=True)
class TurnSignal:
    kind: TurnSignalKind
    offset_ms: float
    speech_duration_ms: float = 0.0
    pcm_16k: np.ndarray | None = None
    transcript_hint: str = ""


_CLEAN_PHRASE_RE = re.compile(r"[^a-z0-9'\-\s]")
_SPACE_RE = re.compile(r"\s+")


class EnergyVAD:
    """Simple RMS-only energy detector retained for compatibility."""

    def __init__(self, rms_threshold: float = 0.015):
        self.rms_threshold = rms_threshold
        self._inv_scale = 1.0 / max(self.rms_threshold * 2.0, 1e-6)

    def speech_prob(self, frame_16k: np.ndarray) -> float:
        n = frame_16k.size
        if n == 0:
            return 0.0
        rms = math.sqrt(float(np.dot(frame_16k, frame_16k)) / n)
        val = rms * self._inv_scale
        return 1.0 if val >= 1.0 else val

    def reset(self) -> None:
        return None


class AdaptiveSpeechVAD:
    """Adaptive voice-band speech detector (<0.1 ms per 20 ms 16 kHz frame).

    Combines a slow, slew-limited broadband noise-floor estimator with voice-band
    (100-3800 Hz) log-SNR, spectral flatness (rejecting steady fan hiss and sharp
    clicks), and speech hangover across unvoiced consonants.
    """

    def __init__(
        self,
        *,
        min_rms: float = 0.004,
        snr_midpoint_db: float = 7.0,
        snr_slope: float = 0.55,
        hangover_frames: int = 5,
    ):
        self.min_rms = float(min_rms)
        self.snr_midpoint_db = float(snr_midpoint_db)
        self.snr_slope = float(snr_slope)
        self.hangover_frames = max(0, int(hangover_frames))
        self._window = np.hanning(FRAME_SAMPLES_16K).astype(np.float32)
        # At 16 kHz / 320 samples, each FFT bin is 50 Hz.
        # Voice band 100-3800 Hz => bins 2..76 (inclusive).
        self._voice_lo = 2
        self._voice_hi = 77
        # Parseval scaling for 320-sample Hann-windowed unnormalized rfft:
        # voice_power ~= 0.5 * sum(win^2) * N * rms^2 ~= 19200 * rms^2.
        # 0.02 corresponds to ~0.0010 RMS; 0.06 corresponds to ~0.0018 RMS.
        self._noise_floor_min = 0.02
        self.reset()

    def reset(self) -> None:
        self._noise_voice_power = 0.06
        self._frames_seen = 0
        self._smooth_prob = 0.0
        self._hangover = 0

    def speech_prob(self, frame_16k: np.ndarray) -> float:
        n = frame_16k.size
        if n == 0:
            return 0.0
        x = np.asarray(frame_16k, dtype=np.float32)
        rms = math.sqrt(float(np.dot(x, x)) / n)

        if n == FRAME_SAMPLES_16K:
            spec = np.fft.rfft(x * self._window)
        else:
            spec = np.fft.rfft(x * np.hanning(n).astype(np.float32))
        power = spec.real * spec.real + spec.imag * spec.imag
        total_power = float(power.sum()) + 1e-12
        voice_bins = power[self._voice_lo : min(self._voice_hi, power.size)]
        voice_power = float(voice_bins.sum())
        voice_ratio = voice_power / total_power

        # Spectral flatness across the voice band: low (<0.35) for voiced speech
        # formants, high (>0.50) for steady broadband fan hiss and sharp clicks.
        mean_v = (voice_power / max(voice_bins.size, 1)) + 1e-12
        geo_v = math.exp(float(np.mean(np.log(voice_bins + 1e-12))))
        flatness = min(1.0, geo_v / mean_v)

        # Warm-start noise floor on frame 0 only when the frame looks like
        # broadband ambient noise or silence (never absorb voiced speech).
        if self._frames_seen == 0:
            if rms < self.min_rms or flatness > 0.50 or voice_ratio < 0.35:
                self._noise_voice_power = max(self._noise_floor_min, voice_power)
        self._frames_seen += 1

        snr_db = 10.0 * math.log10((voice_power + 1e-10) / (self._noise_voice_power + 1e-10))

        # Combine acoustic cues into an instantaneous speech likelihood in [0, 1].
        # Note: narrowband vowels ("oo", "ee") can concentrate >95% of energy in 3 bins,
        # so never reject tonal peaks or feed them into the noise floor.
        if rms < self.min_rms or voice_ratio < 0.25:
            raw_prob = 0.0
        else:
            snr_score = 1.0 / (1.0 + math.exp(-self.snr_slope * (snr_db - self.snr_midpoint_db)))
            if flatness <= 0.45:
                tonal_voice = 1.0
            elif flatness >= 0.72:
                tonal_voice = 0.0
            else:
                tonal_voice = (0.72 - flatness) / 0.27
            band_weight = min(1.0, (voice_ratio - 0.25) / 0.25)
            rms_weight = min(1.0, (rms - self.min_rms) / (self.min_rms * 1.5))
            raw_prob = snr_score * tonal_voice * band_weight * rms_weight

        # Asymmetric noise-floor adaptation:
        # - Drop quickly when the room gets quieter.
        # - Rise only on genuinely broadband non-speech noise (flatness > 0.50) or
        #   sub-threshold room floor, with a bounded per-frame slew so no speech
        #   transient can ever spike the floor.
        if voice_power < self._noise_voice_power:
            self._noise_voice_power = max(
                self._noise_floor_min,
                0.80 * self._noise_voice_power + 0.20 * voice_power,
            )
        elif raw_prob < 0.25:
            broadband_noise = flatness > 0.50
            if broadband_noise or rms < self.min_rms:
                alpha = 0.14 if broadband_noise else 0.01
                target = (1.0 - alpha) * self._noise_voice_power + alpha * voice_power
                self._noise_voice_power = max(
                    self._noise_floor_min,
                    min(target, self._noise_voice_power * 1.25),
                )

        # Temporal smoothing + 100 ms hangover to bridge unvoiced stops and fricatives.
        if raw_prob >= 0.5:
            self._hangover = self.hangover_frames
            self._smooth_prob = 0.25 * self._smooth_prob + 0.75 * raw_prob
        elif self._hangover > 0:
            self._hangover -= 1
            self._smooth_prob = max(0.55, 0.65 * self._smooth_prob + 0.35 * raw_prob)
        else:
            self._hangover = 0
            self._smooth_prob = 0.40 * self._smooth_prob + 0.60 * raw_prob
        return self._smooth_prob


def _clean_phrase(text: str) -> str:
    return _CLEAN_PHRASE_RE.sub(" ", text.lower()).strip()


def is_backchannel_phrase(text: str) -> bool:
    cleaned = _SPACE_RE.sub(" ", _clean_phrase(text))
    if not cleaned:
        return False
    return cleaned in BACKCHANNEL_LEXICON


def has_hard_stop_phrase(text: str) -> bool:
    cleaned = _SPACE_RE.sub(" ", _clean_phrase(text))
    if not cleaned:
        return False
    for stop in HARD_STOP_WORDS:
        if cleaned == stop or cleaned.startswith(stop + " "):
            return True
    return False


class TurnManager:
    """Full-duplex VAD, 300 ms pre-roll, acoustic turn-end, and backchannel/barge-in gate."""

    def __init__(
        self,
        *,
        mode: str = "semantic_vad",
        threshold: float = 0.5,
        preroll_ms: int = 300,
        onset_frames: int = 2,
        server_vad_silence_ms: int = 500,
        semantic_min_silence_ms: int = 420,
        semantic_max_silence_ms: int = 1200,
        backchannel_max_ms: int = 380,
        barge_in_confirm_ms: int = 240,
        vad: AdaptiveSpeechVAD | EnergyVAD | None = None,
    ):
        self.vad = vad if vad is not None else AdaptiveSpeechVAD()
        self.mode = mode  # "semantic_vad" | "server_vad" | "none"
        self.threshold = float(threshold)
        self.preroll_frames = max(1, preroll_ms // FRAME_MS)
        self.onset_frames = max(1, onset_frames)
        self.server_vad_silence_ms = int(server_vad_silence_ms)
        self.semantic_min_silence_ms = int(semantic_min_silence_ms)
        self.semantic_max_silence_ms = int(semantic_max_silence_ms)
        self.backchannel_max_ms = int(backchannel_max_ms)
        self.barge_in_confirm_ms = int(barge_in_confirm_ms)

        self._preroll: deque[np.ndarray] = deque(maxlen=self.preroll_frames)
        self._residual = np.empty(0, dtype=np.float32)
        self._active_frames: list[np.ndarray] = []
        self._consec_speech = 0
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_audio_ms = 0.0
        self._speech_start_ms = 0.0
        self._barge_in_triggered = False
        self._potential_barge_in_emitted = False

    def reset(self) -> None:
        self._preroll.clear()
        self._residual = np.empty(0, dtype=np.float32)
        self._active_frames.clear()
        self._consec_speech = 0
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._barge_in_triggered = False
        self._potential_barge_in_emitted = False
        self.vad.reset()

    def clear_active_audio(self) -> None:
        self._active_frames.clear()
        self._consec_speech = 0
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._barge_in_triggered = False
        self._potential_barge_in_emitted = False

    def current_utterance_audio(self) -> np.ndarray:
        if not self._active_frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._active_frames, axis=0)

    def force_commit(self) -> TurnSignal | None:
        """Manually commit buffered audio (e.g. `input_audio_buffer.commit` or `activityEnd`)."""
        pcm = self.current_utterance_audio()
        if pcm.size == 0 and self._preroll:
            pcm = np.concatenate(list(self._preroll), axis=0)
        if pcm.size == 0:
            return None
        dur = self._speech_ms or (pcm.size / float(SAMPLE_RATE_16K) * 1000.0)
        self.clear_active_audio()
        return TurnSignal(
            kind=TurnSignalKind.TURN_COMMITTED,
            offset_ms=self._total_audio_ms,
            speech_duration_ms=dur,
            pcm_16k=pcm,
        )

    def feed_audio(
        self,
        pcm_16k: np.ndarray,
        *,
        assistant_speaking: bool = False,
        partial_transcript: str = "",
    ) -> list[TurnSignal]:
        """Process inbound 16 kHz mono float32 audio and emit turn/barge-in signals."""
        arr = np.asarray(pcm_16k, dtype=np.float32)
        if arr.size == 0:
            return []

        if self.mode == "none":
            self._active_frames.append(arr)
            self._total_audio_ms += (arr.size / float(SAMPLE_RATE_16K)) * 1000.0
            return []

        buf = np.concatenate((self._residual, arr)) if self._residual.size else arr
        signals: list[TurnSignal] = []

        pos = 0
        while pos + FRAME_SAMPLES_16K <= buf.size:
            frame = buf[pos : pos + FRAME_SAMPLES_16K]
            pos += FRAME_SAMPLES_16K
            self._total_audio_ms += FRAME_MS

            prob = self.vad.speech_prob(frame)
            is_speech = prob >= self.threshold

            if not self._in_speech:
                self._preroll.append(frame)
                if is_speech:
                    self._consec_speech += 1
                    if self._consec_speech >= self.onset_frames:
                        self._in_speech = True
                        self._speech_ms = self._consec_speech * FRAME_MS
                        self._silence_ms = 0.0
                        self._barge_in_triggered = False
                        self._potential_barge_in_emitted = False
                        self._speech_start_ms = max(0.0, self._total_audio_ms - len(self._preroll) * FRAME_MS)
                        # Flush full 300 ms pre-roll so leading plosives are never clipped.
                        self._active_frames = list(self._preroll)
                        self._preroll.clear()
                        signals.append(
                            TurnSignal(kind=TurnSignalKind.SPEECH_STARTED, offset_ms=self._speech_start_ms)
                        )
                        if assistant_speaking:
                            self._potential_barge_in_emitted = True
                            signals.append(
                                TurnSignal(
                                    kind=TurnSignalKind.POTENTIAL_BARGE_IN,
                                    offset_ms=self._total_audio_ms,
                                    speech_duration_ms=self._speech_ms,
                                )
                            )
                else:
                    self._consec_speech = 0
                continue

            # Currently inside active speech
            self._active_frames.append(frame)
            if is_speech:
                self._speech_ms += FRAME_MS
                self._silence_ms = 0.0

                if assistant_speaking and not self._barge_in_triggered:
                    if has_hard_stop_phrase(partial_transcript):
                        self._barge_in_triggered = True
                        signals.append(
                            TurnSignal(
                                kind=TurnSignalKind.HARD_BARGE_IN,
                                offset_ms=self._total_audio_ms,
                                speech_duration_ms=self._speech_ms,
                                transcript_hint=partial_transcript,
                            )
                        )
                    elif self._speech_ms >= self.barge_in_confirm_ms and (
                        (partial_transcript and not is_backchannel_phrase(partial_transcript))
                        or self._speech_ms >= self.backchannel_max_ms
                    ):
                        self._barge_in_triggered = True
                        signals.append(
                            TurnSignal(
                                kind=TurnSignalKind.HARD_BARGE_IN,
                                offset_ms=self._total_audio_ms,
                                speech_duration_ms=self._speech_ms,
                                transcript_hint=partial_transcript,
                            )
                        )
            else:
                self._silence_ms += FRAME_MS
                if (
                    assistant_speaking
                    and not self._barge_in_triggered
                    and has_hard_stop_phrase(partial_transcript)
                ):
                    self._barge_in_triggered = True
                    signals.append(
                        TurnSignal(
                            kind=TurnSignalKind.HARD_BARGE_IN,
                            offset_ms=self._total_audio_ms,
                            speech_duration_ms=self._speech_ms,
                            transcript_hint=partial_transcript,
                        )
                    )
                if self._should_end_turn(
                    assistant_speaking=assistant_speaking, partial_transcript=partial_transcript
                ):
                    pcm = self.current_utterance_audio()
                    dur = self._speech_ms
                    was_barge_in = self._barge_in_triggered
                    self.clear_active_audio()

                    if (
                        assistant_speaking
                        and not was_barge_in
                        and dur < self.backchannel_max_ms
                        and (is_backchannel_phrase(partial_transcript) or not partial_transcript)
                    ):
                        signals.append(
                            TurnSignal(
                                kind=TurnSignalKind.BACKCHANNEL,
                                offset_ms=self._total_audio_ms,
                                speech_duration_ms=dur,
                                pcm_16k=pcm,
                                transcript_hint=partial_transcript,
                            )
                        )
                    else:
                        signals.append(
                            TurnSignal(
                                kind=TurnSignalKind.SPEECH_STOPPED,
                                offset_ms=self._total_audio_ms,
                                speech_duration_ms=dur,
                            )
                        )
                        signals.append(
                            TurnSignal(
                                kind=TurnSignalKind.TURN_COMMITTED,
                                offset_ms=self._total_audio_ms,
                                speech_duration_ms=dur,
                                pcm_16k=pcm,
                                transcript_hint=partial_transcript,
                            )
                        )

        self._residual = buf[pos:]
        return signals

    def _should_end_turn(self, *, assistant_speaking: bool, partial_transcript: str) -> bool:
        del assistant_speaking, partial_transcript
        # Always honor the configured acoustic silence window (e.g. 600 ms) so
        # brief mid-sentence pauses during barge-in never split an utterance.
        return self._silence_ms >= self.server_vad_silence_ms
