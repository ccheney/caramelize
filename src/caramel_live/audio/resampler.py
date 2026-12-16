"""Mono little-endian PCM16 and low-latency streaming resampling for the Mac microphone."""

from __future__ import annotations

import numpy as np
import soxr

# Matches VoicePCM.microphoneRate in the Mac client.
MICROPHONE_RATE = 24_000
_INV_32768 = np.float32(1.0 / 32768.0)


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) * _INV_32768


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    if samples.size == 0:
        return b""
    buf = np.clip(samples, -1.0, 1.0)
    buf *= 32767.0
    np.rint(buf, out=buf)
    return buf.astype("<i2").tobytes()


class StatefulResampler:
    """Click-free, low-latency streaming polyphase resampler powered by libsoxr.

    Uses LQ (linear-phase polyphase FIR with -73 dB stopband rejection and ~2.5 ms
    group delay) instead of HQ (~9.4 ms delay + 20 ms zero-output burst stalls).
    """

    def __init__(self, in_rate: int, out_rate: int):
        self._stream = soxr.ResampleStream(in_rate, out_rate, num_channels=1, dtype="float32", quality="LQ")

    def process(self, samples: np.ndarray, *, last: bool = False) -> np.ndarray:
        return self._stream.resample_chunk(np.asarray(samples, dtype=np.float32), last=last)

    def reset(self) -> None:
        self._stream.clear()
