"""Audio processing and on-device speech recognition for the Mac app."""

from caramel_live.audio.resampler import (
    MICROPHONE_RATE,
    StatefulResampler,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
)

__all__ = [
    "MICROPHONE_RATE",
    "StatefulResampler",
    "float32_to_pcm16_bytes",
    "pcm16_bytes_to_float32",
]
