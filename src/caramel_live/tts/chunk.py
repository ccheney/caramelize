"""Audio packets and vocoder history shared between the MLX worker and live sessions."""

from dataclasses import dataclass
from typing import Any

import numpy as np

VocoderState = dict[Any, Any]


@dataclass
class SynthesizedAudioChunk:
    request_id: str
    turn_epoch: int
    clause_index: int
    patch_index: int
    text: str
    pcm_48k: np.ndarray
    duration_ms: float
    is_final_patch: bool
    failed: str | None = None
