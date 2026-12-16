"""Speech recognition protocols supporting both live streaming and batch fallback."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np


class LiveSTTSession(Protocol):
    @property
    def partial(self) -> str: ...

    async def push_audio(self, pcm_16k: np.ndarray) -> None: ...

    async def finish(self) -> str: ...

    async def cancel(self) -> None: ...


class StreamingSTTBackend(Protocol):
    async def transcribe(self, pcm_16k: np.ndarray, *, language: str = "en") -> str: ...

    async def open_stream(
        self,
        *,
        on_partial: Callable[[str], None] | None = None,
        language: str = "en",
    ) -> LiveSTTSession: ...
