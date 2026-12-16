"""Estimate word timing for captions and interrupted conversation history."""

import re
from dataclasses import dataclass

_CLEAN_WORD_RE = re.compile(r"[^a-z0-9'\-]", re.IGNORECASE)


@dataclass(frozen=True)
class WordTimestamp:
    word: str
    start_ms: float
    end_ms: float


def proportional_word_timestamps(
    text: str,
    duration_ms: float,
    *,
    offset_ms: float = 0.0,
) -> list[WordTimestamp]:
    """Divide each spoken clause by character count, keeping its offset in the response."""
    words = text.split()
    if not words or duration_ms <= 0.0:
        return []
    weights = [max(len(_CLEAN_WORD_RE.sub("", w)), 1) for w in words]
    total_w = float(sum(weights))
    cursor = float(offset_ms)
    out: list[WordTimestamp] = []
    for word, weight in zip(words, weights, strict=True):
        span = (weight / total_w) * duration_ms
        out.append(WordTimestamp(word=word, start_ms=cursor, end_ms=cursor + span))
        cursor += span
    return out
