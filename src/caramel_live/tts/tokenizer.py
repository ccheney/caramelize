"""Voices and supported controls, available before loading the MLX engine."""

# The upstream model owns tokenization, tone descriptions and guidance curves.
# Only the names are needed for validation on the session and scheduler threads.
SAMPLE_RATE = 48_000
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = ("normal", "thinking", "happy", "excited", "serious", "shout")
SCHEDULES = ("cosine125_180", "cosine130_185", "linear120_185", "flat125")


def resolve_voice(voice: str) -> str:
    if voice not in VOICES:
        raise ValueError(f"Unknown voice {voice!r}. Supported voices: {', '.join(VOICES)}.")
    return voice
