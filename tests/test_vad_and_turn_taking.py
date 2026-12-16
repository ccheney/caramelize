"""Tests for AdaptiveSpeechVAD and TurnManager barge-in and turn-taking."""

from __future__ import annotations

import numpy as np

from caramel_live.audio.vad import (
    FRAME_SAMPLES_16K,
    SAMPLE_RATE_16K,
    AdaptiveSpeechVAD,
    TurnManager,
    TurnSignalKind,
    has_hard_stop_phrase,
    is_backchannel_phrase,
)


def _voiced_speech_signal(seconds: float, amplitude: float = 0.08) -> np.ndarray:
    """Synthesize a speech-like multi-formant harmonic signal (150 Hz F0 + F1/F2/F3)."""
    n = int(SAMPLE_RATE_16K * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE_16K
    sig = (
        0.50 * np.sin(2 * np.pi * 150.0 * t)
        + 0.40 * np.sin(2 * np.pi * 450.0 * t)
        + 0.35 * np.sin(2 * np.pi * 1200.0 * t)
        + 0.20 * np.sin(2 * np.pi * 2400.0 * t)
    )
    # Natural syllabic amplitude modulation (~4 Hz)
    env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.0 * t)
    out = (sig * env).astype(np.float32)
    rms = float(np.sqrt(np.mean(out * out))) + 1e-8
    return out * (amplitude / rms)


def _narrowband_vowel_signal(seconds: float, amplitude: float = 0.09) -> np.ndarray:
    """Synthesize a narrowband vowel ("oo"/"o") with >95% energy near F0/F1."""
    n = int(SAMPLE_RATE_16K * seconds)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE_16K
    sig = 0.96 * np.sin(2 * np.pi * 210.0 * t) + 0.14 * np.sin(2 * np.pi * 420.0 * t)
    out = sig.astype(np.float32)
    rms = float(np.sqrt(np.mean(out * out))) + 1e-8
    return out * (amplitude / rms)


def _run_vad(vad: AdaptiveSpeechVAD, pcm: np.ndarray) -> np.ndarray:
    n = pcm.size // FRAME_SAMPLES_16K
    return np.array(
        [vad.speech_prob(pcm[i * FRAME_SAMPLES_16K : (i + 1) * FRAME_SAMPLES_16K]) for i in range(n)],
        dtype=np.float32,
    )


def test_adaptive_vad_distinguishes_speech_from_silence_fan_and_clicks() -> None:
    rng = np.random.default_rng(7)

    # Normal & quiet speech detected
    assert (_run_vad(AdaptiveSpeechVAD(), _voiced_speech_signal(1.0, 0.06)) >= 0.5).mean() > 0.85
    assert (_run_vad(AdaptiveSpeechVAD(), _voiced_speech_signal(1.0, 0.008)) >= 0.5).mean() > 0.70

    # Digital silence rejected
    assert _run_vad(AdaptiveSpeechVAD(), np.zeros(SAMPLE_RATE_16K, dtype=np.float32)).max() < 0.05

    # Steady broadband fan noise above old 0.015 RMS threshold adapts and is rejected
    fan = rng.standard_normal(SAMPLE_RATE_16K * 2).astype(np.float32) * 0.025
    probs_fan = _run_vad(AdaptiveSpeechVAD(), fan)
    assert probs_fan[30:].max() < 0.35

    # Percussive keyboard clicks rejected
    clicks = np.zeros(SAMPLE_RATE_16K * 2, dtype=np.float32)
    for off in range(1600, len(clicks) - 200, 3200):
        clicks[off : off + 120] = rng.standard_normal(120).astype(np.float32) * 0.12 * np.exp(-np.arange(120) / 25.0)
    assert (_run_vad(AdaptiveSpeechVAD(), clicks) >= 0.5).mean() < 0.05

    # Speech layered over steady fan noise still detected cleanly
    bg = rng.standard_normal(SAMPLE_RATE_16K * 2).astype(np.float32) * 0.012
    mixed = bg.copy()
    mixed[SAMPLE_RATE_16K:] += _voiced_speech_signal(1.0, 0.06)
    probs_mix = _run_vad(AdaptiveSpeechVAD(), mixed)
    assert probs_mix[25:48].max() < 0.35
    assert (probs_mix[52:] >= 0.5).mean() > 0.80


def test_narrowband_vowels_never_poison_noise_floor_or_drop_following_speech() -> None:
    vad = AdaptiveSpeechVAD()
    # Loud narrowband vowel ("you") followed immediately by quieter voiced speech ("add a dinosaur")
    pcm = np.concatenate(
        [
            np.zeros(SAMPLE_RATE_16K // 4, dtype=np.float32),
            _narrowband_vowel_signal(0.30, amplitude=0.11),
            _voiced_speech_signal(0.60, amplitude=0.05),
        ]
    )
    probs = _run_vad(vad, pcm)
    # Speech region starts at frame 13 (~260 ms); every frame through the end must stay active
    assert (probs[15:] >= 0.5).mean() > 0.95
    assert vad._noise_voice_power < 0.20


def test_barge_in_brief_pause_does_not_split_interruption_sentence() -> None:
    tm = TurnManager(mode="semantic_vad", server_vad_silence_ms=600, backchannel_max_ms=320)
    # "Can you" (220 ms) + 220 ms natural pause + "add a dinosaur to the story" (800 ms) + 700 ms silence
    pcm = np.concatenate(
        [
            _voiced_speech_signal(0.22, 0.07),
            np.zeros(int(SAMPLE_RATE_16K * 0.22), dtype=np.float32),
            _voiced_speech_signal(0.80, 0.07),
            np.zeros(int(SAMPLE_RATE_16K * 0.70), dtype=np.float32),
        ]
    )
    sigs = tm.feed_audio(pcm, assistant_speaking=True, partial_transcript="")
    commits = [s for s in sigs if s.kind in (TurnSignalKind.TURN_COMMITTED, TurnSignalKind.BACKCHANNEL)]
    assert len(commits) == 1
    assert commits[0].kind == TurnSignalKind.TURN_COMMITTED
    assert any(s.kind == TurnSignalKind.HARD_BARGE_IN for s in sigs)


def test_turn_manager_respects_configured_silence_window_without_early_cutoff() -> None:
    speech = _voiced_speech_signal(0.30, 0.07)
    silence_frame = np.zeros(FRAME_SAMPLES_16K, dtype=np.float32)

    # Even if streaming STT emits volatile "?" during a brief pause, wait the full configured silence_duration_ms
    tm = TurnManager(mode="semantic_vad", server_vad_silence_ms=600)
    tm.feed_audio(speech, partial_transcript="Hey, can you tell me?")
    frames = 0
    committed = False
    for _ in range(45):
        frames += 1
        sigs = tm.feed_audio(silence_frame, partial_transcript="Hey, can you tell me?")
        if any(s.kind == TurnSignalKind.TURN_COMMITTED for s in sigs):
            committed = True
            break
    assert committed and frames >= 30  # >= 600 ms, never cuts off on a brief breath pause!


def test_hard_stop_triggers_immediate_barge_in_while_backchannel_does_not() -> None:
    short_speech = _voiced_speech_signal(0.18, 0.07)
    silence = np.zeros(FRAME_SAMPLES_16K * 38, dtype=np.float32)

    # Hard stop word ("stop") triggers HARD_BARGE_IN immediately
    tm_stop = TurnManager(mode="semantic_vad", backchannel_max_ms=320, barge_in_confirm_ms=240)
    sigs = tm_stop.feed_audio(short_speech, assistant_speaking=True, partial_transcript="stop")
    assert any(s.kind == TurnSignalKind.HARD_BARGE_IN for s in sigs)

    # Short backchannel ("yeah") does NOT trigger HARD_BARGE_IN and emits BACKCHANNEL after silence
    tm_bc = TurnManager(mode="semantic_vad", server_vad_silence_ms=600, backchannel_max_ms=320, barge_in_confirm_ms=240)
    sigs1 = tm_bc.feed_audio(short_speech, assistant_speaking=True, partial_transcript="yeah")
    sigs2 = tm_bc.feed_audio(silence, assistant_speaking=True, partial_transcript="yeah")
    all_sigs = sigs1 + sigs2
    assert not any(s.kind == TurnSignalKind.HARD_BARGE_IN for s in all_sigs)
    assert any(s.kind == TurnSignalKind.BACKCHANNEL for s in all_sigs)

    assert has_hard_stop_phrase("Hold on please")
    assert is_backchannel_phrase("Uh-huh!")
