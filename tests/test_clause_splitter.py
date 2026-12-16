"""Tests for ClauseSplitter, streaming control tags, pause hints, and spoken normalization."""

from __future__ import annotations

import pytest

from caramel_live.brain.clause_splitter import (
    ClauseSplitter,
    normalize_spoken_text,
    strip_control_tags,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Roll a d20 and 2d6+3 for damage.", "Roll a dee twenty and two dee six plus three for damage."),
        ("Roll d6-1 right now.", "Roll dee six minus one right now."),
        (
            "Upgrade to v0.1.0 or 0.1.0 from v2.5 and v2.",
            "Upgrade to version zero point one point zero or zero point one point zero from version two point five and version two.",
        ),
        ("A V8 engine is loud.", "A V8 engine is loud."),
        (
            "Add 1/2 cup and 3/4 teaspoon, or 1 1/2 cups total.",
            "Add one half cup and three quarters teaspoon, or one and one half cups total.",
        ),
        ("Open 24/7 with 2/3 majority.", "Open twenty four seven with two thirds majority."),
        ("Write C++, C#, F#, and g++ code.", "Write C plus plus, C sharp, F sharp, and g plus plus code."),
        (
            "Runs at 48kHz in 120ms using 16GB at 60fps.",
            "Runs at forty eight kilohertz in one hundred twenty milliseconds using sixteen gigabytes at sixty frames per second.",
        ),
        (
            "It is 72°F outside, or -5°C and -3.14.",
            "It is seventy two degrees Fahrenheit outside, or minus five degrees Celsius and minus three point one four.",
        ),
        (
            "Meet at 3:30 p.m., then check 9:05 am and 00:00.",
            "Meet at three thirty P M, then check nine oh five A M and midnight.",
        ),
        ("Paid $12.50 or $2.5M in 2026 for 1st place.", "Paid twelve dollars and fifty cents or two point five million dollars in twenty twenty six for first place."),
        ("Check [Caramelize](https://github.com/ccheney/caramelize/releases/tag/v0.1.0) now.", "Check Caramelize now."),
        (
            "Visit https://example.com/v0.1.0/my_page#top. Then roll d6!",
            "Visit https://example.com/v0.1.0/my_page#top. Then roll dee six!",
        ),
        (
            "Wait... <p:500> roll a d20 <p:200> for v0.1.0!",
            "Wait... <p:500> roll a dee twenty <p:200> for version zero point one point zero!",
        ),
        ("Keep 12/25/2026 intact as numbers.", "Keep twelve/twenty five/twenty twenty six intact as numbers."),
    ],
)
def test_normalize_spoken_text_edge_cases(raw: str, expected: str) -> None:
    assert normalize_spoken_text(raw) == expected


def test_streaming_pause_and_tone_tags_split_cleanly() -> None:
    splitter = ClauseSplitter()
    tokens = [
        "[exci",
        "ted] Oh, ",
        "I love that! ",
        "<p:",
        "500> Roll a ",
        "d20 for ",
        "v0.1.",
        "0 using ",
        "C# and ",
        "C++. ",
        "[happy] That ",
        "came out ",
        "great today!",
    ]
    clauses = []
    for tok in tokens:
        clauses.extend(splitter.feed(tok))
    clauses.extend(splitter.flush())

    assert len(clauses) >= 2
    assert clauses[0].style == "excited"
    assert clauses[-1].style == "happy"

    all_display = " ".join(c.display_text for c in clauses)
    all_spoken = " ".join(c.spoken_text for c in clauses)
    assert "<p:500>" not in all_display
    assert "[excited]" not in all_display
    assert "[happy]" not in all_display
    assert "<p:500>" in all_spoken
    assert "dee twenty" in all_spoken
    assert "version zero point one point zero" in all_spoken
    assert "C sharp" in all_spoken
    assert "C plus plus" in all_spoken


def test_abbreviations_and_links_do_not_split_prematurely() -> None:
    splitter = ClauseSplitter()
    clauses = splitter.feed("Dr. Smith visited [the docs](https://example.com/a/b) yesterday. ")
    clauses.extend(splitter.flush())
    assert len(clauses) == 1
    assert "Dr. Smith" in clauses[0].display_text
    assert "https://" not in clauses[0].spoken_text
    assert "the docs" in clauses[0].spoken_text


def test_strip_control_tags_preserves_math_comparisons() -> None:
    assert strip_control_tags("[happy] Check 5 < 10 and x <= 5 <p:500> now") == "Check 5 < 10 and x <= 5 now"
