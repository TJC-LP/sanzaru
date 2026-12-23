# SPDX-License-Identifier: MIT
"""`misread_passages`: words a reading added or dropped, against what respelling may do.

The mishearings are real ones: `gpt-transcribe` on OpenAI readings, 2026-12-23.
"""

import pytest

from sanzaru.audio.verification import misread_passages

pytestmark = [pytest.mark.audio, pytest.mark.unit]


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("The act ends early.", "All right, let me read that script aloud exactly as written. The act ends early."),
        ("The act ends early.", "The act ends early. Is there anything else you need?"),
        # Next to a symbol, where ignoring the gap outright hid the sentence.
        (
            "Run `uv sync` first, then `sanzaru --help`.",
            "Run uv sync first, then Samzaroo dash dash help. Let me read that license text exactly as written for you.",
        ),
        ("今日はとても良い天気ですね。", "Sure, let me read that aloud. 今日はとても良い天気ですね。"),
    ],
)
def test_added_speech(text, heard):
    added, dropped = misread_passages(text, heard)
    assert added and not dropped


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("Welcome back. Today we ship the new version to everyone.", "Welcome back."),
        (
            "Size the per-turn cap from that alone. Doing so truncated 17 of 29 turns mid-sentence.",
            "Size the per-turn cap from that align turn's mid-sentence.",
        ),
        ("Hello there, listeners.", ""),
    ],
)
def test_dropped_speech(text, heard):
    assert misread_passages(text, heard)[1]


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("It's 72°F outside.", "It's 72 degrees Fahrenheit outside."),
        (
            "Visit https://sanzaru.dev/docs?id=4 now.",
            "Visit https colon slash slash sanzaru dot dev slash docs question mark id equals four now.",
        ),
        ("Email rc@example.com today.", "Email rc at example dot com today."),
        ("Call 555-1234-9999 now.", "Call 5 5 5 1 2 3 4 9 9 9 9 now."),
        ("Costs $4,200.50 & up to 15%/yr.", "Costs $4,200.50 and up to 15 percent per year."),
        ("Henry VIII had six wives.", "Henry the Eighth had six wives."),
        ("Saoirse wrote the Sanzaru dev log.", "Sersha wrote the Sansaru DevLog."),
        ("今日はとても良い天気ですね。", "今日はとても良い天気ですね"),
    ],
)
def test_a_respelled_reading_is_not_a_misreading(text, heard):
    assert misread_passages(text, heard) == ([], [])
