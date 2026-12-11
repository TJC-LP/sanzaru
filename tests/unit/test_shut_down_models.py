# SPDX-License-Identifier: MIT
"""Models OpenAI has shut down stay out of every choice list and recommendation (#114).

A shut-down id in a tool description or skill steers the calling model into a
request the API rejects, so the text the model reads is checked as well as the
allowlists. `scripts/check_openai_models.py` is the live counterpart: it asks
GET /v1/models which ids are gone or have a shutdown date.
"""

from pathlib import Path
from typing import get_args

import pytest

from sanzaru import descriptions
from sanzaru.audio import constants
from sanzaru.cli import audio as cli_audio
from sanzaru.image_models import _CAPABILITIES

# id -> the date OpenAI shut it down
SHUT_DOWN = {
    "dall-e-2": "2026-05-12",
    "dall-e-3": "2026-05-12",
    "gpt-audio-mini-2025-10-06": "2026-07-23",
    "gpt-image-1": "2026-10-23",
    "gpt-image-1.5": "2026-12-01",
    "gpt-image-1-mini": "2026-12-01",
    "chatgpt-image-latest": "2026-12-01",
}

PLUGIN_SKILLS = Path(__file__).resolve().parents[2] / "plugin" / "skills"


@pytest.mark.unit
@pytest.mark.parametrize("model", sorted(SHUT_DOWN))
def test_no_choice_list_offers_a_shut_down_model(model):
    offered = [
        *constants.AUDIO_CHAT_MODELS,
        *get_args(constants.AudioChatModel),  # chat_with_audio's MCP enum
        *constants.TRANSCRIPTION_MODELS,
        *cli_audio._AUDIO_CHAT_MODELS,
        *cli_audio._TRANSCRIBE_MODELS,
        *_CAPABILITIES,
    ]
    assert model not in offered


@pytest.mark.unit
def test_tool_descriptions_only_name_shut_down_image_models_to_say_they_are_gone():
    """The one sentence allowed to name them is the one that says the API rejects them."""
    for name in dir(descriptions):
        if name.startswith("__"):
            continue  # __file__ is a path, and worktree paths carry branch names
        text = getattr(descriptions, name)
        if not isinstance(text, str):
            continue
        for line in text.splitlines():
            if any(model in line for model in SHUT_DOWN):
                assert "shut down" in line, f"{name}: {line.strip()}"


@pytest.mark.unit
@pytest.mark.skipif(not PLUGIN_SKILLS.is_dir(), reason="plugin skills are not shipped in the wheel")
def test_skills_never_mention_a_shut_down_model():
    for path in PLUGIN_SKILLS.rglob("*.md"):
        text = path.read_text()
        for model in SHUT_DOWN:
            assert model not in text, f"{path.relative_to(PLUGIN_SKILLS)} names {model}"
