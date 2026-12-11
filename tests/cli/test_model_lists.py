# SPDX-License-Identifier: MIT
"""The CLI spells its model lists out as literals so `sanzaru --help` never
imports openai (tests/cli/test_root.py). That makes drift silent: when
eleven_v4 was added to the constants, `--model eleven_v4` stayed a usage error.
"""

import pytest

from sanzaru.audio import constants
from sanzaru.cli import audio as cli_audio


@pytest.mark.unit
def test_elevenlabs_models_match_the_constants():
    assert cli_audio._ELEVENLABS_MODELS == constants.ELEVENLABS_MODELS


@pytest.mark.unit
def test_elevenlabs_default_matches_the_constants():
    assert cli_audio._ELEVENLABS_DEFAULT == constants.DEFAULT_ELEVENLABS_MODEL


@pytest.mark.unit
def test_openai_tts_models_match_the_constants():
    assert cli_audio._TTS_MODELS == constants.OPENAI_TTS_MODELS
    assert cli_audio._TTS_MODELS[0] == constants.DEFAULT_OPENAI_TTS_MODEL


@pytest.mark.unit
def test_openai_voices_and_retired_names_match_the_constants():
    """#112 changed both sets; the retired names must stay accepted at the CLI."""
    from typing import get_args

    assert list(get_args(constants.TTSVoice)) == cli_audio._VOICES
    assert sorted(cli_audio._LEGACY_VOICES) == sorted(constants.LEGACY_OPENAI_VOICES)
    assert list(get_args(constants.LegacyOpenAITTSModel)) == cli_audio._LEGACY_TTS_MODELS


@pytest.mark.unit
def test_every_speech_model_id_main_accepted_still_validates():
    """Before #112 the tool schemas took the SDK's SpeechModel; dropping its dated snapshot was a regression."""
    from typing import get_args

    accepted_before = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15"}
    assert accepted_before <= set(get_args(constants.LegacyOpenAITTSModel))


@pytest.mark.unit
def test_audio_chat_models_match_the_constants():
    """The gpt-4o audio-preview models were retired while the CLI still defaulted to one."""
    assert cli_audio._AUDIO_CHAT_MODELS == constants.AUDIO_CHAT_MODELS
    assert cli_audio._AUDIO_CHAT_MODELS[0] == constants.DEFAULT_AUDIO_CHAT_MODEL


@pytest.mark.unit
def test_video_model_choices_track_the_curated_table():
    """`--model` accepts every curated id (and the default) plus any catalog slug."""
    from sanzaru.cli import video as cli_video
    from sanzaru.video_models import DEFAULT_VIDEO_MODEL, VIDEO_MODEL_IDS

    for model_id in (*VIDEO_MODEL_IDS, DEFAULT_VIDEO_MODEL, "vendor/model/text-to-video"):
        assert cli_video._MODEL.convert(model_id, None, None) == model_id
