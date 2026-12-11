# SPDX-License-Identifier: MIT
"""Constants and enumerations for sanzaru audio features.

Migrated from mcp-server-whisper v1.1.0 by Richie Caputo (MIT license).
"""

from enum import StrEnum
from typing import Literal

from openai.types import AudioModel

# Type Aliases
SupportedChatWithAudioFormat = Literal["mp3", "wav"]
# Every gpt-4o-*-audio-preview model, dated snapshots included, answers 404 on
# /v1/models as of 2026-09-28; these are the audio chat models still served.
# gpt-audio-mini-2025-10-06 shut down on 2026-07-23 and was removed. Every id
# after gpt-audio-1.5 shuts down on 2027-01-20 (OpenAI deprecations page, and
# the shutdown_date GET /v1/models reports): kept working until then, but no
# longer recommended.
AudioChatModel = Literal[
    "gpt-audio-1.5",
    "gpt-audio",
    "gpt-audio-2025-08-28",
    "gpt-audio-mini",
    "gpt-audio-mini-2025-12-15",
]
DEFAULT_AUDIO_CHAT_MODEL: AudioChatModel = "gpt-audio-1.5"
# Sent when the caller gives no question. Note gpt-audio-1.5 tends to wrap its
# answer in a JSON object whatever the prompt; no system prompt, developer
# message, response_format or modalities setting stopped that (measured
# 2026-09-28), so the reply is passed through rather than unwrapped.
DEFAULT_AUDIO_CHAT_PROMPT = "Describe this recording: what is said, how many speakers there are, and the tone."
AUDIO_CHAT_EMPTY_ATTEMPTS = 2
EnhancementType = Literal["detailed", "storytelling", "professional", "analytical"]
# The voices the Realtime API serves (openai 3.60.0 `RealtimeAudioConfigOutput`,
# and the API's own error on 2026-12-09). The retired speech endpoint also had
# fable, nova and onyx; see LEGACY_OPENAI_VOICES.
TTSVoice = Literal["alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar"]

# ---------- TTS providers ----------
TTSProviderName = Literal["openai", "elevenlabs"]
ElevenLabsModel = Literal[
    "eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5"
]

# OpenAI shuts down every /v1/audio/speech model (tts-1, tts-1-hd, gpt-4o-mini-tts
# and its snapshots) on 2027-01-06. The replacement OpenAI names,
# gpt-realtime-2.1-mini, is served only on the Realtime API, so the "openai"
# provider reads text aloud through a Realtime session (#112).
OpenAITTSModel = Literal["gpt-realtime-2.1-mini", "gpt-realtime-2.1"]

DEFAULT_TTS_PROVIDER: TTSProviderName = "openai"
DEFAULT_OPENAI_TTS_MODEL: OpenAITTSModel = "gpt-realtime-2.1-mini"
DEFAULT_OPENAI_VOICE: TTSVoice = "alloy"
DEFAULT_ELEVENLABS_MODEL: ElevenLabsModel = "eleven_v4"

OPENAI_TTS_MODELS: list[OpenAITTSModel] = ["gpt-realtime-2.1-mini", "gpt-realtime-2.1"]
# Kept in the tool schemas so a saved call naming one still validates; the
# provider maps each to DEFAULT_OPENAI_TTS_MODEL with a warning. Every id the
# SDK's SpeechModel listed, so nothing main accepted is refused here.
LegacyOpenAITTSModel = Literal["gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15", "tts-1", "tts-1-hd"]
# Speech-endpoint model names that callers and saved scripts still carry. They
# map to DEFAULT_OPENAI_TTS_MODEL with a warning instead of failing, so an
# existing config keeps rendering. Matched as prefixes to catch dated snapshots
# (gpt-4o-mini-tts-2025-12-15, tts-1-hd-1106).
LEGACY_OPENAI_TTS_MODEL_PREFIXES: tuple[str, ...] = ("gpt-4o-mini-tts", "tts-1")
# Speech-endpoint voices the Realtime API refuses ("Invalid value: 'onyx'",
# 2026-12-09), mapped to the nearest Realtime voice by register so a saved
# podcast script keeps rendering: onyx was the deep male voice, nova the bright
# female one, fable the expressive storyteller.
LEGACY_OPENAI_VOICES: dict[str, TTSVoice] = {"onyx": "cedar", "nova": "marin", "fable": "ballad"}
ELEVENLABS_MODELS: list[ElevenLabsModel] = [
    "eleven_v4",
    "eleven_v4_turbo",
    "eleven_v3",
    "eleven_multilingual_v2",
    "eleven_flash_v2_5",
    "eleven_turbo_v2_5",
]

# Per-request text budget. Ours are deliberately conservative: the split is only
# an upper bound, and over-long requests fail the whole segment. Both v4 models
# accept 10000 (/v1/models, 2026-09-28); half of that, like v3's 3000 of 5000.
ELEVENLABS_MAX_CHARS: dict[ElevenLabsModel, int] = {
    "eleven_v4": 5000,
    "eleven_v4_turbo": 5000,
    "eleven_v3": 3000,
    "eleven_multilingual_v2": 10000,
    "eleven_flash_v2_5": 40000,
    "eleven_turbo_v2_5": 40000,
}

# Concurrent requests allowed in parallel. ElevenLabs caps this per subscription
# tier (Flash/Turbo 4→30, other models 2→15). These are the Free-tier limits:
# verified against a live Free account, 3 concurrent v3 requests returns HTTP 429.
# Paid tiers should raise this with SANZARU_ELEVENLABS_MAX_CONCURRENCY.
# v4 Turbo is *not* in the Flash/Turbo pool: /v1/models puts both v4 models in
# their own "standard_eleven_v4" concurrency group, so it gets the standard cap.
ELEVENLABS_DEFAULT_CONCURRENCY: dict[ElevenLabsModel, int] = {
    "eleven_v4": 2,
    "eleven_v4_turbo": 2,
    "eleven_v3": 2,
    "eleven_multilingual_v2": 2,
    "eleven_flash_v2_5": 4,
    "eleven_turbo_v2_5": 4,
}

# 44.1kHz/128kbps mp3 is available on every tier (192k requires Creator+), and
# mp3 keeps the podcast stitch path's AudioSegment.from_mp3 contract intact.
ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_128"

# ---------- Dialogue rendering ----------
# "segments": one TTS request per segment, joined with explicit silence gaps.
# "dialogue": consecutive turns by one provider go out in a single request so
# the model paces the conversation itself (natural turn-taking, reactions that
# land on the previous line).
PodcastRenderMode = Literal["segments", "dialogue"]
RENDER_MODES: tuple[str, ...] = ("segments", "dialogue")
DEFAULT_RENDER_MODE: PodcastRenderMode = "segments"

# The models /v1/text-to-dialogue accepts (both v4s verified live 2026-09-28).
ELEVENLABS_DIALOGUE_MODELS: frozenset[str] = frozenset({"eleven_v4", "eleven_v4_turbo", "eleven_v3"})

# Per-request budget for the whole conversation, summed over inputs[].text.
# /v1/text-to-dialogue documents 2,000 as the ceiling for reliable generation:
# past it a request "can terminate early in streaming responses", which our
# stream reader cannot tell apart from a complete take — it would ship a
# truncated episode as a success. Not the text-to-speech per-request budget
# (ELEVENLABS_MAX_CHARS), which is far larger. Longer runs are split at turn
# boundaries into several dialogue calls.
ELEVENLABS_DIALOGUE_MAX_CHARS = 2000

# Distinct voices a run needs before batching is worth it. A stretch of turns in
# one voice has no turn-taking for the model to pace, so a dialogue request buys
# nothing and silently drops the pause_after between those paragraph beats. At 2
# this also excludes a lone turn, which would additionally lose its per-speaker
# voice_settings.
MIN_DIALOGUE_SPEAKERS = 2

# ElevenLabs speed lives in voice_settings and has a narrower range than
# OpenAI's. The v3 and v4 models accept a speed and ignore it.
ELEVENLABS_SPEED_RANGE = (0.7, 1.2)
# Realtime `audio.output.speed`, a post-processing step on the rendered audio.
# The speech endpoint took 0.25-4.0; Realtime stops at 1.5 (openai 3.60.0).
OPENAI_SPEED_RANGE = (0.25, 1.5)

# Segments are decoded to this rate before stitching so a mixed-provider episode
# (OpenAI audio is 24kHz, ElevenLabs mp3_44100_128 is 44.1kHz) is deterministic
# regardless of segment order.
PODCAST_TARGET_FRAME_RATE = 44100

# Model Lists (for file support detection)
# Every id after gpt-transcribe shuts down on 2027-02-26. whisper-1 is the one
# whose loss changes behaviour: it is OpenAI's only transcription model with
# timestamps and srt/vtt/verbose_json output, so after that date timing comes
# only from ElevenLabs scribe_v2 (`audio/timing.py`).
TRANSCRIPTION_MODELS: list[AudioModel] = [
    "gpt-transcribe",
    "whisper-1",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe-diarize",
]

AUDIO_CHAT_MODELS: list[AudioChatModel] = [
    "gpt-audio-1.5",
    "gpt-audio",
    "gpt-audio-2025-08-28",
    "gpt-audio-mini",
    "gpt-audio-mini-2025-12-15",
]

# Supported Audio Formats
TRANSCRIBE_AUDIO_FORMATS = {
    ".flac",  # Added FLAC support
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".ogg",  # Added OGG support
    ".wav",
    ".webm",
}

CHAT_WITH_AUDIO_FORMATS = {".mp3", ".wav"}

# Extensions we are willing to hand to ffmpeg/pydub as the *input demuxer*.
#
# pydub selects the demuxer from `format=<ext>`, so taking that from a file's own
# (untrusted) extension is a local-file-inclusion vector: playlist demuxers
# (hls, concat, dash, m3u8) treat the file's *content* as references to other
# local files and decode those into the result (CWE-610).
#
# The rule is "a real, self-contained container", not "a format we transcribe".
# Deriving this from TRANSCRIBE_AUDIO_FORMATS was too narrow and broke the tool
# it was protecting: `convert_audio` exists precisely to turn formats the API
# cannot take into ones it can, and .aac/.opus/.aiff are the reason anyone calls
# it. What matters for the vulnerability is only that the demuxer cannot
# dereference an embedded path.
#
# A *map*, not a set, because an extension is not a demuxer name. ffmpeg has no
# demuxer called `wma`, `mka`, `aif`, `m4b`, `mpga`, `oga` or `opus` — those
# files are read by `asf`, `matroska`, `aiff`, `mov`, `mp3` and `ogg` — so an
# allowlist that passed the extension straight through as `format=` admitted a
# `.wma` and then failed at ffmpeg with "Unknown input format". Names are the
# comma-separated aliases `ffmpeg -demuxers` prints, each verified to load.
AUDIO_DEMUXER_BY_EXTENSION: dict[str, str] = {
    "aac": "aac",
    "aif": "aiff",
    "aifc": "aiff",
    "aiff": "aiff",
    "amr": "amr",
    "au": "au",
    "caf": "caf",
    "flac": "flac",
    "m4a": "m4a",
    "m4b": "mov",
    "mka": "matroska",
    "mov": "mov",
    "mp3": "mp3",
    "mp4": "mp4",
    "mpeg": "mpeg",
    "mpga": "mp3",
    "oga": "ogg",
    "ogg": "ogg",
    "opus": "ogg",
    "wav": "wav",
    "webm": "webm",
    "wma": "asf",
}

#: The extensions of :data:`AUDIO_DEMUXER_BY_EXTENSION` — the membership set
#: for "can this file be handed to ffmpeg at all".
DECODABLE_AUDIO_EXTENSIONS: frozenset[str] = frozenset(AUDIO_DEMUXER_BY_EXTENSION)

#: What a caller may name as a convert/compress *output*. Deliberately the
#: narrow set: an output name is a file this server creates, and there is no
#: reason it should be able to mint a `.json` manifest or an `.html` page that
#: the /media route would then serve (CWE-73/CWE-79).
SAFE_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    ext.lstrip(".") for ext in (TRANSCRIBE_AUDIO_FORMATS | CHAT_WITH_AUDIO_FORMATS)
)


def safe_audio_format(name_or_suffix: str, *, allowed: frozenset[str] | None = None) -> str:
    """Return the ffmpeg format name for an allowlisted audio extension.

    Accepts either a filename (``track.mp3``) or a bare/dotted suffix
    (``mp3`` / ``.mp3``). Raises ``ValueError`` for anything outside `allowed`,
    so a planted playlist file (``evil.hls``, ``evil.concat``) is refused before
    ``AudioSegment.from_file`` can invoke a demuxer that opens other local
    files. The return value is what ``format=`` wants — ``wma`` comes back as
    ``asf``, ``opus`` as ``ogg`` — not the extension that was checked.

    `allowed` defaults to the decodable set, which is the one that matters for
    the demuxer; pass :data:`SAFE_AUDIO_EXTENSIONS` when validating a name this
    server is about to *create*. Consumed by ``AudioProcessor.load_audio_file``
    and the convert/compress services.
    """
    permitted = DECODABLE_AUDIO_EXTENSIONS if allowed is None else allowed
    ext = name_or_suffix.rsplit(".", 1)[-1].lower() if "." in name_or_suffix else name_or_suffix.lower()
    if ext not in permitted:
        raise ValueError(f"unsupported audio format {ext!r}; allowed: {', '.join(sorted(permitted))}")
    return AUDIO_DEMUXER_BY_EXTENSION.get(ext, ext)


# Enhancement Prompts
ENHANCEMENT_PROMPTS: dict[EnhancementType, str] = {
    "detailed": "The following is a detailed transcript that includes all verbal and non-verbal elements. "
    "Background noises are noted in [brackets]. Speech characteristics like [pause], [laughs], and [sighs] "
    "are preserved. Filler words like 'um', 'uh', 'like', and 'you know' are included. "
    "Hello... [deep breath] Let me explain what I mean by that. [background noise] You know, it's like...",
    "storytelling": "The following is a natural conversation with proper punctuation and flow. "
    "Each speaker's words are captured in a new paragraph with emotional context preserved. "
    "Hello! I'm excited to share this story with you. It began on a warm summer morning...",
    "professional": "The following is a clear, professional transcript with proper capitalization and punctuation. "
    "Each sentence is complete and properly structured. Technical terms and acronyms are preserved exactly. "
    "Welcome to today's presentation on the Q4 financial results. Our KPIs show significant growth.",
    "analytical": "The following is a precise technical transcript that preserves speech patterns and terminology. "
    "Note changes in speaking pace, emphasis, and technical terms exactly as spoken. "
    "Preserve specialized vocabulary, acronyms, and technical jargon with high fidelity. "
    "Example: The API endpoint /v1/completions [spoken slowly] accepts JSON payloads "
    "with a maximum token count of 4096 [emphasis on numbers].",
}


class SortBy(StrEnum):
    """Sorting options for audio files."""

    NAME = "name"
    SIZE = "size"
    DURATION = "duration"
    MODIFIED_TIME = "modified_time"
    FORMAT = "format"


# Default Values
DEFAULT_MAX_FILE_SIZE_MB = 25
DEFAULT_TTS_MAX_LENGTH = 4000
DEFAULT_TTS_SAMPLE_RATE = 11025
