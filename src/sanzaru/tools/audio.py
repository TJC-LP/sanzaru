# SPDX-License-Identifier: MIT
"""Audio tools for sanzaru - Whisper transcription, GPT-4o audio chat, and TTS.

These tools provide MCP interfaces to audio processing capabilities including:
- File management (listing, filtering, sorting)
- Audio processing (conversion, compression)
- Transcription (Whisper, GPT-4o)
- Text-to-speech generation

Migrated from mcp-server-whisper v1.1.0 by Richie Caputo (MIT license).
"""

from typing import Literal

from openai.types import AudioModel, AudioResponseFormat

from ..audio.constants import (
    DEFAULT_AUDIO_CHAT_MODEL,
    AudioChatModel,
    ElevenLabsModel,
    EnhancementType,
    LegacyOpenAITTSModel,
    OpenAITTSModel,
    SortBy,
    SupportedChatWithAudioFormat,
    TTSProviderName,
    TTSVoice,
)
from ..audio.models import AudioProcessingResult, ChatResult, FilePathSupportParams, TranscriptionResult, TTSResult
from ..audio.providers import VoiceSettingsDict
from ..audio.services import AudioService, FileService, TranscriptionService, TTSService

# ==================== FILE MANAGEMENT TOOLS ====================


async def list_audio_files(
    pattern: str | None = None,
    min_size_bytes: int | None = None,
    max_size_bytes: int | None = None,
    min_duration_seconds: float | None = None,
    max_duration_seconds: float | None = None,
    min_modified_time: float | None = None,
    max_modified_time: float | None = None,
    format: str | None = None,
    sort_by: SortBy = SortBy.NAME,
    reverse: bool = False,
) -> list[FilePathSupportParams]:
    """List, filter, and sort audio files with comprehensive options.

    Args:
        pattern: Optional case-insensitive filter — a substring match, or a glob (e.g. "*.mp3") when it contains
            * ? or [. Not a regex: ^ $ | ( ) + and backslash raise ValueError.
        min_size_bytes: Minimum file size in bytes
        max_size_bytes: Maximum file size in bytes
        min_duration_seconds: Minimum audio duration in seconds
        max_duration_seconds: Maximum audio duration in seconds
        min_modified_time: Minimum file modification time (Unix timestamp)
        max_modified_time: Maximum file modification time (Unix timestamp)
        format: Specific audio format to filter by (e.g., 'mp3', 'wav')
        sort_by: Field to sort by (name, size, duration, modified_time, format)
        reverse: Set to true for descending order

    Returns:
        List of FilePathSupportParams with full metadata and model support info
    """
    service = FileService()
    return await service.list_audio_files(
        pattern=pattern,
        min_size_bytes=min_size_bytes,
        max_size_bytes=max_size_bytes,
        min_duration_seconds=min_duration_seconds,
        max_duration_seconds=max_duration_seconds,
        min_modified_time=min_modified_time,
        max_modified_time=max_modified_time,
        format_filter=format,
        sort_by=sort_by,
        reverse=reverse,
    )


async def get_latest_audio() -> FilePathSupportParams:
    """Get the most recently modified audio file with model support info.

    Returns:
        FilePathSupportParams with metadata for the latest audio file
    """
    service = FileService()
    return await service.get_latest_audio_file()


# ==================== AUDIO PROCESSING TOOLS ====================


async def convert_audio(
    input_file_name: str,
    target_format: SupportedChatWithAudioFormat = "mp3",
    output_file_name: str | None = None,
) -> AudioProcessingResult:
    """Convert audio file to supported format (mp3 or wav for GPT-4o compatibility).

    Args:
        input_file_name: Name of the input audio file to process
        target_format: Target audio format (mp3 or wav)
        output_file_name: Optional custom name for output file

    Returns:
        AudioProcessingResult with name of the converted audio file
    """
    service = AudioService()
    return await service.convert_audio(
        input_filename=input_file_name,
        output_filename=output_file_name,
        target_format=target_format,
    )


async def compress_audio(
    input_file_name: str,
    max_mb: int = 25,
    output_file_name: str | None = None,
) -> AudioProcessingResult:
    """Compress audio file if it exceeds size limit.

    Automatically adjusts bitrate to meet target size. Useful for preparing
    files for API upload (25MB limit).

    Args:
        input_file_name: Name of the input audio file to process
        max_mb: Maximum file size in MB (default 25)
        output_file_name: Optional custom name for output file

    Returns:
        AudioProcessingResult with the name of the file that now exists: output_file_name
        when one was given, the input's own name otherwise

    Raises:
        ValueError: If max_mb is out of valid range (1-1000)
    """
    # Validate max_mb parameter
    if not 1 <= max_mb <= 1000:
        raise ValueError(f"max_mb must be between 1 and 1000, got {max_mb}")

    service = AudioService()
    return await service.compress_audio(
        input_filename=input_file_name,
        output_filename=output_file_name,
        max_mb=max_mb,
    )


# ==================== TRANSCRIPTION TOOLS ====================


async def transcribe_audio(
    input_file_name: str,
    model: AudioModel = "gpt-transcribe",
    response_format: AudioResponseFormat = "text",
    prompt: str | None = None,
    timestamp_granularities: list[Literal["word", "segment"]] | None = None,
) -> TranscriptionResult:
    """Transcribe audio using OpenAI Whisper or GPT-4o models.

    Args:
        input_file_name: Name of the input audio file to process
        model: Transcription model: gpt-transcribe (current), or gpt-4o-transcribe,
            gpt-4o-mini-transcribe and whisper-1 (all three shut down 2027-02-26)
        response_format: Response format (text, json, verbose_json, srt, vtt)
        prompt: Optional prompt to guide the transcription
        timestamp_granularities: Optional timestamp granularities (word, segment)

    Returns:
        TranscriptionResult with transcribed text and metadata
    """
    service = TranscriptionService()
    return await service.transcribe_audio(
        filename=input_file_name,
        model=model,
        response_format=response_format,
        prompt=prompt,
        timestamp_granularities=timestamp_granularities,
    )


async def chat_with_audio(
    input_file_name: str,
    model: AudioChatModel = DEFAULT_AUDIO_CHAT_MODEL,
    system_prompt: str | None = None,
    user_prompt: str | None = None,
) -> ChatResult:
    """Interactive audio analysis using OpenAI's audio chat models.

    Have a conversation about audio content, ask questions, analyze tone,
    or extract insights from audio.

    Args:
        input_file_name: Name of the input audio file to process
        model: Audio chat model to use (gpt-audio-1.5 by default)
        system_prompt: Optional system prompt for conversation context
        user_prompt: Optional user prompt with questions or instructions

    Returns:
        ChatResult with conversational response text
    """
    service = TranscriptionService()
    return await service.chat_with_audio(
        filename=input_file_name,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


async def transcribe_with_enhancement(
    input_file_name: str,
    enhancement_type: EnhancementType = "detailed",
    model: AudioModel = "gpt-transcribe",
    response_format: AudioResponseFormat = "text",
    timestamp_granularities: list[Literal["word", "segment"]] | None = None,
) -> TranscriptionResult:
    """Enhanced transcription with specialized templates.

    Enhancement types provide different styles of transcription:
    - detailed: Includes tone, emotion, and background details
    - storytelling: Transforms transcript into narrative form
    - professional: Creates formal, business-appropriate output
    - analytical: Adds analysis of speech patterns and key points

    Args:
        input_file_name: Name of the input audio file to process
        enhancement_type: Type of enhancement to apply
        model: Transcription model to use
        response_format: Response format
        timestamp_granularities: Optional timestamp granularities

    Returns:
        TranscriptionResult with enhanced transcription
    """
    service = TranscriptionService()
    return await service.transcribe_enhanced(
        filename=input_file_name,
        enhancement_type=enhancement_type,
        model=model,
        response_format=response_format,
        timestamp_granularities=timestamp_granularities,
    )


# ==================== TEXT-TO-SPEECH TOOLS ====================


async def create_audio(
    text_prompt: str,
    # None, not the OpenAI defaults: these flow straight into the selected
    # provider's resolve_model/resolve_voice, and OpenAI model and voice names
    # are rejected by (or meaningless to) ElevenLabs.
    model: OpenAITTSModel | ElevenLabsModel | LegacyOpenAITTSModel | None = None,
    voice: TTSVoice | str | None = None,
    instructions: str | None = None,
    speed: float = 1.0,
    output_file_name: str | None = None,
    provider: TTSProviderName = "openai",
    voice_settings: VoiceSettingsDict | None = None,
) -> TTSResult:
    """Generate text-to-speech audio via OpenAI or ElevenLabs.

    Handles texts of any length by splitting into chunks at natural boundaries
    and concatenating the audio; the per-request limit is provider-specific.

    Args:
        text_prompt: Text to convert to speech
        model: TTS model, defaulting to the provider's own default. OpenAI:
            gpt-realtime-2.1-mini (default) or gpt-realtime-2.1, read through the
            Realtime API; the retired speech-endpoint names (gpt-4o-mini-tts,
            tts-1, tts-1-hd) map to the default with a warning. ElevenLabs:
            eleven_v4 (default), eleven_v4_turbo, eleven_v3, eleven_multilingual_v2,
            eleven_flash_v2_5, eleven_turbo_v2_5
        voice: OpenAI named voice (alloy — the default, ash, ballad, coral, echo, sage,
            shimmer, verse, marin, cedar; fable, nova and onyx map to ballad, marin
            and cedar) or an ElevenLabs voice id, which has no default
        instructions: Optional speech-style direction (tonality, accent, etc.).
            OpenAI-only — ElevenLabs ignores it; use inline audio tags such as
            [whispers] in the text with eleven_v4 instead
        speed: Speech speed. 0.25-1.5 on OpenAI, 0.7-1.2 on ElevenLabs, and
            ignored (so refused) by eleven_v3 and v4
        output_file_name: Optional custom name for output file
        provider: "openai" (default) or "elevenlabs"
        voice_settings: ElevenLabs voice tuning (stability, similarity_boost, style,
            use_speaker_boost, speed). Rejected when provider is "openai"

    Returns:
        TTSResult with name of the generated audio file

    Raises:
        ValueError: If a parameter is out of range or not supported by the provider
        RuntimeError: If the selected provider's API key is not configured
    """
    service = TTSService()
    return await service.create_speech(
        text_prompt=text_prompt,
        output_filename=output_file_name,
        model=model,
        voice=voice,
        instructions=instructions,
        speed=speed,
        provider=provider,
        voice_settings=voice_settings,
    )
