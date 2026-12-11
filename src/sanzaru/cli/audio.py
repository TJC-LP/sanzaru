# SPDX-License-Identifier: MIT
"""`sanzaru audio` — transcription, TTS, chat, and audio processing.

All audio operations are synchronous (single API call or local processing);
there is no job id to poll. TTS is `speak` — the `create` verb is reserved
for async jobs. Requires the [audio] extra (pydub, ffmpeg).
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import time
from typing import TYPE_CHECKING, Literal, cast

import anyio
import click

if TYPE_CHECKING:
    from ..audio.models import TranscriptionResult
    from ..audio.timing import Timing

from ._io import (
    OutputPlan,
    PathSession,
    finalize_output,
    install_overrides,
    plan_output,
    prepare_output_path,
    read_content_arg,
    reconcile_output_name,
    resolve_input,
    write_output_bytes,
)
from ._output import EXIT_CONFIG, EXIT_USAGE, aggregate_exit_code, emit, emit_line, error_envelope, success_envelope
from ._runtime import CLIError, _classify, get_state, run_async

_AUDIO_DEP_MESSAGE = "audio commands require optional dependencies — install with: uv pip install 'sanzaru[audio]'"

# Literal lists, not imports from sanzaru.audio.constants: importing sanzaru.cli
# must not pull in openai/pydantic (see tests/cli/test_root.py). Drift from the
# constants is caught by tests/cli/test_model_lists.py instead.
_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar"]
# Retired speech-endpoint names: still accepted, and mapped by the provider with
# a warning (fable->ballad, nova->marin, onyx->cedar; models -> the default).
_LEGACY_VOICES = ["fable", "nova", "onyx"]
_TTS_MODELS = ["gpt-realtime-2.1-mini", "gpt-realtime-2.1"]
_LEGACY_TTS_MODELS = ["gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15", "tts-1", "tts-1-hd"]
_ELEVENLABS_MODELS = [
    "eleven_v4",
    "eleven_v4_turbo",
    "eleven_v3",
    "eleven_multilingual_v2",
    "eleven_flash_v2_5",
    "eleven_turbo_v2_5",
]
_ELEVENLABS_DEFAULT = "eleven_v4"
_PROVIDERS = ["openai", "elevenlabs"]
# Every chat model after gpt-audio-1.5 shuts down 2027-01-20; every transcription
# model except gpt-transcribe and scribe_v2 shuts down 2027-02-26.
_AUDIO_CHAT_MODELS = [
    "gpt-audio-1.5",
    "gpt-audio",
    "gpt-audio-2025-08-28",
    "gpt-audio-mini",
    "gpt-audio-mini-2025-12-15",
]
_TRANSCRIBE_MODELS = ["gpt-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1", "scribe_v2"]
_SCRIBE_MODELS = ["scribe_v2"]
_ENHANCEMENTS = ["detailed", "storytelling", "professional", "analytical"]


def _audio_dep_error(exc: ImportError) -> CLIError:
    return CLIError("config", f"{_AUDIO_DEP_MESSAGE} ({exc})", exit_code=EXIT_CONFIG)


def _with_audio_suffix(plan: OutputPlan, output: str | None, produces: str | None) -> OutputPlan:
    """Reconcile a `-o FILE` with the rule that audio outputs carry an audio extension.

    The tool layer refuses a caller-named output without one — the rule that
    keeps convert/compress/speak from minting a `.json` or `.html` — so
    `-o ./out/episode`, which used to write mp3 bytes to a file called
    `episode`, would otherwise fail as a usage error that names the staging
    file rather than the flag. Where the command knows what it will produce
    (`produces`, e.g. "mp3"), a suffix-less target simply gets that extension;
    where it does not (compress keeps the input's format when nothing needs
    compressing), the caller is told to choose. A wrong extension is reported
    against `-o` here, before any work is billed.
    """
    final = plan.final_name if plan.final_name is not None else plan.filename
    if final is None:  # directory target: the tool names the file itself
        return plan
    from ..audio.constants import SAFE_AUDIO_EXTENSIONS

    suffix = pathlib.PurePath(final).suffix
    if not suffix:
        if produces is None:
            raise CLIError(
                "usage",
                f"-o {output!r}: name the output with an audio extension (e.g. {final}.mp3) or pass a directory. "
                "compress writes mp3 when it re-encodes but keeps the input's own format when the file is "
                "already under --max-mb, so the extension is yours to choose",
                exit_code=EXIT_USAGE,
            )
        suffix = f".{produces}"
        plan = dataclasses.replace(
            plan,
            filename=None if plan.filename is None else plan.filename + suffix,
            final_name=None if plan.final_name is None else plan.final_name + suffix,
        )
    if suffix.lstrip(".").lower() not in SAFE_AUDIO_EXTENSIONS:
        raise CLIError(
            "usage",
            f"-o {output!r}: {suffix!r} is not an audio extension; allowed: {', '.join(sorted(SAFE_AUDIO_EXTENSIONS))}",
            exit_code=EXIT_USAGE,
        )
    return plan


def resolve_tts_model(provider: str, model: str | None) -> str:
    """Pick the TTS model for `provider`, validating any explicit choice.

    `--model` cannot be a click.Choice because the valid set depends on
    `--provider`, so the check lives here and raises the same usage error.
    """
    allowed = _ELEVENLABS_MODELS if provider == "elevenlabs" else _TTS_MODELS
    if model is None:
        return allowed[0]
    if provider != "elevenlabs" and model in _LEGACY_TTS_MODELS:
        return model
    if model not in allowed:
        raise CLIError(
            "usage",
            f"--model {model!r} is not valid for --provider {provider}; choose one of: {', '.join(allowed)}",
            exit_code=EXIT_USAGE,
        )
    return model


def resolve_tts_voice(provider: str, voice: str | None) -> str:
    """Pick the TTS voice for `provider`, validating any explicit choice.

    OpenAI takes a named voice from a fixed set; ElevenLabs takes an opaque
    voice id from the user's library, so it cannot be a click.Choice either.
    """
    if provider == "elevenlabs":
        if not voice or not voice.strip():
            raise CLIError(
                "usage",
                "--voice is required for --provider elevenlabs (an ElevenLabs voice id, e.g. 21m00Tcm4TlvDq8ikWAM)",
                exit_code=EXIT_USAGE,
            )
        return voice.strip()
    if voice is None:
        return "alloy"
    if voice not in _VOICES and voice not in _LEGACY_VOICES:
        raise CLIError(
            "usage",
            f"--voice {voice!r} is not an OpenAI voice; choose one of: {', '.join(_VOICES)}",
            exit_code=EXIT_USAGE,
        )
    return voice


def parse_voice_settings(raw: str | None) -> dict[str, object] | None:
    """Parse the --voice-settings JSON object, or None when not given."""
    if raw is None:
        return None
    import json

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CLIError("usage", f"--voice-settings is not valid JSON: {exc}", exit_code=EXIT_USAGE) from exc
    if not isinstance(parsed, dict):
        raise CLIError("usage", "--voice-settings must be a JSON object", exit_code=EXIT_USAGE)
    return parsed


@click.group()
def audio() -> None:
    """Audio: transcribe, chat, speak (TTS), convert, compress, files.

    All synchronous — results return in one call, no polling.
    """


@audio.command("transcribe")
@click.argument("files", nargs=-1, required=True)
@click.option("--model", type=click.Choice(_TRANSCRIBE_MODELS), default="gpt-transcribe", show_default=True)
@click.option(
    "--format",
    "response_format",
    type=click.Choice(["text", "json", "verbose_json", "srt", "vtt"]),
    default="text",
    show_default=True,
    help="gpt-transcribe and gpt-4o models support text/json only; whisper-1 adds srt/vtt/verbose_json "
    "until it shuts down on 2027-02-26, after which OpenAI offers none of them.",
)
@click.option("--prompt", default=None, help="Guidance prompt (mutually exclusive with --enhance).")
@click.option("--enhance", type=click.Choice(_ENHANCEMENTS), default=None, help="Templated enhancement style.")
@click.option(
    "--timestamps",
    type=click.Choice(["word", "segment"]),
    multiple=True,
    help="scribe_v2 (word only), or whisper-1 + verbose_json until whisper-1 shuts down on 2027-02-26 "
    "(scribe_v2 is then the only timing path); repeatable.",
)
@click.option("--concurrency", type=click.IntRange(1, 16), default=4, show_default=True)
@run_async("audio.transcribe")
async def audio_transcribe(
    files: tuple[str, ...],
    model: str,
    response_format: str,
    prompt: str | None,
    enhance: str | None,
    timestamps: tuple[str, ...],
    concurrency: int,
) -> int:
    """Transcribe audio file(s). Multiple files fan out concurrently (JSONL output)."""
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc
    from openai.types import AudioModel, AudioResponseFormat

    from ..audio.constants import EnhancementType

    if prompt is not None and enhance is not None:
        raise CLIError("usage", "--prompt and --enhance are mutually exclusive", exit_code=EXIT_USAGE)
    if model in _SCRIBE_MODELS and (
        prompt is not None
        or enhance is not None
        or set(timestamps) - {"word"}
        or response_format not in ("text", "json")
    ):
        raise CLIError(
            "usage",
            f"{model} takes no --prompt or --enhance, --format text or json only, and returns word timestamps only",
            exit_code=EXIT_USAGE,
        )

    session = PathSession()
    names = [resolve_input(session, f, "audio", "FILE") for f in files]
    install_overrides(session)

    granularities = cast("list[Literal['word', 'segment']] | None", list(timestamps) or None)
    single = len(names) == 1
    limiter = anyio.CapacityLimiter(concurrency)
    codes: list[int] = []

    async def worker(index: int, name: str) -> None:
        envelope: dict[str, object]
        async with limiter:
            started = time.monotonic()
            try:
                if model in _SCRIBE_MODELS:
                    result = await _transcribe_scribe(name, model)
                elif enhance is not None:
                    result = await audio_tools.transcribe_with_enhancement(
                        input_file_name=name,
                        enhancement_type=cast(EnhancementType, enhance),
                        model=cast(AudioModel, model),
                        response_format=cast(AudioResponseFormat, response_format),
                        timestamp_granularities=granularities,
                    )
                else:
                    result = await audio_tools.transcribe_audio(
                        input_file_name=name,
                        model=cast(AudioModel, model),
                        response_format=cast(AudioResponseFormat, response_format),
                        prompt=prompt,
                        timestamp_granularities=granularities,
                    )
                code, envelope = (
                    0,
                    success_envelope(
                        "audio.transcribe",
                        result.model_dump(mode="json", exclude_none=True),
                        elapsed_s=time.monotonic() - started,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 — batch siblings must keep going
                error = _classify(exc)
                code, envelope = (
                    error.exit_code,
                    error_envelope("audio.transcribe", error.error_type, str(error), extra=error.extra),
                )
        envelope["input"] = {"index": index, "file": name}
        codes.append(code)
        if single:
            emit(envelope)
        else:
            emit_line(envelope)

    async with anyio.create_task_group() as tg:
        for index, name in enumerate(names):
            tg.start_soon(worker, index, name)

    return aggregate_exit_code(codes)


@audio.command("chat")
@click.argument("file")
@click.option(
    "--model",
    type=click.Choice(_AUDIO_CHAT_MODELS),
    default=_AUDIO_CHAT_MODELS[0],
    show_default=True,
    help="Audio chat model. Every one but gpt-audio-1.5 shuts down on 2027-01-20.",
)
@click.option("--system", "system_prompt", default=None, help="System prompt for context.")
@click.option("--prompt", "user_prompt", default=None, help="Question/instructions about the audio.")
@run_async("audio.chat")
async def audio_chat(file: str, model: str, system_prompt: str | None, user_prompt: str | None) -> int:
    """Ask questions about audio content (GPT-4o audio models)."""
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc
    from ..audio.constants import AudioChatModel

    session = PathSession()
    name = resolve_input(session, file, "audio", "FILE")
    install_overrides(session)

    result = await audio_tools.chat_with_audio(
        input_file_name=name,
        model=cast(AudioChatModel, model),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    emit(success_envelope("audio.chat", result.model_dump(mode="json")))
    return 0


async def _transcribe_scribe(name: str, model: str) -> TranscriptionResult:
    """Transcribe one library file with ElevenLabs Scribe, word times included."""
    from ..audio.models import TranscriptionResult
    from ..audio.timing import transcribe_scribe
    from ..storage import get_storage

    audio_bytes = await get_storage().read("audio", name)
    timing = await transcribe_scribe(audio_bytes, name, model)
    return TranscriptionResult(
        text=timing.text,
        words=[{"word": word.text, "start": word.start, "end": word.end} for word in timing.words],
    )


def prepare_timing(path: str) -> pathlib.Path:
    """Check a timing destination and the ElevenLabs client before anything is paid for.

    Forced alignment runs after the render, so a missing key or an unusable
    path found then would come after the TTS bill.
    """
    from ..config import get_elevenlabs_client

    target = prepare_output_path(path)
    try:
        get_elevenlabs_client()
    except (RuntimeError, ImportError) as exc:
        raise CLIError("config", f"--timestamps needs ElevenLabs: {exc}", exit_code=EXIT_CONFIG) from exc
    return target


def write_timing(target: pathlib.Path, timing: Timing) -> str:
    """Write `timing` as JSON to `target` without following a link; return its absolute path."""
    data = (timing.model_dump_json(indent=2, exclude_none=True) + "\n").encode()
    write_output_bytes(target, data)
    return os.path.abspath(target)


def timing_failed(exc: Exception, audio_path: str) -> CLIError:
    """The render is paid for and on disk; report the alignment error with where the audio is."""
    error = exc if isinstance(exc, CLIError) else _classify(exc)
    return CLIError(
        error.error_type,
        f"timing failed: {error} The audio was still written and is at {audio_path}.",
        exit_code=error.exit_code,
        extra={**(error.extra or {}), "file": {"path": audio_path}},
    )


def timing_summary(timing: Timing, path: str) -> dict[str, object]:
    """The envelope's `timestamps` entry: where the timing went and how much it covers."""
    summary: dict[str, object] = {"path": path, "source": timing.source, "words": len(timing.words)}
    if timing.words:
        summary["first_word_start"] = timing.words[0].start
        summary["last_word_end"] = timing.words[-1].end
    if timing.loss is not None:
        summary["loss"] = timing.loss
    return summary


@audio.command("align")
@click.argument("file")
@click.argument("text")
@click.option("-o", "--output", default=None, help="Also write the timing JSON to this local file.")
@run_async("audio.align")
async def audio_align(file: str, text: str, output: str | None) -> int:
    """Word start and end times for FILE, which speaks TEXT (ElevenLabs forced alignment).

    \b
    TEXT is inline, @file, or - (stdin): what the audio says, in order. Inline
    audio tags such as [whispers] are removed before alignment. Needs
    ELEVENLABS_API_KEY. Times are seconds from the start of FILE.
    Example: sanzaru audio align narration.mp3 @script.txt -o words.json
    """
    from ..audio.timing import align
    from ..storage import get_storage

    session = PathSession()
    name = resolve_input(session, file, "audio", "FILE")
    install_overrides(session)
    text_content = read_content_arg(text, "TEXT")
    target = prepare_output_path(output) if output is not None else None

    started = time.monotonic()
    audio_bytes = await get_storage().read("audio", name)
    try:
        timing = await align(audio_bytes, name, text_content)
    except ValueError as exc:
        raise CLIError("usage", str(exc), exit_code=EXIT_USAGE) from exc
    payload: dict[str, object] = timing.model_dump(mode="json", exclude_none=True)
    if target is not None:
        payload["file"] = {"path": write_timing(target, timing)}
    emit(success_envelope("audio.align", payload, elapsed_s=time.monotonic() - started))
    return 0


@audio.command("speak")
@click.argument("text")
@click.option("--provider", type=click.Choice(_PROVIDERS), default="openai", show_default=True)
@click.option(
    "--model",
    default=None,
    help=f"openai: {', '.join(_TTS_MODELS)} [default: {_TTS_MODELS[0]}]  |  "
    f"elevenlabs: {', '.join(_ELEVENLABS_MODELS)} [default: {_ELEVENLABS_DEFAULT}]",
)
@click.option(
    "--voice",
    default=None,
    help=f"openai: {', '.join(_VOICES)} [default: alloy]  |  elevenlabs: a voice id (required)",
)
@click.option("--instructions", default=None, help="Speech style: tonality, accent, pacing (OpenAI only).")
@click.option(
    "--speed",
    type=click.FloatRange(0.25, 1.5),
    default=1.0,
    show_default=True,
    help="openai: 0.25-1.5  |  elevenlabs: 0.7-1.2 (refused on v3/v4, which ignore it)",
)
@click.option(
    "--voice-settings",
    default=None,
    help='ElevenLabs voice tuning as JSON, e.g. \'{"stability":0.5,"similarity_boost":0.8}\'.',
)
@click.option(
    "-o",
    "--output",
    default=None,
    help="Output file or directory (default: media dir). A FILE without an extension gets .mp3.",
)
@click.option(
    "--timestamps",
    "timestamps_path",
    default=None,
    metavar="FILE",
    help="Write word start and end times for the rendered file to this local JSON file "
    "(ElevenLabs forced alignment; needs ELEVENLABS_API_KEY with either provider).",
)
@click.pass_context
@run_async("audio.speak")
async def audio_speak(
    ctx: click.Context,
    text: str,
    provider: str,
    model: str | None,
    voice: str | None,
    instructions: str | None,
    speed: float,
    voice_settings: str | None,
    output: str | None,
    timestamps_path: str | None,
) -> int:
    """Text-to-speech. TEXT is inline, @file, or - (stdin); long text auto-chunks.

    \b
    OpenAI notes: speech is read by gpt-realtime-2.1-mini on the Realtime API (OpenAI
    shuts down its speech-endpoint models on 2027-01-06), and needs ffmpeg to encode mp3.
    --speed is 0.25-1.5, and the old voices fable, nova and onyx map to ballad, marin and
    cedar.
    \b
    ElevenLabs notes: --voice is a voice id from your library, --speed must be
    0.7-1.2 (and v3/v4 models ignore it, so it is refused), and --instructions is ignored —
    use inline audio tags such as [whispers] in the text instead.
    """
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc
    from ..audio.constants import OpenAITTSModel, TTSProviderName, TTSVoice
    from ..audio.providers import VoiceSettingsDict

    resolved_model = resolve_tts_model(provider, model)
    resolved_voice = resolve_tts_voice(provider, voice)
    settings = parse_voice_settings(voice_settings)

    state = get_state(ctx)
    text_content = read_content_arg(text, "TEXT")
    session = PathSession()
    plan = _with_audio_suffix(plan_output(session, output, "audio", quiet=state.quiet), output, "mp3")
    install_overrides(session)
    timing_target = prepare_timing(timestamps_path) if timestamps_path is not None else None

    started = time.monotonic()
    result = await audio_tools.create_audio(
        text_prompt=text_content,
        model=cast(OpenAITTSModel, resolved_model),
        voice=cast(TTSVoice, resolved_voice),
        instructions=instructions,
        speed=speed,
        output_file_name=plan.filename,
        provider=cast(TTSProviderName, provider),
        voice_settings=cast(VoiceSettingsDict, settings) if settings is not None else None,
    )
    audio_bytes: bytes | None = None
    if timing_target is not None:
        from ..storage import get_storage

        audio_bytes = await get_storage().read("audio", result.output_file)
    final_path = await finalize_output(session, plan, result.output_file)
    payload: dict[str, object] = result.model_dump(mode="json")
    payload["file"] = {"path": final_path}
    if timing_target is not None and audio_bytes is not None:
        from ..audio.timing import align

        try:
            timing = await align(audio_bytes, result.output_file, text_content)
            payload["timestamps"] = timing_summary(timing, write_timing(timing_target, timing))
        except Exception as exc:
            raise timing_failed(exc, final_path) from exc
    reconcile_output_name(payload, final_path)
    emit(success_envelope("audio.speak", payload, elapsed_s=time.monotonic() - started))
    return 0


@audio.command("convert")
@click.argument("file")
@click.option("--to", "target_format", type=click.Choice(["mp3", "wav"]), default="mp3", show_default=True)
@click.option(
    "-o",
    "--output",
    default=None,
    help="Output file or directory (default: alongside input). A FILE without an extension gets .<to>.",
)
@click.pass_context
@run_async("audio.convert")
async def audio_convert(ctx: click.Context, file: str, target_format: str, output: str | None) -> int:
    """Convert audio to mp3/wav (GPT-4o-compatible formats)."""
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc

    state = get_state(ctx)
    session = PathSession()
    name = resolve_input(session, file, "audio", "FILE")
    plan = _with_audio_suffix(plan_output(session, output, "audio", quiet=state.quiet), output, target_format)
    install_overrides(session)

    result = await audio_tools.convert_audio(
        input_file_name=name,
        target_format=cast(Literal["mp3", "wav"], target_format),
        output_file_name=plan.filename,
    )
    final_path = await finalize_output(session, plan, result.output_file)
    payload: dict[str, object] = result.model_dump(mode="json")
    payload["file"] = {"path": final_path}
    reconcile_output_name(payload, final_path)
    emit(success_envelope("audio.convert", payload))
    return 0


@audio.command("compress")
@click.argument("file")
@click.option("--max-mb", type=click.IntRange(1, 1000), default=25, show_default=True)
@click.option(
    "-o",
    "--output",
    default=None,
    help="Output file or directory (default: alongside input). A FILE must carry an audio extension.",
)
@click.pass_context
@run_async("audio.compress")
async def audio_compress(ctx: click.Context, file: str, max_mb: int, output: str | None) -> int:
    """Compress audio under a size budget (e.g. the 25MB transcription limit)."""
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc

    state = get_state(ctx)
    session = PathSession()
    name = resolve_input(session, file, "audio", "FILE")
    plan = _with_audio_suffix(plan_output(session, output, "audio", quiet=state.quiet), output, None)
    install_overrides(session)

    result = await audio_tools.compress_audio(input_file_name=name, max_mb=max_mb, output_file_name=plan.filename)
    final_path = await finalize_output(session, plan, result.output_file)
    payload: dict[str, object] = result.model_dump(mode="json")
    payload["file"] = {"path": final_path}
    reconcile_output_name(payload, final_path)
    emit(success_envelope("audio.compress", payload))
    return 0


@audio.command("files")
@click.option(
    "--pattern",
    default=None,
    help='Case-insensitive substring or glob filter on file names, e.g. "*.mp3" (not a regex).',
)
@click.option("--format", "format_filter", default=None, help='Filter by format, e.g. "mp3".')
@click.option("--min-size", type=int, default=None, help="Minimum size in bytes.")
@click.option("--max-size", type=int, default=None, help="Maximum size in bytes.")
@click.option("--min-duration", type=float, default=None, help="Minimum duration in seconds.")
@click.option("--max-duration", type=float, default=None, help="Maximum duration in seconds.")
@click.option(
    "--sort",
    "sort_by",
    type=click.Choice(["name", "size", "duration", "modified_time", "format"]),
    default="name",
    show_default=True,
)
@click.option("--reverse", is_flag=True, help="Descending order.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--latest", is_flag=True, help="Print only the most recently modified file.")
@run_async("audio.files")
async def audio_files(
    pattern: str | None,
    format_filter: str | None,
    min_size: int | None,
    max_size: int | None,
    min_duration: float | None,
    max_duration: float | None,
    sort_by: str,
    reverse: bool,
    limit: int,
    latest: bool,
) -> int:
    """List audio files in the media dir with metadata + model support."""
    try:
        from ..tools import audio as audio_tools
    except ImportError as exc:
        raise _audio_dep_error(exc) from exc
    from ..audio.constants import SortBy

    if latest:
        newest = await audio_tools.get_latest_audio()
        emit(success_envelope("audio.files", newest.model_dump(mode="json", exclude_none=True)))
        return 0

    results = await audio_tools.list_audio_files(
        pattern=pattern,
        min_size_bytes=min_size,
        max_size_bytes=max_size,
        min_duration_seconds=min_duration,
        max_duration_seconds=max_duration,
        format=format_filter,
        sort_by=SortBy(sort_by),
        reverse=reverse,
    )
    payload = {
        "data": [item.model_dump(mode="json", exclude_none=True) for item in results[:limit]],
        "total": len(results),
    }
    emit(success_envelope("audio.files", payload))
    return 0
