# SPDX-License-Identifier: MIT
"""sanzaru MCP Server - Unified MCP server for OpenAI multimodal APIs.

This module initializes the MCPServer instance and conditionally registers tools
based on installed optional dependencies (video, audio, image).

Business logic is organized into submodules under tools/.
"""

import argparse
import contextlib
import functools
import importlib.metadata
import importlib.resources
import ipaddress
import os
import secrets
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Literal, ParamSpec, TypeVar, cast

from mcp.server.apps import Apps, ResourceCsp
from mcp.server.extension import Extension
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.server.mcpserver.utilities.types import Image
from mcp.server.transport_security import TransportSecurityMiddleware, TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from mcp.types import ToolAnnotations
from mcp_types import (
    Annotations,
    Completion,
    CompletionArgument,
    CompletionContext,
    PromptReference,
    ResourceTemplateReference,
)
from openai.types.responses.tool_param import ImageGeneration
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import DEFAULT_IMAGE_EDIT_MODEL, DEFAULT_IMAGE_MODEL, logger
from .descriptions import SERVER_INSTRUCTIONS, TASKS_INSTRUCTIONS
from .dotenv_loader import load_local_dotenv
from .exceptions import ConfigurationError, TTSAPIError, describe_failure, leaf_errors
from .features import (
    check_audio_available,
    check_image_available,
    check_tasks_enabled,
    check_video_available,
    check_video_generation_available,
)
from .higgsfield.errors import HiggsfieldAPIError
from .image_models import ImageQuality
from .mainline_models import DEFAULT_MAINLINE_MODEL, MainlineModel
from .mcp_skills import Skills, load_skills, skill_resources
from .mcp_tasks.extension import TASKS_EXTENSION, BackgroundRunner, TaskRoute, Tasks
from .storage.factory import get_storage
from .tools.media_viewer import MEDIA_TYPE_TO_PATH_TYPE
from .user_context import UserContext, UserContextRequiredError, reset_user_context, set_user_context
from .video_models import AspectRatio as ReferenceAspectRatio

# Tool annotation presets (MCP 2025-03-26+)
READ_ONLY_OPEN = ToolAnnotations(read_only_hint=True, open_world_hint=True)
READ_ONLY_CLOSED = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE_OPEN = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)
WRITE_OPEN_IDEMPOTENT = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
)
WRITE_CLOSED = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
# cancel_video: a second call on a canceled job fails, but the job stays canceled — idempotent per MCP spec
DESTRUCTIVE_OPEN = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=True
)


_P = ParamSpec("_P")
_R = TypeVar("_R")

#: Failures a tool raises on purpose, whose text is written for the model to read
#: and act on. Anything else is a crash and is logged with its traceback here,
#: because the SDK only logs crashes it sees as crashes.
_ANTICIPATED_TOOL_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    LookupError,
    OSError,
    RuntimeError,
    HiggsfieldAPIError,
    TTSAPIError,
)


def _llm_facing(fn: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Let a tool's exception text reach the model, as it did under mcp 1.x.

    mcp 2.x forwards only `ToolError` messages to the client; every other
    exception becomes the bare text "Error executing tool <name>" and its
    message stays in the server log. sanzaru's tools raise `ValueError` for
    the model's benefit ("File not found: x.mp4", "not a valid OpenAI resource
    id", the path-traversal refusals), so without this the model is told a
    tool failed and nothing about why. `MCPError` and `ToolError` pass through
    untouched: the first is a deliberate protocol error, the second already
    carries its message.
    """

    @functools.wraps(fn)
    async def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return await fn(*args, **kwargs)
        except (MCPError, ToolError):
            raise
        except Exception as exc:
            if not all(isinstance(leaf, _ANTICIPATED_TOOL_ERRORS) for leaf in leaf_errors(exc)):
                logger.exception("Tool %s crashed", fn.__name__)
            raise ToolError(describe_failure(exc)) from exc

    return wrapper


# ==================== MEDIA VIEWER (MCP APPS EXTENSION) ====================
# Registered through the SDK's Apps extension rather than as a plain resource plus
# `_meta.ui` stamps, so the server advertises `io.modelcontextprotocol/ui` in its
# capabilities — protocol 2026-07-28 hosts negotiate the extension instead of
# sniffing tool metadata. MCPServer consumes an extension when it is constructed,
# which is why this block precedes `mcp` below.
MEDIA_VIEWER_URI = "ui://sanzaru/media-viewer.html"

_apps = Apps()
_apps.add_html_resource(
    MEDIA_VIEWER_URI,
    importlib.resources.files("sanzaru").joinpath("app/media-viewer/dist/mcp-app.html").read_text(encoding="utf-8"),
    name="media-viewer",
    description="Interactive player for sanzaru's video, audio and image files.",
    # The viewer assembles media into a Blob URL rendered by native <video>, <audio>
    # and <img> elements; strict hosts route those through the CSP resource
    # directive, so `blob:` has to be declared or nothing plays.
    csp=ResourceCsp(resource_domains=["blob:"]),
    prefers_border=True,
)

# The resource is always registered (the HTML is bundled); the tools need a media path.
if check_video_available() or check_audio_available() or check_image_available():
    from .descriptions import VIEW_MEDIA
    from .tools import media_viewer

    @_apps.tool(resource_uri=MEDIA_VIEWER_URI, description=VIEW_MEDIA, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def view_media(
        media_type: Literal["video", "audio", "image"],
        filename: str,
    ):
        return await media_viewer.view_media(media_type, filename)

    @_apps.tool(
        resource_uri=MEDIA_VIEWER_URI,
        visibility=["app"],
        description="Internal tool used by the MCP App media viewer to fetch base64-encoded chunks of media data. Do not call directly — use view_media instead.",  # noqa: E501
        annotations=READ_ONLY_CLOSED,
    )
    @_llm_facing
    async def _get_media_data(
        media_type: Literal["video", "audio", "image"],
        filename: str,
        offset: int = 0,
        chunk_size: int = 2097152,
    ):
        return await media_viewer.get_media_data(media_type, filename, offset, chunk_size)

    logger.info("Media viewer tools registered (2 tools)")


# ==================== MCP TASKS (OPT-IN: SANZARU_TASKS=1) ====================
# SEP-2663 on the SDK's generic Extension API; the full design is in mcp_tasks/extension.py.
# A route exists only where its tool is registered, so each group sits behind the same
# check as the tools themselves: a routed name the server does not serve must still get
# the SDK's unknown-tool error, not a task (and a stray record) first.
# tests/integration/test_mcp_tasks.py pins TASK_ROUTES to the registered tools.
#
# Only work that takes minutes is routed. A client returns from a task call at once and may
# hand over the result only when asked, so generate_image, edit_image, create_audio and the
# transcription tools stay inline: they usually finish within the turn, and Claude Code
# moves any call past two minutes to the background by itself.
TASK_ROUTES: dict[str, TaskRoute] = {}

#: The background-routed tools, filled in where they are defined (below the MCPServer).
_BACKGROUND_TOOLS: dict[str, Tool] = {}
#: Per background tool: raises if these schema-valid arguments would be refused before any work.
_ARGUMENT_CHECKS: dict[str, Callable[[Mapping[str, object]], None]] = {}


def _starts_background_work(name: str) -> Callable[[Mapping[str, object]], bool]:
    """Whether a call to a background tool would start real work, judged as the SDK judges it.

    False for arguments the schema or the tool refuses, and for a dry run: all answer at
    once, so the caller gets that answer inline instead of a task to wait on.
    """

    def starts_work(arguments: Mapping[str, object]) -> bool:
        try:
            validated = _BACKGROUND_TOOLS[name].fn_metadata.validate_arguments(dict(arguments))
            if name in _ARGUMENT_CHECKS:
                _ARGUMENT_CHECKS[name](validated)
        except Exception:  # noqa: BLE001 - the inline call raises the same error, and words it
            return False
        return not getattr(validated.get("brief"), "dry_run", False)

    return starts_work


if check_video_generation_available():
    # Provider-backed: the job id is the task; nothing runs in this process.
    TASK_ROUTES |= {
        "create_video": TaskRoute("video", "video", poll_interval_ms=10_000),
        "edit_video": TaskRoute("video", "video", poll_interval_ms=10_000),
        "extend_video": TaskRoute("video", "video", poll_interval_ms=10_000),
    }
if check_image_available():
    TASK_ROUTES |= {
        "create_image": TaskRoute("image", "reference", poll_interval_ms=3_000),
    }
if check_audio_available():
    TASK_ROUTES |= {
        # Background: no provider job exists, so the server runs the call itself.
        name: TaskRoute("background", "audio", interval, _starts_background_work(name))
        for name, interval in (("generate_podcast", 5_000), ("simulate_podcast", 10_000))
    }

TASKS_ENABLED = check_tasks_enabled()
_task_runner = BackgroundRunner()

# ==================== SKILLS OVER MCP (SEP-2640) ====================
# Always on: static package data served as `skill://` resources plus skills/list and
# skills/get. A client without the extension just sees a few extra resources.
SKILLS = load_skills()

_extensions: list[Extension] = [_apps, Skills(SKILLS)]
if TASKS_ENABLED:
    _extensions.append(Tasks(TASK_ROUTES, _task_runner))
    logger.info("MCP tasks enabled (%s)", TASKS_EXTENSION)


@contextlib.asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncIterator[dict[str, object]]:
    # Entered once per server run (stdio) or per HTTP app (not per request, in mcp
    # 2.x), so the runner's task group outlives the requests that start the work.
    async with _task_runner.running():
        yield {}


# Transport configuration (stateless HTTP, Host/Origin policy) is not server state in
# mcp 2.x: it is passed to `streamable_http_app()` / `run()` per call. See build_http_app.
# `version` is stamped into every 2026-07-28 result's `_meta` serverInfo, so report the
# installed package version rather than the SDK's empty default.
mcp = MCPServer(
    "sanzaru",
    version=importlib.metadata.version("sanzaru"),
    instructions=SERVER_INSTRUCTIONS + (TASKS_INSTRUCTIONS if TASKS_ENABLED else ""),
    extensions=_extensions,
    lifespan=_lifespan if TASKS_ENABLED else None,
)

for _skill_resource in skill_resources(SKILLS):
    mcp.add_resource(_skill_resource)
logger.info("Skills served over MCP: %s", ", ".join(skill.name for skill in SKILLS))


# ==================== VIDEO TOOLS (CONDITIONAL) ====================
# Local video tools need only the video directory; generation also needs a
# Higgsfield key. Without HF_KEY the generation tools are simply absent — an
# absent tool is clearer to a model than one that always fails.
if check_video_available():
    from .descriptions import INSPECT_VIDEO_FRAME, LIST_LOCAL_VIDEOS
    from .tools import inspect as inspect_video_tools
    from .tools import video

    @mcp.tool(description=INSPECT_VIDEO_FRAME, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def inspect_video_frame(
        filename: str,
        frames: int = inspect_video_tools.DEFAULT_FRAMES,
        timestamps: list[float] | None = None,
        max_dimension: int = inspect_video_tools.DEFAULT_FRAME_LONG_EDGE,
    ) -> list[Image | str]:
        return await inspect_video_tools.inspect_video_frame(filename, frames, timestamps, max_dimension)

    @mcp.tool(description=LIST_LOCAL_VIDEOS, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def list_local_videos(
        pattern: str | None = None,
        file_type: Literal["mp4", "webm", "mov", "all"] = "all",
        sort_by: Literal["name", "size", "modified"] = "modified",
        order: Literal["asc", "desc"] = "desc",
        limit: int = 50,
    ):
        return await video.list_local_videos(pattern, file_type, sort_by, order, limit)

    logger.info("Local video tools registered (2 tools)")

if check_video_generation_available():
    from .descriptions import (
        CANCEL_VIDEO,
        CREATE_VIDEO,
        DOWNLOAD_VIDEO,
        EDIT_VIDEO,
        EXTEND_VIDEO,
        GET_VIDEO_STATUS,
    )
    from .tools import video
    from .video_models import DEFAULT_VIDEO_MODEL, AspectRatio, Resolution

    @mcp.tool(description=CREATE_VIDEO, annotations=WRITE_OPEN)
    @_llm_facing
    async def create_video(
        prompt: str,
        model: str = DEFAULT_VIDEO_MODEL,
        duration: int | None = None,
        aspect_ratio: AspectRatio | None = None,
        resolution: Resolution | None = None,
        audio: bool | None = None,
        reference_image: str | None = None,
        end_image: str | None = None,
        extra: dict[str, object] | None = None,
        max_cost_usd: float | None = None,
        dry_run: bool = False,
    ):
        return await video.create_video(
            prompt,
            model,
            duration,
            aspect_ratio,
            resolution,
            audio,
            reference_image,
            end_image,
            extra,
            max_cost_usd,
            dry_run,
        )

    @mcp.tool(description=EDIT_VIDEO, annotations=WRITE_OPEN)
    @_llm_facing
    async def edit_video(
        prompt: str,
        source_video: str,
        model: str = DEFAULT_VIDEO_MODEL,
        resolution: Resolution | None = None,
        audio: bool | None = None,
        reference_images: list[str] | None = None,
        extra: dict[str, object] | None = None,
        max_cost_usd: float | None = None,
        dry_run: bool = False,
    ):
        return await video.edit_video(
            prompt, source_video, model, resolution, audio, reference_images, extra, max_cost_usd, dry_run
        )

    @mcp.tool(description=EXTEND_VIDEO, annotations=WRITE_OPEN)
    @_llm_facing
    async def extend_video(
        prompt: str,
        source_video: str,
        duration: int | None = None,
        model: str = DEFAULT_VIDEO_MODEL,
        resolution: Resolution | None = None,
        audio: bool | None = None,
        reference_images: list[str] | None = None,
        extra: dict[str, object] | None = None,
        max_cost_usd: float | None = None,
        dry_run: bool = False,
    ):
        return await video.extend_video(
            prompt, source_video, duration, model, resolution, audio, reference_images, extra, max_cost_usd, dry_run
        )

    @mcp.tool(description=GET_VIDEO_STATUS, annotations=READ_ONLY_OPEN)
    @_llm_facing
    async def get_video_status(video_id: str):
        return await video.get_video_status(video_id)

    @mcp.tool(description=DOWNLOAD_VIDEO, annotations=WRITE_OPEN_IDEMPOTENT)
    @_llm_facing
    async def download_video(video_id: str, filename: str | None = None):
        return await video.download_video(video_id, filename)

    @mcp.tool(description=CANCEL_VIDEO, annotations=DESTRUCTIVE_OPEN)
    @_llm_facing
    async def cancel_video(video_id: str):
        return await video.cancel_video(video_id)

    logger.info("Video generation tools registered (6 tools, Higgsfield)")


# ==================== IMAGE TOOLS (CONDITIONAL) ====================
if check_image_available():
    from .descriptions import (
        CREATE_IMAGE,
        DOWNLOAD_IMAGE,
        EDIT_IMAGE,
        GENERATE_IMAGE,
        GET_IMAGE_STATUS,
        INSPECT_IMAGE,
        LIST_REFERENCE_IMAGES,
        PREPARE_REFERENCE_IMAGE,
    )
    from .tools import image, images_api, reference
    from .tools import inspect as inspect_tools
    from .tools.images_api import ImageSize
    from .tools.inspect import ImageFormat

    @mcp.tool(description=INSPECT_IMAGE, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def inspect_image(
        filename: str,
        max_dimension: int = inspect_tools.DEFAULT_LONG_EDGE,
        region: list[int] | None = None,
        image_format: ImageFormat = "png",
    ) -> list[Image | str]:
        # The return annotation is load-bearing: the SDK renders content blocks
        # only when it declares them, and dumps the value as JSON text otherwise
        # — which would hand the model a base64 string instead of a picture.
        return await inspect_tools.inspect_image(filename, max_dimension, region, image_format)

    @mcp.tool(description=LIST_REFERENCE_IMAGES, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def list_reference_images(
        pattern: str | None = None,
        file_type: Literal["jpeg", "png", "webp", "all"] = "all",
        sort_by: Literal["name", "size", "modified"] = "modified",
        order: Literal["asc", "desc"] = "desc",
        limit: int = 50,
    ):
        return await reference.list_reference_images(pattern, file_type, sort_by, order, limit)

    @mcp.tool(description=PREPARE_REFERENCE_IMAGE, annotations=WRITE_CLOSED)
    @_llm_facing
    async def prepare_reference_image(
        input_filename: str,
        aspect_ratio: ReferenceAspectRatio | None = None,
        size: str | None = None,
        output_filename: str | None = None,
        resize_mode: Literal["crop", "pad", "rescale"] = "crop",
    ):
        return await reference.prepare_reference_image(input_filename, aspect_ratio, size, output_filename, resize_mode)

    @mcp.tool(description=CREATE_IMAGE, annotations=WRITE_OPEN)
    @_llm_facing
    async def create_image(
        prompt: str,
        model: MainlineModel = DEFAULT_MAINLINE_MODEL,
        tool_config: ImageGeneration | None = None,
        previous_response_id: str | None = None,
        input_images: list[str] | None = None,
        mask_filename: str | None = None,
        filename: str | None = None,
    ):
        return await image.create_image(
            prompt, model, tool_config, previous_response_id, input_images, mask_filename, filename
        )

    @mcp.tool(description=GET_IMAGE_STATUS, annotations=READ_ONLY_OPEN)
    @_llm_facing
    async def get_image_status(response_id: str):
        return await image.get_image_status(response_id)

    @mcp.tool(description=DOWNLOAD_IMAGE, annotations=WRITE_OPEN_IDEMPOTENT)
    @_llm_facing
    async def download_image(response_id: str, filename: str | None = None):
        return await image.download_image(response_id, filename)

    # Images API tools (synchronous, blocks until done). `model` is typed as
    # str so callers can pass new models (like gpt-image-2) ahead of SDK type
    # updates. Size options live in `ImageSize` (imported above) — single
    # source of truth in `tools/images_api.py`.

    @mcp.tool(description=GENERATE_IMAGE, annotations=WRITE_OPEN)
    @_llm_facing
    async def generate_image(
        prompt: str,
        model: str = DEFAULT_IMAGE_MODEL,
        size: ImageSize = "auto",
        quality: ImageQuality = "auto",
        background: Literal["auto", "transparent", "opaque"] = "auto",
        output_format: Literal["png", "jpeg", "webp"] = "png",
        moderation: Literal["auto", "low"] = "auto",
        filename: str | None = None,
    ):
        return await images_api.generate_image(
            prompt, model, size, quality, background, output_format, moderation, filename
        )

    @mcp.tool(description=EDIT_IMAGE, annotations=WRITE_OPEN)
    @_llm_facing
    async def edit_image(
        prompt: str,
        input_images: list[str],
        model: str = DEFAULT_IMAGE_EDIT_MODEL,
        mask_filename: str | None = None,
        size: ImageSize = "auto",
        quality: ImageQuality = "auto",
        background: Literal["auto", "transparent", "opaque"] = "auto",
        output_format: Literal["png", "jpeg", "webp"] = "png",
        input_fidelity: Literal["high", "low"] | None = None,
        filename: str | None = None,
    ):
        return await images_api.edit_image(
            prompt,
            input_images,
            model,
            mask_filename,
            size,
            quality,
            background,
            output_format,
            input_fidelity,
            filename,
        )

    logger.info("Image tools registered (7 tools)")


# ==================== AUDIO TOOLS (CONDITIONAL) ====================
if check_audio_available():
    from openai.types import AudioModel, AudioResponseFormat

    from .audio.constants import (
        DEFAULT_AUDIO_CHAT_MODEL,
        AudioChatModel,
        ElevenLabsModel,
        EnhancementType,
        LegacyOpenAITTSModel,
        OpenAITTSModel,
        SortBy,
        TTSProviderName,
        TTSVoice,
    )
    from .audio.providers import VoiceSettingsDict
    from .audio.realtime.types import Filename
    from .descriptions import (
        CHAT_WITH_AUDIO,
        COMPRESS_AUDIO,
        CONVERT_AUDIO,
        CREATE_AUDIO,
        GENERATE_PODCAST,
        GET_LATEST_AUDIO,
        LIST_AUDIO_FILES,
        SIMULATE_PODCAST,
        TRANSCRIBE_AUDIO,
        TRANSCRIBE_WITH_ENHANCEMENT,
    )
    from .tools import audio, podcast
    from .tools import simulate_podcast as simulate

    @mcp.tool(description=LIST_AUDIO_FILES, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def list_audio_files(
        pattern: str | None = None,
        min_size_bytes: int | None = None,
        max_size_bytes: int | None = None,
        min_duration_seconds: float | None = None,
        max_duration_seconds: float | None = None,
        min_modified_time: float | None = None,
        max_modified_time: float | None = None,
        format: str | None = None,
        sort_by: Literal["name", "size", "duration", "modified_time", "format"] = "name",
        reverse: bool = False,
    ):
        return await audio.list_audio_files(
            pattern=pattern,
            min_size_bytes=min_size_bytes,
            max_size_bytes=max_size_bytes,
            min_duration_seconds=min_duration_seconds,
            max_duration_seconds=max_duration_seconds,
            min_modified_time=min_modified_time,
            max_modified_time=max_modified_time,
            format=format,
            sort_by=SortBy(sort_by),
            reverse=reverse,
        )

    @mcp.tool(description=GET_LATEST_AUDIO, annotations=READ_ONLY_CLOSED)
    @_llm_facing
    async def get_latest_audio():
        return await audio.get_latest_audio()

    @mcp.tool(description=CONVERT_AUDIO, annotations=WRITE_CLOSED)
    @_llm_facing
    async def convert_audio(input_path: str, output_format: Literal["mp3", "wav"]):
        return await audio.convert_audio(input_path, output_format)

    @mcp.tool(description=COMPRESS_AUDIO, annotations=WRITE_CLOSED)
    @_llm_facing
    async def compress_audio(input_path: str, max_mb: int = 25, output_filename: str | None = None):
        return await audio.compress_audio(input_path, max_mb, output_filename)

    @mcp.tool(description=TRANSCRIBE_AUDIO, annotations=READ_ONLY_OPEN)
    @_llm_facing
    async def transcribe_audio(
        file_path: str,
        model: AudioModel = "gpt-transcribe",
        response_format: AudioResponseFormat = "text",
        prompt: str | None = None,
        timestamp_granularities: list[Literal["word", "segment"]] | None = None,
    ):
        return await audio.transcribe_audio(file_path, model, response_format, prompt, timestamp_granularities)

    @mcp.tool(description=CHAT_WITH_AUDIO, annotations=READ_ONLY_OPEN)
    @_llm_facing
    async def chat_with_audio(
        file_path: str,
        model: AudioChatModel = DEFAULT_AUDIO_CHAT_MODEL,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ):
        return await audio.chat_with_audio(file_path, model, system_prompt, user_prompt)

    @mcp.tool(description=TRANSCRIBE_WITH_ENHANCEMENT, annotations=READ_ONLY_OPEN)
    @_llm_facing
    async def transcribe_with_enhancement(
        file_path: str,
        enhancement_type: EnhancementType = "detailed",
        model: AudioModel = "gpt-transcribe",
    ):
        return await audio.transcribe_with_enhancement(file_path, enhancement_type, model)

    @mcp.tool(description=CREATE_AUDIO, annotations=WRITE_OPEN)
    @_llm_facing
    async def create_audio(
        text_prompt: str,
        # None so each provider resolves its own default — hardcoding the OpenAI
        # pair here made provider="elevenlabs" unreachable from MCP.
        model: OpenAITTSModel | ElevenLabsModel | LegacyOpenAITTSModel | None = None,
        voice: TTSVoice | str | None = None,
        instructions: str | None = None,
        speed: float = 1.0,
        output_filename: str | None = None,
        provider: TTSProviderName = "openai",
        voice_settings: VoiceSettingsDict | None = None,
    ):
        return await audio.create_audio(
            text_prompt=text_prompt,
            model=model,
            voice=voice,
            instructions=instructions,
            speed=speed,
            output_file_name=output_filename,
            provider=provider,
            voice_settings=voice_settings,
        )

    @mcp.tool(description=GENERATE_PODCAST, annotations=WRITE_OPEN)
    @_llm_facing
    async def generate_podcast(
        script: podcast.PodcastScript,
        # None, like create_audio: each speaker's provider resolves its own default.
        model: OpenAITTSModel | ElevenLabsModel | LegacyOpenAITTSModel | None = None,
        provider: TTSProviderName = "openai",
        # `Filename`, not `str`: the same constraint SimulationBrief.filename
        # carries, so a path is refused by the schema before an episode is
        # synthesized rather than by storage after it is paid for.
        output_filename: Filename | None = None,
        verify: bool = False,
    ):
        return await podcast.generate_podcast(
            script, model=model, provider=provider, filename=output_filename, verify=verify
        )

    @mcp.tool(description=SIMULATE_PODCAST, annotations=WRITE_OPEN)
    @_llm_facing
    async def simulate_podcast(brief: simulate.SimulationBrief, details: bool = False):
        # No on_progress: MCP has no stderr channel to stream it to, and the
        # result already carries per-act summaries.
        result = await simulate.simulate_podcast(brief)
        # A dry run keeps its rundown inline: passing it back is how that plan gets recorded.
        return result if details or result.dry_run else await simulate.summarize_result(result)

    def _check_podcast(arguments: Mapping[str, object]) -> None:
        call = {"model": None, "provider": "openai", "output_filename": None, **arguments}
        podcast.check_podcast_request(
            cast("podcast.PodcastScript", call["script"]),
            model=cast("str | None", call["model"]),
            provider=cast("TTSProviderName", call["provider"]),
            filename=cast("str | None", call["output_filename"]),
        )

    # simulate_podcast needs none: SimulationBrief's own validators are its checks.
    _ARGUMENT_CHECKS["generate_podcast"] = _check_podcast

    _BACKGROUND_TOOLS |= {
        "generate_podcast": Tool.from_function(generate_podcast),
        "simulate_podcast": Tool.from_function(simulate_podcast),
    }

    logger.info("Audio tools registered (10 tools)")


# ==================== JOB WAITING (CONDITIONAL) ====================
# One blocking call in place of a model-driven poll loop over get_*_status.
# Registered whenever there is a job-producing tool to wait on.
if check_video_generation_available() or check_image_available():
    from .descriptions import WAIT_FOR
    from .tools import wait as wait_tools

    @mcp.tool(description=WAIT_FOR, annotations=WRITE_OPEN_IDEMPOTENT)
    @_llm_facing
    async def wait_for(
        ids: list[str],
        ctx: Context,
        timeout: float = wait_tools.DEFAULT_WAIT_TIMEOUT,
        download: bool = False,
    ):
        # Every poll becomes a progress notification: that is what keeps a
        # client's idle timer from aborting a wait that legitimately runs long.
        async def report(settled: int, total: int, message: str) -> None:
            await ctx.report_progress(settled, total, message)

        return await wait_tools.wait_for(ids, timeout=timeout, download=download, on_progress=report)

    logger.info("Job wait tool registered (1 tool)")


# ==================== MEDIA RESOURCES (CONDITIONAL) ====================
# Templates rather than one resource per file. The SDK's resource listing reads a
# static registry with no cursor, so per-file resources would be both a snapshot
# taken at import time and an unbounded array on every resources/list; discovery
# goes through completion instead. Full rationale in media_resources.
_RESOURCE_MEDIA: tuple[str, ...] = tuple(
    media
    for media, available in (
        ("image", check_image_available()),
        ("video", check_video_available()),
        ("audio", check_audio_available()),
    )
    if available
)

_RESOURCE_EXAMPLE_EXT = {"image": "png", "video": "mp4", "audio": "mp3"}


def _register_media_template(media: str) -> None:
    """Register `sanzaru://<media>/{filename}`.

    A closure per media type so each template gets its own read callable: a loop
    variable captured directly would leave every template reading whichever
    media type the loop happened to finish on.
    """

    @mcp.resource(
        media_resources.template_uri(media),
        name=f"{media}-file",
        title=f"Generated {media} file",
        description=(
            f"A {media} file from this server's media directory, addressable by name — "
            f"{media_resources.URI_SCHEME}://{media}/my_{media}.{_RESOURCE_EXAMPLE_EXT[media]}. "
            f"Type part of a filename to complete it."
        ),
        # One template covers several formats and the protocol binds the MIME type
        # to the template, not the file, so the honest answer is "binary" — the
        # same fallback the /media route uses for an unrecognised extension.
        # Leaving it unset is NOT equivalent: the SDK defaults to text/plain,
        # which would label a PNG as text. The URI carries the real extension.
        mime_type="application/octet-stream",
        # audience=["user"], not the assistant: this surface exists so a person
        # can attach their own renders. The model reads media through the
        # inspect_* tools, which downscale for vision instead of shipping the file.
        annotations=Annotations(audience=["user"]),
    )
    async def read_media_resource(filename: str) -> bytes:
        try:
            return await media_resources.read_media(media, filename)
        except ValueError as exc:
            # The SDK hides ordinary exception messages. ResourceError keeps
            # expected refusals and their recovery instructions visible.
            raise ResourceError(str(exc)) from exc


if _RESOURCE_MEDIA:
    from . import media_resources

    for _media in _RESOURCE_MEDIA:
        _register_media_template(_media)

    @mcp.completion()
    async def complete_media_filename(
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        context: CompletionContext | None,
    ) -> Completion | None:
        """Filename completions for the media templates.

        This is what replaces enumerating the backend: the filter runs here and
        the client receives at most a hundred matches for what has been typed.
        Returning None leaves any other completion handler's business alone.
        """
        if not isinstance(ref, ResourceTemplateReference) or argument.name != "filename":
            return None
        media = media_resources.media_for_template_uri(ref.uri)
        if media is None or media not in _RESOURCE_MEDIA:
            return None
        return await media_resources.complete_media_filename_for(media, argument.value)


# ==================== HTTP TRANSPORT SECURITY ====================
# Everything below applies to HTTP mode only. stdio is a single trusted client
# on a pipe and is unaffected.

#: Bearer token required on /mcp and /media when set.
HTTP_TOKEN_ENV = "SANZARU_HTTP_TOKEN"
#: Escape hatch for operators who terminate authentication in front of us
#: (a reverse proxy, a service mesh). Without it a non-loopback bind refuses
#: to start unauthenticated rather than silently serving the whole toolset.
ALLOW_UNAUTH_ENV = "SANZARU_ALLOW_UNAUTHENTICATED_HTTP"
#: Header carrying the proxy-verified caller identity for multi-tenant
#: deployments (Databricks Apps injects `x-forwarded-email`). Unset, no header
#: is trusted at all — see `identity_header_name`.
IDENTITY_HEADER_ENV = "SANZARU_IDENTITY_HEADER"
#: Comma-separated Host values a non-loopback deployment answers to
#: (`sanzaru.example.com`, `sanzaru.example.com:*`). Keeps the SDK's DNS-rebinding
#: check *on* off-loopback, where the auto-generated allowlist would otherwise
#: reject the deployment's real hostname. Required by the unauthenticated hatch.
ALLOWED_HOSTS_ENV = "SANZARU_ALLOWED_HOSTS"
#: Comma-separated Origin values, when the ones derived from the hosts
#: (`http://` and `https://` of each) are not what the browser client sends.
ALLOWED_ORIGINS_ENV = "SANZARU_ALLOWED_ORIGINS"

#: Exit status for a refused HTTP configuration — the same code docs/cli.md
#: reserves for configuration errors, so `sanzaru serve` fails the way every
#: other subcommand does. Not imported from cli._output: the server must not
#: depend on the CLI package (the dependency runs the other way, lazily).
EXIT_CONFIG = 3

_TRUTHY = ("1", "true", "yes")

#: The SDK's own loopback policy — what `streamable_http_app()` applies to /mcp
#: when handed no policy and a loopback host. Spelled out here so `/media` can
#: apply the identical rule in a bare mount, where nothing ever calls
#: `build_http_app`, and so a loopback bind restores exactly this object.
_LOOPBACK_TRANSPORT_SECURITY = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
    allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
)

#: The Host/Origin policy in force for this process. `build_http_app` derives it
#: from the bind address and hands the same object to the SDK for /mcp; `/media`
#: reads it at request time. mcp 2.x keeps no server-level copy (the policy is a
#: `streamable_http_app()` argument), so this module holds the one both routes share.
_transport_security: TransportSecuritySettings | None = _LOOPBACK_TRANSPORT_SECURITY


def current_transport_security() -> TransportSecuritySettings | None:
    """The Host/Origin policy `/mcp` and `/media` are currently enforcing."""
    return _transport_security


#: Content types /media is willing to emit. Anything else is served as an
#: opaque download: the route used to hand back `mimetypes.guess_type()` of a
#: caller-chosen name, so any stored file named `x.html` became an executable
#: document in the server's own origin — the one origin the SDK's rebinding
#: allowlist trusts, which put same-origin POSTs to /mcp within reach of a
#: stored payload (CWE-79).
_MEDIA_CONTENT_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

#: Sent on every /media response. `nosniff` stops content sniffing from
#: promoting an octet-stream back to HTML, `attachment` keeps the browser from
#: rendering it inline at all, and the sandbox CSP neuters script even if some
#: future change reintroduces an executable content type.
_MEDIA_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Disposition": "attachment",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}


def http_auth_token() -> str | None:
    """The configured bearer token, or None when HTTP auth is disabled."""
    token = os.environ.get(HTTP_TOKEN_ENV, "").strip()
    return token or None


def identity_header_name() -> str | None:
    """The header trusted for caller identity, or None when none is.

    Explicitly opt-in — there is no default header. The value is only
    trustworthy behind a proxy that both injects it and strips any
    client-supplied copy, and whether such a proxy exists is a fact about the
    deployment that only the operator knows. Defaulting to `x-forwarded-email`
    trusted that header everywhere: on a direct-exposed Databricks-backed
    server, any client holding the bearer token could choose an arbitrary
    tenant namespace by writing the header themselves, and a corporate proxy
    that injects it unasked silently re-pathed a single-tenant deployment's
    files into per-user prefixes.
    """
    return os.environ.get(IDENTITY_HEADER_ENV, "").strip().lower() or None


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _env_list(name: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


def _is_loopback(host: str) -> bool:
    """Whether `host` can only be reached from this machine.

    The whole 127/8 range and every spelling of IPv6 loopback count, not just
    the four literals a tuple would name — `127.0.0.2` is as local as
    `127.0.0.1`. Anything unparsable (a hostname other than localhost) is
    treated as reachable, which is the failure direction that requires a token.
    """
    candidate = host.strip().strip("[]")
    if candidate.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def _authorized(headers: Headers, token: str) -> bool:
    """Constant-time check of an `Authorization: Bearer <token>` header.

    Compared as bytes, not str. `secrets.compare_digest` refuses str operands
    that are not pure ASCII, and Starlette decodes raw header bytes as latin-1 —
    so a header of `Bearer \\xff` raised TypeError out of the auth path and came
    back as a 500 (the error middleware sits outside this one) instead of a 401.
    A non-ASCII `SANZARU_HTTP_TOKEN` was worse still: every single request 500ed.
    """
    supplied = headers.get("authorization", "")
    scheme, _, value = supplied.partition(" ")
    if scheme.lower() != "bearer":
        return False
    # latin-1 to encode, because that is the inverse of Starlette's decode: it
    # recovers the exact bytes the client put on the wire, which is what a UTF-8
    # token has to be compared against. Encoding as UTF-8 here would re-encode
    # already-mangled text and never match a non-ASCII token.
    return secrets.compare_digest(value.strip().encode("latin-1", "replace"), token.encode("utf-8"))


async def _refuse(
    scope: Scope, receive: Receive, send: Send, *, status: int, reason: str, headers: dict[str, str] | None = None
) -> None:
    """Deliver a refusal on whatever kind of connection this is.

    A websocket scope cannot carry an HTTP response; closing with 1008 (policy
    violation) before the handshake is accepted is what makes the server answer
    403 instead of upgrading.
    """
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008, "reason": reason})
        return
    await Response(content=reason, status_code=status, headers=headers)(scope, receive, send)


def _unauthorized() -> Response:
    return Response(content="Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"})


class BearerTokenMiddleware:
    """Require a bearer token on every request that is not the lifespan.

    The SDK's DNS-rebinding allowlist is not authentication: a direct network
    attacker sets `Host: 127.0.0.1:8000` themselves and matches it. Once the
    port is reachable, nothing else distinguished the operator from anyone else
    — every tool, including paid generation and `delete_video`, was callable by
    a single unauthenticated POST (CWE-306).

    Only `lifespan` passes through unchecked. The guard used to read
    `!= "http"`, which also waved websocket scopes past the check — latent while
    nothing registers a websocket route, and silently live the day something does.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if not _authorized(Headers(scope=scope), self._token):
            await _refuse(
                scope, receive, send, status=401, reason="Unauthorized", headers={"WWW-Authenticate": "Bearer"}
            )
            return
        await self._app(scope, receive, send)


class UserContextMiddleware:
    """Bind the proxy-supplied identity to the request's context variable.

    The Databricks backend prefixes every path with the caller's slug, but
    nothing ever populated the contextvar it reads, so every tenant of a shared
    deployment resolved to the one shared namespace while the README promised
    isolation (CWE-862). This is the missing half.

    The header is only trustworthy because a proxy injects it *and* strips any
    client-supplied copy — the same assumption Databricks Apps documents. That
    is why this middleware is opt-in: it is only installed when
    `SANZARU_IDENTITY_HEADER` is explicitly set, so trusting a header is an
    operator's statement that such a proxy exists. A header nobody strips is a
    header anyone can set.

    The header must appear **exactly once**, or the request is refused with 400.
    The common misconfiguration is a proxy that *appends* its copy instead of
    replacing the client's, and then the two copies arrive in client-then-proxy
    order — `Headers.get()` returns the first, so the client picked the tenant.
    Taking the last copy instead would only hold while the proxy appends rather
    than prepends, which is a fact about someone else's configuration; refusing
    is the only reading that cannot be wrong. Binding no identity is not an
    option either: without `SANZARU_REQUIRE_USER_CONTEXT` that silently drops the
    request into the shared root, the exact failure this middleware exists to end.
    A malformed value is refused on the same reasoning — the header is the proxy's
    word, and a proxy that emits garbage is a broken proxy, not an anonymous caller.
    """

    def __init__(self, app: ASGIApp, header: str) -> None:
        self._app = app
        self._header = header

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return

        values = Headers(scope=scope).getlist(self._header)
        if len(values) > 1:
            logger.warning(
                "Refusing a request carrying %d copies of the identity header %s — the proxy "
                "must replace a client-supplied copy, not append to it",
                len(values),
                self._header,
            )
            await _refuse(scope, receive, send, status=400, reason="Ambiguous identity header")
            return

        ctx: UserContext | None = None
        email = values[0].strip() if values else ""
        if email:
            try:
                ctx = UserContext(email=email)
            except ValueError:
                logger.warning("Refusing a request with a malformed identity header %s", self._header)
                await _refuse(scope, receive, send, status=400, reason="Malformed identity header")
                return

        token = set_user_context(ctx)
        try:
            await self._app(scope, receive, send)
        finally:
            reset_user_context(token)


def _media_guard() -> TransportSecurityMiddleware:
    """Host/Origin policy for /media — deliberately the same object /mcp uses.

    The SDK appends `custom_route` handlers straight onto the Starlette app,
    outside the middleware that guards the streamable-HTTP endpoint, so this
    route answered requests with any Host header at all. A rebound browser page
    could read the whole media library through it while /mcp rejected the same
    request (CWE-346).

    Read at *request* time on purpose: `build_http_app` replaces the module's
    policy with the bind-appropriate one, and binding it at import would freeze
    the loopback allowlist.
    """
    return TransportSecurityMiddleware(_transport_security)


# Custom HTTP route for direct media serving (functional in HTTP mode)
@mcp.custom_route("/media/{media_type}/{filename:path}", methods=["GET"])
async def serve_media(request: Request) -> Response:
    """Serve media files directly over HTTP — no base64 overhead."""
    # Same rebinding policy as /mcp, applied by hand because custom routes sit
    # outside the SDK's middleware stack.
    rejected = await _media_guard().validate_request(request)
    if rejected is not None:
        return rejected

    # And the same credential. The route is registered on the app unconditionally,
    # so it cannot rely on the token middleware that only wraps HTTP mode.
    token = http_auth_token()
    if token is not None and not _authorized(request.headers, token):
        return _unauthorized()

    media_type = request.path_params["media_type"]
    filename = request.path_params["filename"]  # Path traversal protection handled by storage backend

    path_type = MEDIA_TYPE_TO_PATH_TYPE.get(media_type)
    if path_type is None:
        return Response(content="Invalid media type", status_code=400)

    storage = get_storage()
    try:
        data = await storage.read(path_type, filename)
    except (FileNotFoundError, ValueError):
        return Response(content="Not found", status_code=404)
    except UserContextRequiredError:
        # SANZARU_REQUIRE_USER_CONTEXT with no identity on the request. A refusal
        # to resolve a namespace is a 403, not a crash — uncaught it reached the
        # error middleware as a 500 with a traceback. Caught by name, not as
        # PermissionError: the backend raises a RuntimeError subclass precisely
        # so a filesystem EACCES is never mistaken for the identity refusal.
        return Response(content="Forbidden", status_code=403)

    suffix = os.path.splitext(filename)[1].lower()
    content_type = _MEDIA_CONTENT_TYPES.get(suffix, "application/octet-stream")

    return Response(content=data, media_type=content_type, headers=dict(_MEDIA_SECURITY_HEADERS))


# ==================== SERVER ENTRYPOINT ====================
def run_server(transport: Literal["stdio", "http"] = "stdio", host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the MCP server on the given transport.

    Tools are registered conditionally based on installed optional dependencies:
    - video: Higgsfield video generation (no extra deps; needs HF_KEY)
    - audio: Whisper transcription, GPT-4o audio, TTS (requires pydub, ffmpeg-python)
    - image: GPT Vision image generation and reference management (requires pillow)

    Install with: uv add "sanzaru[video,audio,image]" or any combination.

    Paths are validated lazily at runtime when tools are called.

    Transport options:
    - stdio (default): Standard I/O for Claude Desktop and MCP clients
    - http: Stateless HTTP streaming for web clients and remote access
    """
    # Log enabled features
    enabled = []
    if check_video_available():
        enabled.append("video")
    if check_audio_available():
        enabled.append("audio")
    if check_image_available():
        enabled.append("image")

    if enabled:
        logger.info(f"Enabled features: {', '.join(enabled)}")
    else:
        logger.warning("No features enabled - install optional dependencies with: uv add 'sanzaru[all]'")

    # Run server with selected transport
    if transport == "http":
        _run_http(host=host, port=port)
    else:
        logger.info("Starting sanzaru MCP server over stdio")
        mcp.run()


def _derived_origins(hosts: list[str]) -> list[str]:
    """`http://` and `https://` of every allowed host, wildcard ports preserved."""
    return [f"{scheme}://{host}" for host in hosts for scheme in ("http", "https")]


def _transport_security_for(host: str, *, authenticated: bool) -> TransportSecuritySettings | None:
    """The Host/Origin policy for a bind address.

    Loopback keeps the SDK's own allowlist (`127.0.0.1:*`, `localhost:*`,
    `[::1]:*` — wildcard ports, so a non-default `--port` is fine).

    Off loopback that allowlist would reject the deployment's real hostname, and
    the SDK offers no wildcard host, so the operator has to name the hosts with
    `SANZARU_ALLOWED_HOSTS` to keep the check on. When they do, Origin validation
    stays on with it: a browser sets Origin itself and a page cannot forge it, so
    unlike Host it is a control that holds against a rebound page. When they do
    not, and a bearer token is configured, the token is the control and the
    check is switched off rather than left rejecting everything. Without a
    token, the check is all there is, so the unauthenticated hatch refuses to
    run without an allowlist — the unauthenticated path must not also be the
    least-protected one.
    """
    if _is_loopback(host):
        return _LOOPBACK_TRANSPORT_SECURITY

    hosts = _env_list(ALLOWED_HOSTS_ENV)
    if hosts:
        origins = _env_list(ALLOWED_ORIGINS_ENV) or _derived_origins(hosts)
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=hosts, allowed_origins=origins
        )
    if not authenticated:
        raise ConfigurationError(
            f"Refusing to serve {host} unauthenticated without a Host allowlist.\n"
            f"{ALLOW_UNAUTH_ENV} turns off the bearer token, and off loopback the DNS-rebinding "
            f"check cannot run without knowing the deployment's hostnames — set {ALLOWED_HOSTS_ENV} "
            f"to the Host values clients send (e.g. 'sanzaru.example.com,sanzaru.example.com:*'), "
            f"or set {HTTP_TOKEN_ENV} instead."
        )
    logger.info(
        "Host/Origin validation is off for %s — the bearer token is the control. Set %s to turn it back on.",
        host,
        ALLOWED_HOSTS_ENV,
    )
    return TransportSecuritySettings(enable_dns_rebinding_protection=False)


def build_http_app(*, host: str = "127.0.0.1", port: int = 8000) -> Starlette:
    """The authenticated Starlette app `sanzaru --transport http` serves.

    This is the one artifact to mount or hand to your own ASGI server: it
    carries the bearer-token middleware, the identity middleware, the /media
    route and the bind-appropriate Host/Origin policy. `mcp.streamable_http_app()`
    alone carries none of the first two — /mcp on it is the pre-fix, wide-open
    transport (finding 07), which is exactly what this repo's own production
    snippet used to hand out.

    `host` and `port` are the address you are going to bind; the token and
    Host/Origin policy are derived from `host`, so pass the real one. Safe to
    call more than once: mcp 2.x builds a fresh session manager per call, with
    the stateless flag and security policy passed in rather than read from
    server settings.

    Raises `ConfigurationError` when the bind would be unsafe: a non-loopback
    address with neither `SANZARU_HTTP_TOKEN` nor `SANZARU_ALLOW_UNAUTHENTICATED_HTTP`,
    or the hatch without `SANZARU_ALLOWED_HOSTS`.
    """
    token = http_auth_token()
    loopback = _is_loopback(host)

    if token is None and not loopback:
        if not _env_flag(ALLOW_UNAUTH_ENV):
            raise ConfigurationError(
                f"Refusing to serve {host}:{port} without authentication.\n"
                f"Set {HTTP_TOKEN_ENV} to a secret value and send it as "
                f"'Authorization: Bearer <token>', or set {ALLOW_UNAUTH_ENV}=1 if "
                f"a proxy in front of sanzaru already authenticates every request."
            )
        logger.warning(
            "Serving %s:%d with NO authentication because %s is set — every MCP tool "
            "and every media file is exposed to anyone who can reach this port.",
            host,
            port,
            ALLOW_UNAUTH_ENV,
        )

    global _transport_security
    _transport_security = _transport_security_for(host, authenticated=token is not None)

    # Stateless HTTP: no session ids, all state lives in OpenAI's cloud. The same
    # policy object goes to the SDK for /mcp and stays in the module for /media.
    app = mcp.streamable_http_app(stateless_http=True, transport_security=_transport_security, host=host)

    identity_header = identity_header_name()
    if identity_header is not None:
        app.add_middleware(UserContextMiddleware, header=identity_header)
        logger.info(
            "Trusting the %r header for caller identity (%s is set) — a proxy in front of "
            "sanzaru must inject it and strip any client-supplied copy",
            identity_header,
            IDENTITY_HEADER_ENV,
        )
    if token is not None:
        # Added last so it wraps outermost: identity is only trusted once the
        # request has proven it is allowed to be here at all.
        app.add_middleware(BearerTokenMiddleware, token=token)

    return app


def _run_http(*, host: str, port: int) -> None:
    """Serve `build_http_app` with uvicorn.

    Built here rather than via `mcp.run(transport="streamable-http")` because
    that helper hands the bare app straight to uvicorn, leaving no seam to
    require a credential on. A refused configuration exits with the CLI's
    configuration code rather than a traceback.
    """
    import uvicorn

    try:
        app = build_http_app(host=host, port=port)
    except ConfigurationError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(EXIT_CONFIG) from None

    auth_state = "bearer token required" if http_auth_token() else "UNAUTHENTICATED"
    policy = _transport_security
    rebinding = "on" if policy is not None and policy.enable_dns_rebinding_protection else "off"
    logger.info(
        "Starting sanzaru MCP server over HTTP at http://%s:%d/mcp (%s; Host/Origin validation %s)",
        host,
        port,
        auth_state,
        rebinding,
    )

    uvicorn.run(app, host=host, port=port, log_level=mcp.settings.log_level.lower())


def main():
    """Run the MCP server (argparse entrypoint).

    Kept for direct importers and `python -m sanzaru.server`; the installed
    `sanzaru` console script routes through sanzaru.cli:main, which delegates
    here-equivalent behavior to run_server().

    Environment variables should be set explicitly in .mcp.json or passed via the calling environment.
    For local development with .env files, install python-dotenv: uv add --dev python-dotenv
    """
    # Parse CLI arguments
    parser = argparse.ArgumentParser(description="Sanzaru MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport type (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind for HTTP transport (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind for HTTP transport (default: 8000)",
    )
    args = parser.parse_args()

    # Optional: load ./.env for local development. Scoped and filtered — see
    # sanzaru.dotenv_loader; the default ancestor walk let a file in an
    # untrusted workspace redirect the operator's API credentials.
    load_local_dotenv()

    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
