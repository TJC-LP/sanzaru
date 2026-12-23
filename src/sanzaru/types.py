# SPDX-License-Identifier: MIT
"""Type definitions for the sanzaru MCP server.

This module contains TypedDict and Pydantic model definitions used across the server.
"""

from typing import Literal, NotRequired

from openai.types.images_response import Usage as ImageUsage
from pydantic import BaseModel
from typing_extensions import TypedDict


class DownloadResult(TypedDict):
    """Result from downloading a finished video job into the video directory."""

    filename: str
    format: str
    """Container extension without the dot: "mp4" (default) or "mov"."""


class VideoFile(TypedDict):
    """Metadata for a local video file."""

    filename: str
    size_bytes: int
    modified_timestamp: int
    file_type: str


class ReferenceImage(TypedDict):
    """Metadata for a reference image file."""

    filename: str
    size_bytes: int
    modified_timestamp: int
    file_type: str


class PrepareResult(TypedDict):
    """Result from preparing a reference image."""

    output_filename: str
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    resize_mode: str


class ImageResponse(TypedDict):
    """Response from creating an image generation job."""

    id: str
    status: str
    created_at: float
    filename: NotRequired[str]
    """The name the image will be saved under, when the caller chose one."""


class ImageDownloadResult(TypedDict):
    """Result from downloading a generated image."""

    filename: str
    size: tuple[int, int]
    format: str


class ImageGenerateResult(BaseModel):
    """Result from generating an image via Images API."""

    filename: str
    size: tuple[int, int]
    format: str
    model: str
    usage: ImageUsage | None = None


class WaitJob(TypedDict):
    """One job's outcome from `wait_for`."""

    id: str
    kind: Literal["video", "image"]
    status: str
    """Last-seen status: terminal when `done`, the in-flight one when `timed_out`,
    "unknown" if the job was never successfully fetched."""
    done: bool
    """Reached a terminal state (completed, failed, cancelled, incomplete) or
    errored; either way there is nothing left to wait for."""
    timed_out: bool
    """Still running at the deadline. The job continues server-side; waiting
    again on the same id resumes."""
    progress: int | None
    """Always None today: neither Higgsfield nor the Responses API reports a
    percentage. Kept so the result schema is stable if one ever does."""
    error: str | None
    """A non-retryable API error for this id (e.g. an unknown id), when any."""
    download: DownloadResult | ImageDownloadResult | None
    """Set when `download=True` and the job completed within the deadline."""


class WaitResult(TypedDict):
    """Result of `wait_for`: every job, in input order."""

    jobs: list[WaitJob]
    all_done: bool
    timed_out: bool
    timeout_s: float
