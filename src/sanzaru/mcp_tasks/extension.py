# SPDX-License-Identifier: MIT
"""The `io.modelcontextprotocol/tasks` extension (SEP-2663), on the SDK's generic Extension API.

No released mcp SDK implements Tasks (python-sdk #2806), but its `Extension`
interface carries everything SEP-2663 needs: `intercept_tool_call` may answer a
`tools/call` with a `CreateTaskResult` instead of running the tool inline, and
`MethodBinding`s serve `tasks/get`, `tasks/update` and `tasks/cancel`. The runner
passes a non-core `resultType` ("task") through untouched on the 2026-07-28 wire.

When a call becomes a task, decided per request and never on a legacy wire:

- **The client declared the extension on this request.** SEP-2663 forbids
  returning a task to a client that did not; such a client gets the ordinary
  `CallToolResult`, exactly as with the extension off.
- **The tool has a route** (`TaskRoute`). There are two kinds:

  *Provider-backed* (`create_video`, `edit_video`, `extend_video`, `create_image`).
  The tool runs inline as it always did. It submits the job and returns at once,
  and the job id becomes a task. `tasks/get` reads the provider's status. On
  completion it downloads the output, the same thing `wait_for(download=true)`
  does, and records the result. No work runs in this process, so these tasks
  survive a restart and are answered by any replica. A dry run or a refused job
  submitted nothing and stays a plain result.

  *Background* (`generate_podcast`, `simulate_podcast`). These run for minutes and
  have no provider-side job, so `BackgroundRunner` runs the tool in a task
  group that lives as long as the server, not the request. Heartbeats keep the
  record current; a record whose worker stopped beating is reported failed
  instead of `working` forever. A call that starts no such work (a dry run,
  arguments the schema refuses) is answered inline (`TaskRoute.starts_work`).

  The short synchronous tools (images, TTS, transcription) have no route on
  purpose: a client returns from a task call at once and may only hand over the
  result when asked, which is worse than a few seconds' wait.

Results follow SEP-2663's split: a tool that *ran and failed* (`isError`, a
moderation rejection, a failed render) is `completed` with an error result;
`failed` is reserved for JSON-RPC-level errors (a crash, a lost worker).
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import anyio
import pydantic_core
from anyio.abc import TaskGroup
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp_types import CallToolRequestParams, CallToolResult, RequestParams, TextContent
from mcp_types.jsonrpc import INTERNAL_ERROR, INVALID_PARAMS
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import Field, ValidationError

from ..config import logger
from ..exceptions import describe_failure
from ..higgsfield.errors import HiggsfieldAPIError
from ..storage.protocol import PathType
from . import store
from .store import TaskRecord, TaskStorageError, UnknownTaskError, iso

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
_CLIENT_CAPABILITIES_META = "io.modelcontextprotocol/clientCapabilities"

#: Each process tags the background tasks it runs, so `tasks/get` can tell "mine,
#: still running" from "someone else's, maybe dead".
PROCESS_ID = secrets.token_hex(8)

#: A background task rewrites its record this often, and checks for a cancel request.
HEARTBEAT_SECONDS = 20.0
#: A `working` background record not rewritten for this long is reported lost.
#: Six missed beats: generous enough that a slow storage write is not a death.
STALE_AFTER_SECONDS = 120.0
#: A provider task whose status reads or download keep failing transiently ends
#: (`completed` with `isError`) after this long, rather than polling until its TTL.
#: The provider still holds the job, so `wait_for` can pick it up later.
PROVIDER_RETRY_SECONDS = 30 * 60.0
#: 4xx answers that say nothing final about the job: a timeout, a conflict, a rate
#: limit, and the account statuses. A rotated key (401), an unpaid balance (402) or
#: Higgsfield's "insufficient credits" (403) can be fixed while the provider keeps
#: the job, so they are retried like a 5xx rather than ending a billed render.
_RETRYABLE_4XX = frozenset({401, 402, 403, 408, 409, 429})

#: Waits between attempts at a background task's final write. Losing it would report
#: finished, paid-for work as `failed` ("run it again"), so it is worth a few seconds.
FINAL_SAVE_BACKOFF_SECONDS = (0.5, 1.0, 2.0, 4.0)

RouteKind = Literal["video", "image", "background"]


@dataclass(frozen=True)
class TaskRoute:
    """How one tool becomes a task."""

    kind: RouteKind
    path_type: PathType
    poll_interval_ms: int
    #: Background routes only: whether a call with these arguments starts the slow work.
    #: False answers inline, so a free dry run or a schema error is not something to wait
    #: on. Provider routes need no such check: they see the submitted job itself.
    starts_work: Callable[[Mapping[str, object]], bool] | None = None


class TaskIdParams(RequestParams):
    task_id: str = Field(min_length=1, max_length=256)


class TaskUpdateParams(TaskIdParams):
    input_responses: dict[str, object] | None = None


def client_accepts_tasks(ctx: ServerRequestContext[object, object]) -> bool:
    """Whether *this request* may be answered with a task.

    Two conditions, both per request. The request must be on the 2026-07-28 wire:
    on a handshake-era connection the runner validates every `tools/call` result
    as a `CallToolResult`, so a task there would reach the client as a malformed
    result, and for a provider job only *after* the job was submitted and billed.
    And the request must have declared the extension in `_meta` clientCapabilities,
    because SEP-2663 forbids a task to a client that did not.
    """
    if ctx.protocol_version not in MODERN_PROTOCOL_VERSIONS:
        return False
    meta = ctx.meta
    if not meta:
        return False
    capabilities = meta.get(_CLIENT_CAPABILITIES_META)
    if not isinstance(capabilities, dict):
        return False
    extensions = capabilities.get("extensions")
    return isinstance(extensions, dict) and TASKS_EXTENSION in extensions


# ---------------------------------------------------------------------------
# Wire shapes
# ---------------------------------------------------------------------------


def _task_fields(record: TaskRecord) -> dict[str, object]:
    fields: dict[str, object] = {
        "taskId": record.task_id,
        "status": record.status,
        "createdAt": iso(record.created_at),
        "lastUpdatedAt": iso(record.updated_at),
        "ttlMs": record.ttl_ms,
        "pollIntervalMs": record.poll_interval_ms,
    }
    if record.status_message:
        fields["statusMessage"] = record.status_message
    return fields


def create_task_result(record: TaskRecord) -> dict[str, object]:
    """What `tools/call` returns when the call became a task."""
    return {"resultType": "task", **_task_fields(record)}


def detailed_task(record: TaskRecord) -> dict[str, object]:
    """What `tasks/get` returns: the task, plus its result or error once it has one."""
    fields = _task_fields(record)
    if record.status == "completed" and record.result is not None:
        fields["result"] = record.result
    if record.status == "failed":
        fields["error"] = record.error or {"code": INTERNAL_ERROR, "message": "Task failed"}
    return fields


_LABEL_CHARS = 80
#: `view_media`'s names for what each kind of route saves.
_MEDIA_TYPES: dict[RouteKind, str] = {"video": "video", "image": "image", "background": "audio"}


def _label(arguments: Mapping[str, object]) -> str | None:
    """A short name for a call, from its prompt or title."""

    def as_mapping(value: object) -> Mapping[str, object]:
        if isinstance(value, str):  # some clients send a sub-model as JSON text
            try:
                value = json.loads(value)
            except ValueError:
                return {}
        return value if isinstance(value, Mapping) else {}

    brief = as_mapping(arguments.get("brief"))
    for text in (
        arguments.get("prompt"),
        as_mapping(arguments.get("script")).get("title"),
        brief.get("title"),
        as_mapping(brief.get("rundown")).get("title"),
        brief.get("premise"),
    ):
        if isinstance(text, str) and text.strip():
            line = " ".join(text.split())
            return line if len(line) <= _LABEL_CHARS else line[: _LABEL_CHARS - 1].rstrip() + "…"
    return None


def _named(record: TaskRecord, message: str) -> str:
    """`message`, led by which call it is about."""
    return f'{record.tool} "{record.label}": {message}' if record.label else f"{record.tool}: {message}"


def _core_fields(record: TaskRecord, payload: Mapping[str, object], file: object) -> dict[str, object]:
    """The fields every finished task's result starts with, whatever the tool; unknown ones are left out."""
    cost = payload.get("cost")
    fields: dict[str, object | None] = {
        "file": file,
        "media_type": _MEDIA_TYPES[record.kind],
        "job_id": record.job_id,
        "title": payload.get("title") or record.label,
        "cost_usd": cost.get("usd") if isinstance(cost, Mapping) else None,
    }
    return {key: value for key, value in fields.items() if value is not None}


def _wire_result(result: CallToolResult) -> dict[str, object]:
    return result.model_dump(by_alias=True, mode="json", exclude_none=True)


def _json_result(payload: dict[str, object]) -> dict[str, object]:
    """A successful result in the shape the inline tool call returns: the dict as JSON text.

    The tool wrappers in `server.py` declare no return type, so the SDK advertises
    no output schema and sends no `structuredContent`; a task's result matches that.
    """
    text = pydantic_core.to_json(payload, fallback=str).decode()  # the SDK's own encoding since mcp 2.4
    return _wire_result(CallToolResult(content=[TextContent(type="text", text=text)]))


def _result_payload(result: CallToolResult) -> dict[str, object] | None:
    """The tool's returned dict: `structuredContent` when present, else its single JSON text block."""
    if isinstance(result.structured_content, dict):
        return result.structured_content
    if len(result.content) != 1 or not isinstance(result.content[0], TextContent):
        return None
    try:
        payload = json.loads(result.content[0].text)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _error_result(message: str) -> dict[str, object]:
    return _wire_result(CallToolResult(content=[TextContent(type="text", text=message)], is_error=True))


def _finished_background(record: TaskRecord, result: CallToolResult) -> dict[str, object]:
    """A background tool's result, led by the core fields; a failed one says which call it was."""
    if result.is_error:
        texts = [block.text for block in result.content if isinstance(block, TextContent)]
        return _error_result(_named(record, "\n".join(texts))) if texts else _wire_result(result)
    payload = _result_payload(result) if result.structured_content is None else None
    if payload is None:
        return _wire_result(result)
    return _json_result({**_core_fields(record, payload, payload.get("output_file")), **payload})


def _unknown_task() -> MCPError:
    # SEP-2663's wording for the case, and -32602 so a client treats it as final.
    return MCPError(code=INVALID_PARAMS, message="Failed to retrieve task: Task not found")


# ---------------------------------------------------------------------------
# Provider adapters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Poll:
    status: Literal["working", "done", "tool_error", "cancelled"]
    message: str


async def _poll_video(job_id: str) -> _Poll:
    from ..tools import video

    status = await video.get_video_status(job_id)
    state = status["status"]
    if state == "completed":
        return _Poll("done", f"Higgsfield job {job_id} completed; downloading")
    if state in {"failed", "nsfw"}:
        return _Poll("tool_error", f"Higgsfield job {job_id} {state}: {status['error'] or 'no detail given'}")
    if state == "canceled":
        return _Poll("cancelled", f"Higgsfield job {job_id} canceled")
    return _Poll("working", f"Higgsfield job {job_id}: {state} (renders often take several minutes)")


async def _poll_image(job_id: str) -> _Poll:
    from ..tools import image

    status = await image.get_image_status(job_id)
    state = status["status"]
    if state == "completed":
        return _Poll("done", f"Image job {job_id} completed; downloading")
    if state in {"failed", "incomplete"}:
        return _Poll("tool_error", f"Image job {job_id} {state}")
    if state == "cancelled":
        return _Poll("cancelled", f"Image job {job_id} cancelled")
    return _Poll("working", f"Image job {job_id}: {state}")


async def _download(record: TaskRecord, job_id: str) -> dict[str, object]:
    """Save a finished job's output; returns its `file`, and an image's size and format.

    The name is the caller's (`create_image(filename=)`) or derives from the job id, so
    a repeated download (a record write that
    failed after it, or two replicas polling one task) overwrites rather than
    leaving copies. `download_video` already names by id; `download_image` would
    otherwise pick a fresh timestamped name each call.
    """
    if record.kind == "video":
        from ..tools import video

        return {"file": (await video.download_video(job_id))["filename"]}
    from ..tools import image
    from ..utils import generate_filename

    chosen = (record.job or {}).get("filename")
    name = chosen if isinstance(chosen, str) else generate_filename(job_id, "png")
    saved = await image.download_image(job_id, filename=name)
    return {"file": saved["filename"], "size": saved["size"], "format": saved["format"]}


def _is_permanent(exc: Exception) -> bool:
    """Whether retrying a status read or download can never succeed.

    Permanent: the provider says the job or its output is gone (a 404, or a
    Higgsfield `not_found`, which an expired output answers with 403 or 410), any
    other 4xx outside `_RETRYABLE_4XX` (a request it will never accept), and the
    `ValueError` the tools raise for a job that holds no output (`No image
    generation found ...`). Not permanent: a reply that did not parse, whatever its
    status. A gateway's HTML page on a 200 surfaces as a `HiggsfieldAPIError` with
    status 200, or as the `ValueError` subclasses `JSONDecodeError` /
    `ValidationError`, and the next poll may not repeat it. Everything not permanent
    is retried within `PROVIDER_RETRY_SECONDS`.
    """
    if isinstance(exc, HiggsfieldAPIError) and exc.kind == "not_found":
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return 400 <= status < 500 and status not in _RETRYABLE_4XX
    if isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return False
    return isinstance(exc, ValueError)


async def _cancel_provider(kind: RouteKind, job_id: str) -> None:
    if kind == "video":
        from ..tools import video

        await video.cancel_video(job_id)
        return
    from ..config import get_client
    from ..utils import validate_resource_id

    await get_client().responses.cancel(validate_resource_id(job_id, "response_id"))


_POLLERS: dict[RouteKind, Callable[[str], Awaitable[_Poll]]] = {"video": _poll_video, "image": _poll_image}


# ---------------------------------------------------------------------------
# Background runner
# ---------------------------------------------------------------------------


async def _ended_elsewhere(record: TaskRecord) -> bool:
    """Whether the stored record is already terminal: another process ended this task.

    The one case today is `Tasks._check_alive` on a replica that saw no heartbeat for
    `STALE_AFTER_SECONDS` and reported the task `failed`. SEP-2663 makes a terminal
    status final, and the client may already be running the work again, so the owner
    must neither overwrite that record nor finish unannounced. The storage protocol
    has no compare-and-set: this narrows the race to one read and one write rather
    than closing it. A record that cannot be read is not taken as ended, because
    skipping beats is what makes other replicas end tasks in the first place.
    """
    try:
        return (await store.load(record.task_id)).terminal
    except Exception:  # noqa: BLE001 - unknown is not ended; see above
        return False


ToolCall = Callable[[], Awaitable[HandlerResult]]


def _elapsed(start: float) -> str:
    seconds = int(time.monotonic() - start)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


class BackgroundRunner:
    """Runs background tasks in a task group that outlives the request that started them.

    `running()` is entered from the server lifespan. Outside it `available` is False
    and the extension runs such calls inline instead. That keeps the server correct
    when it is embedded somewhere that never enters the lifespan.

    One process can hold several lifespans at once (two `build_http_app()` apps), so
    the open groups are a list and closing one leaves the others usable. Work starts
    in the oldest: with nested lifespans that is the one that closes last.
    """

    def __init__(self) -> None:
        self._groups: list[TaskGroup] = []
        self._active: dict[str, anyio.CancelScope] = {}
        self._cancelled: set[str] = set()
        #: Final states not in storage yet, or not at all if every write failed.
        self._unsaved: dict[str, TaskRecord] = {}

    @asynccontextmanager
    async def running(self):  # noqa: ANN201 - an async context manager
        async with anyio.create_task_group() as tg:
            self._groups.append(tg)
            try:
                yield self
            finally:
                self._groups.remove(tg)
                tg.cancel_scope.cancel()

    @property
    def available(self) -> bool:
        return bool(self._groups)

    def owns(self, task_id: str) -> bool:
        return task_id in self._active

    def unsaved(self, task_id: str) -> TaskRecord | None:
        """The finished record of a task whose final write has not landed, if this process has it."""
        return self._unsaved.get(task_id)

    async def save_final(self, record: TaskRecord, backoff: Sequence[float] = ()) -> None:
        """Write a background task's final state, unless another process already wrote one.

        Until a write succeeds the record stays in `_unsaved`, where `tasks/get` on this
        process finds it: the work is done and must not go stale into `failed`.
        """
        self._unsaved[record.task_id] = record
        for delay in (*backoff, None):
            if await _ended_elsewhere(record):
                logger.warning("task %s: another process already ended it; keeping that state", record.tool)
                break
            try:
                await store.save(record)
                break
            except Exception:  # noqa: BLE001 - retried, then answered from memory
                logger.warning("task %s: could not write its final state", record.tool, exc_info=True)
            if delay is None:
                return
            await anyio.sleep(delay)
        self._unsaved.pop(record.task_id, None)

    def start(self, record: TaskRecord, call: ToolCall) -> None:
        """Spawn the work. Called from inside the request, so the task inherits its contextvars.

        That inheritance is load-bearing: the caller's `UserContext` is what scopes
        storage to their directory on a multi-tenant backend, for the tool *and*
        for every record write the task makes.
        """
        if not self._groups:
            raise RuntimeError("background runner is not running")
        self._groups[0].start_soon(self._run, record, call)

    def cancel(self, task_id: str) -> bool:
        scope = self._active.get(task_id)
        if scope is None:
            return False
        self._cancelled.add(task_id)
        scope.cancel()
        return True

    async def _run(self, record: TaskRecord, call: ToolCall) -> None:
        started = time.monotonic()
        outcome: list[HandlerResult] = []
        errors: list[BaseException] = []
        task_id = record.task_id
        try:
            with anyio.CancelScope() as scope:
                self._active[task_id] = scope
                async with anyio.create_task_group() as inner:

                    async def work() -> None:
                        try:
                            outcome.append(await call())
                        except Exception as exc:  # noqa: BLE001 - recorded as the task's failure below
                            errors.append(exc)
                        inner.cancel_scope.cancel()

                    async def heartbeat() -> None:
                        while True:
                            await anyio.sleep(HEARTBEAT_SECONDS)
                            # Nothing here may raise out of the heartbeat: the exception
                            # would leave `_run` and fail the server-wide task group,
                            # taking every other background task with it. Two guards, so
                            # a cancel check that keeps failing still lets the beat land
                            # (a skipped beat makes other replicas call the task stale).
                            try:
                                if await store.cancel_requested(record):
                                    self._cancelled.add(task_id)
                                    scope.cancel()
                                    return
                            except Exception:  # noqa: BLE001 - see above
                                logger.warning("task %s: cancel check failed", record.tool, exc_info=True)
                            if await _ended_elsewhere(record):
                                logger.warning("task %s: another process ended it; stopping", record.tool)
                                self._cancelled.add(task_id)
                                scope.cancel()
                                return
                            record.status_message = _named(record, f"running for {_elapsed(started)}")
                            try:
                                await store.save(record)
                            except Exception:  # noqa: BLE001 - a missed beat is not a failed task
                                logger.warning("task %s: heartbeat write failed", record.tool, exc_info=True)

                    inner.start_soon(work)
                    inner.start_soon(heartbeat)
        except anyio.get_cancelled_exc_class():
            # The server task group is being torn down: the work is gone. Say so
            # rather than leave a `working` record for the staleness check to find.
            with anyio.CancelScope(shield=True):
                await self._settle_failed(
                    record, _named(record, "the server shut down before this task finished; run it again.")
                )
            raise
        finally:
            self._active.pop(task_id, None)

        with anyio.CancelScope(shield=True):
            if outcome:
                await self._settle_result(record, outcome[0], started)
            elif errors:
                exc = errors[0]
                if isinstance(exc, MCPError):
                    record.error = {"code": exc.error.code, "message": exc.error.message}
                else:
                    logger.error("task %s crashed", record.tool, exc_info=exc)
                    record.error = {
                        "code": INTERNAL_ERROR,
                        "message": _named(record, f"crashed: {describe_failure(exc)}")[:500],
                    }
                record.status = "failed"
                record.status_message = None
                await self.save_final(record, FINAL_SAVE_BACKOFF_SECONDS)
            elif task_id in self._cancelled:
                record.status = "cancelled"
                record.status_message = _named(record, f"cancelled after {_elapsed(started)}")
                await self.save_final(record, FINAL_SAVE_BACKOFF_SECONDS)
        self._cancelled.discard(task_id)

    async def _settle_result(self, record: TaskRecord, result: HandlerResult, started: float) -> None:
        if isinstance(result, CallToolResult):
            record.status = "completed"
            record.result = _finished_background(record, result)
            record.status_message = _named(
                record, f"{'failed after' if result.is_error else 'finished in'} {_elapsed(started)}"
            )
        else:
            # An MRTR interim result: the tool asked the client for input, which a
            # background task cannot relay yet. No sanzaru tool does this today.
            record.status = "failed"
            record.error = {
                "code": INTERNAL_ERROR,
                "message": f"{record.tool} asked for input, which tasks do not relay",
            }
        await self.save_final(record, FINAL_SAVE_BACKOFF_SECONDS)

    async def _settle_failed(self, record: TaskRecord, message: str) -> None:
        record.status = "failed"
        record.error = {"code": INTERNAL_ERROR, "message": message}
        record.status_message = None
        await self.save_final(record)  # one attempt: do not hold up the shutdown


# ---------------------------------------------------------------------------
# The extension
# ---------------------------------------------------------------------------


class Tasks(Extension):
    """Serve SEP-2663 for the routed tools; every other call passes through untouched."""

    identifier = TASKS_EXTENSION

    def __init__(self, routes: Mapping[str, TaskRoute], runner: BackgroundRunner) -> None:
        self._routes = dict(routes)
        self._runner = runner
        self._locks: dict[str, anyio.Lock] = {}

    @property
    def routes(self) -> Mapping[str, TaskRoute]:
        return self._routes

    def methods(self) -> Sequence[MethodBinding]:
        return (
            MethodBinding("tasks/get", TaskIdParams, self._get),
            MethodBinding("tasks/update", TaskUpdateParams, self._update),
            MethodBinding("tasks/cancel", TaskIdParams, self._cancel),
        )

    # -- tools/call ---------------------------------------------------------

    async def intercept_tool_call(
        self,
        params: CallToolRequestParams,
        ctx: ServerRequestContext[object, object],
        call_next: CallNext,
    ) -> HandlerResult:
        route = self._routes.get(params.name)
        if route is None or not client_accepts_tasks(ctx):
            return await call_next(ctx)
        if route.kind == "background":
            if not self._runner.available:
                return await call_next(ctx)
            if route.starts_work is not None and not route.starts_work(params.arguments or {}):
                return await call_next(ctx)
            return await self._start_background(params.name, route, _label(params.arguments or {}), ctx, call_next)
        label = _label(params.arguments or {})
        return await self._track_provider_job(params.name, route, label, await call_next(ctx))

    async def _start_background(
        self,
        tool: str,
        route: TaskRoute,
        label: str | None,
        ctx: ServerRequestContext[object, object],
        call_next: CallNext,
    ) -> HandlerResult:
        record = TaskRecord(
            task_id=store.new_task_id(route.path_type),
            kind="background",
            tool=tool,
            path_type=route.path_type,
            owner=store.current_owner(),
            poll_interval_ms=route.poll_interval_ms,
            label=label,
            worker=PROCESS_ID,
        )
        record.status_message = _named(record, "started")
        # Durable before returned (SEP-2663): the id must resolve on the first tasks/get.
        try:
            await store.create(record)
        except Exception:  # noqa: BLE001 - nothing has run and no id has gone out yet
            # A read-only media directory, a full disk or a storage 5xx: the task
            # cannot be tracked, but the tool may not need to write at all (the
            # transcription tools only read). Answer as if tasks were off.
            logger.exception("%s: could not record a task; running it inline", tool)
            return await call_next(ctx)
        self._runner.start(record, lambda: call_next(ctx))
        return create_task_result(record)

    async def _track_provider_job(
        self, tool: str, route: TaskRoute, label: str | None, result: HandlerResult
    ) -> HandlerResult:
        if not isinstance(result, CallToolResult) or result.is_error:
            return result
        structured = _result_payload(result)
        if structured is None:
            return result
        job_id = structured.get("id")
        if not isinstance(job_id, str) or not job_id or structured.get("status") == "dry_run":
            return result  # a dry run or a refusal submitted nothing: nothing to wait on
        record = TaskRecord(
            task_id=store.new_task_id(route.path_type),
            kind=route.kind,
            tool=tool,
            path_type=route.path_type,
            owner=store.current_owner(),
            job_id=job_id,
            job=dict(structured),
            poll_interval_ms=route.poll_interval_ms,
            label=label,
        )
        record.status_message = _named(record, f"submitted {job_id}")
        try:
            await store.create(record)
        except Exception:  # noqa: BLE001 - the job is already submitted and billed; never lose its id
            # Higgsfield/OpenAI accepted the job before this write. Failing the call
            # now would hide the job id from the caller with the render still billed,
            # so answer exactly as if tasks were off: the plain result carries the id,
            # and `wait_for` can still collect it.
            logger.exception("%s: could not record a task for %s; returning the job inline", tool, job_id)
            return result
        return create_task_result(record)

    # -- tasks/* --------------------------------------------------------------

    async def _load(self, task_id: str) -> TaskRecord:
        try:
            return await store.load(task_id)
        except UnknownTaskError:
            raise _unknown_task() from None
        except TaskStorageError as exc:
            # Not -32602: that tells the client the task is gone, and it is not.
            logger.warning("tasks: could not read a task record", exc_info=True)
            raise MCPError(code=INTERNAL_ERROR, message=str(exc)) from None

    async def _get(self, ctx: ServerRequestContext[object, object], params: TaskIdParams) -> HandlerResult:
        record = await self._load(params.task_id)
        if not record.terminal:
            if record.kind == "background":
                record = await self._check_alive(record)
            else:
                record = await self._refresh_provider(record)
        return detailed_task(record)

    async def _update(self, ctx: ServerRequestContext[object, object], params: TaskUpdateParams) -> HandlerResult:
        # No sanzaru task enters input_required, so nothing is ever outstanding;
        # SEP-2663 says keys that are not outstanding are ignored.
        await self._load(params.task_id)
        return {}

    async def _cancel(self, ctx: ServerRequestContext[object, object], params: TaskIdParams) -> HandlerResult:
        record = await self._load(params.task_id)
        if record.terminal:
            return {}
        if record.kind == "background":
            if not self._runner.cancel(record.task_id):
                # Another process runs it: leave a marker its heartbeat will find.
                await store.request_cancel(record)
            return {}
        assert record.job_id is not None
        try:
            await _cancel_provider(record.kind, record.job_id)
        except Exception as exc:  # noqa: BLE001 - cooperative: the job may simply be past cancelling
            record.status_message = _named(record, f"cancel not accepted: {exc}")[:300]
            await store.save(record)
        return {}

    async def _check_alive(self, record: TaskRecord) -> TaskRecord:
        if self._runner.owns(record.task_id):
            return record
        finished = self._runner.unsaved(record.task_id)
        if finished is not None:
            await self._runner.save_final(finished)  # storage may be back; answer either way
            return finished
        if time.time() - record.updated_at <= STALE_AFTER_SECONDS:
            return record
        record.status = "failed"
        record.status_message = None
        record.error = {
            "code": INTERNAL_ERROR,
            "message": _named(
                record, "stopped reporting progress (the server that ran it restarted or died); run it again"
            ),
        }
        await store.save(record)
        return record

    async def _refresh_provider(self, record: TaskRecord) -> TaskRecord:
        # One refresh per task at a time in this process: completion downloads,
        # and two concurrent polls must not both stream the same output.
        lock = self._locks.setdefault(record.task_id, anyio.Lock())
        async with lock:
            record = await self._load(record.task_id)
            job_id = record.job_id
            if record.terminal or job_id is None:
                return record
            try:
                poll = await _POLLERS[record.kind](job_id)
            except Exception as exc:  # noqa: BLE001 - classified: retried unless permanent
                return await self._provider_error(record, job_id, "Status check", exc)
            poll = _Poll(poll.status, _named(record, poll.message))
            if poll.status == "working":
                if poll.message != record.status_message or record.failing_since is not None:
                    record.status_message = poll.message
                    record.failing_since = None
                    await store.save(record)
                return record
            if poll.status == "done":
                try:
                    saved = await _download(record, job_id)
                except Exception as exc:  # noqa: BLE001 - classified: retried unless permanent
                    return await self._provider_error(record, job_id, "Download", exc)
                record.status = "completed"
                job = record.job or {}
                record.result = _json_result(
                    {**_core_fields(record, job, saved["file"]), **job, "status": "completed", **saved}
                )
                record.status_message = _named(record, f"saved {saved['file']}")
            elif poll.status == "tool_error":
                record.status = "completed"
                record.result = _error_result(poll.message)
                record.status_message = poll.message
            else:
                record.status = "cancelled"
                record.status_message = poll.message
            await store.save(record)
            self._locks.pop(record.task_id, None)
            return record

    async def _provider_error(self, record: TaskRecord, job_id: str, stage: str, exc: Exception) -> TaskRecord:
        """A status read or download raised: keep polling, or end the task with an error result.

        A transient failure keeps the task `working` until it has failed for
        `PROVIDER_RETRY_SECONDS` in a row; a permanent one ends it at once. Either
        way the ending is `completed` with `isError` (SEP-2663 keeps `failed` for
        JSON-RPC errors), never a task that polls until its TTL.
        """
        now = time.time()
        first = record.failing_since is None
        if first:
            record.failing_since = now
        permanent = _is_permanent(exc)
        if not permanent and now - (record.failing_since or now) < PROVIDER_RETRY_SECONDS:
            logger.warning("task %s: %s failed, will retry", record.task_id[:8], stage.lower(), exc_info=True)
            record.status_message = _named(record, f"{stage.lower()} failed, will retry: {exc}")[:300]
            if first:
                try:
                    await store.save(record)  # persists failing_since, so the bound spans replicas
                except Exception:  # noqa: BLE001 - the next poll tries again
                    logger.warning("task %s: could not record the failure", record.task_id[:8], exc_info=True)
            return record
        logger.warning("task %s: %s failed; ending the task", record.task_id[:8], stage.lower(), exc_info=True)
        message = _named(record, f"{job_id}: {stage.lower()} failed: {exc}")
        if not permanent:
            minutes = int((now - (record.failing_since or now)) // 60)
            message += (
                f" (still failing after {minutes} min). The provider may still hold the job: "
                f"wait_for(['{job_id}'], download=true) picks it up."
            )
        record.status = "completed"
        record.result = _error_result(message[:1000])
        record.status_message = message[:300]
        await store.save(record)
        self._locks.pop(record.task_id, None)
        return record
