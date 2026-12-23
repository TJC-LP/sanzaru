# SPDX-License-Identifier: MIT
"""Task records: where an MCP task's state lives between requests.

The server is stateless, so a task has to be answerable by any request on any
replica: the record goes in the storage backend, next to the media it is about.
That is the same place `simrun_<id>.json` manifests already live, and on the
Databricks backend it inherits the per-user volume prefix, so one tenant's
records are not even addressable from another's requests.

Three properties carry the security model, and each is checked here rather than
by callers:

- **The task id is a bearer token.** SEP-2663 requires ids that cannot be
  enumerated or guessed, so the id carries 192 random bits. There is no
  `tasks/list`, by design of the spec, and nothing here enumerates records.
- **The record's filename is a digest of the id, never the id.** Storage
  listings (the media resource completion, `/media`) can show filenames; showing
  a digest gives away nothing that `tasks/get` would accept.
- **Every read checks the owner.** The record stores the identity of the request
  that created it, and a read from any other identity is answered exactly like
  an unknown id, so the response does not confirm that a task exists.

What the record does *not* do: hold the work. A provider-backed task (video,
async image) is the provider's job; the record only remembers what was submitted
and, once finished, the result. A background task's work runs in this process
(see `extension.BackgroundRunner`) and the record is how other requests see it.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from datetime import UTC, datetime
from typing import Literal

import anyio
import httpx
from pydantic import BaseModel, Field

from ..config import logger
from ..storage.factory import get_storage
from ..storage.protocol import PathType
from ..user_context import get_user_context

#: Bumped when the record shape changes incompatibly; older records read as unknown.
RECORD_VERSION = 1

TaskStatus = Literal["working", "input_required", "completed", "cancelled", "failed"]
TaskKind = Literal["video", "image", "background"]

TERMINAL: frozenset[str] = frozenset({"completed", "cancelled", "failed"})

#: How long a record answers `tasks/get`. Seven days matches how long Higgsfield
#: keeps outputs, which bounds how long a video task is meaningful anyway. The
#: storage protocol has no delete, so an expired record stays on disk and simply
#: stops resolving (SEP-2663 lets a server purge after the TTL).
DEFAULT_TTL_MS = 7 * 24 * 60 * 60 * 1000

_RECORD_PREFIX = "sanzaru-task_"

#: One letter per path type, carried in the id so `tasks/get` knows which
#: directory to read without a lookup table.
_PATH_CODES: dict[PathType, str] = {"video": "v", "reference": "r", "audio": "a"}
_CODE_PATHS: dict[str, PathType] = {code: path for path, code in _PATH_CODES.items()}

_ID_PREFIX = "tk"

#: A record rewrite is not atomic on the storage protocol (truncate, then write),
#: so a concurrent read can land mid-write. Read again this many times in total;
#: a storage error on the read gets the same attempts.
_READ_ATTEMPTS = 4
_READ_BACKOFF_SECONDS = 0.05
#: When this process first found each record damaged. The spare that stands in for one was
#: written at creation, so its own timestamp would make a live background task look stale.
_damaged_since: dict[str, float] = {}
_TOKEN_BYTES = 24  # 192 bits: well past enumeration, short enough to quote


class UnknownTaskError(LookupError):
    """No record answers this id for this caller: unknown, expired, or someone else's.

    The three are deliberately indistinguishable to the caller.
    """


class TaskStorageError(RuntimeError):
    """The record could not be read just now. Says nothing about whether the task exists."""


class TaskRecord(BaseModel):
    """One task, as persisted. Field names are internal; `extension` maps them to the wire."""

    version: int = RECORD_VERSION
    task_id: str
    kind: TaskKind
    tool: str
    path_type: PathType
    owner: str | None
    status: TaskStatus = "working"
    status_message: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    ttl_ms: int = DEFAULT_TTL_MS
    poll_interval_ms: int = 5000
    #: The call's prompt or title, clipped: tells one task in a batch from the next.
    label: str | None = None
    #: Provider job id (`hf_<uuid>` / `resp_...`) for provider-backed tasks.
    job_id: str | None = None
    #: The tool's structured result at submission; the completed result builds on it.
    job: dict[str, object] | None = None
    #: The final `CallToolResult`, wire-shaped, once `status == "completed"`.
    result: dict[str, object] | None = None
    #: A JSON-RPC error object (`code`, `message`), once `status == "failed"`.
    error: dict[str, object] | None = None
    #: Which process runs a background task; heartbeats keep `updated_at` fresh.
    worker: str | None = None
    #: When a provider task's status reads or downloads started failing in a row
    #: (None while they succeed); bounds how long a transient failure is retried.
    failing_since: float | None = None

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL

    def expired(self, now: float | None = None) -> bool:
        return ((now if now is not None else time.time()) - self.created_at) * 1000 > self.ttl_ms

    def touch(self) -> None:
        self.updated_at = time.time()


def iso(ts: float) -> str:
    """ISO 8601 UTC, the timestamp form SEP-2663 uses for `createdAt` / `lastUpdatedAt`."""
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def current_owner() -> str | None:
    """The identity a record is bound to: the request's user, or None on a single-user server."""
    ctx = get_user_context()
    return ctx.email if ctx is not None else None


def new_task_id(path_type: PathType) -> str:
    return f"{_ID_PREFIX}{_PATH_CODES[path_type]}_{secrets.token_urlsafe(_TOKEN_BYTES)}"


def path_type_of(task_id: str) -> PathType:
    """The directory a task's record lives in, read from its id; unknown shapes are unknown tasks."""
    if len(task_id) < 5 or not task_id.startswith(_ID_PREFIX) or task_id[3] != "_":
        raise UnknownTaskError(task_id)
    path_type = _CODE_PATHS.get(task_id[2])
    if path_type is None:
        raise UnknownTaskError(task_id)
    return path_type


def record_name(task_id: str) -> str:
    digest = hashlib.sha256(task_id.encode()).hexdigest()[:40]
    return f"{_RECORD_PREFIX}{digest}.json"


def cancel_marker_name(task_id: str) -> str:
    """A separate file, so a cancel never races a heartbeat rewriting the record itself."""
    return record_name(task_id).removesuffix(".json") + ".cancel.json"


def first_copy_name(task_id: str) -> str:
    """The record as created, written once and never rewritten: what `load` falls back to."""
    return record_name(task_id).removesuffix(".json") + ".first.json"


async def create(record: TaskRecord) -> None:
    """Write a new task's record, and a second copy that no later write touches.

    `save` rewrites the record in place, so a process killed mid-write (or a disk that
    fills up) can leave the only copy unreadable, and with it the provider job id of a
    render already paid for. The record itself must be written; the spare is best effort.
    """
    await save(record)
    try:
        await get_storage().write(
            record.path_type, first_copy_name(record.task_id), record.model_dump_json().encode("utf-8")
        )
    except Exception:  # noqa: BLE001 - the task works without its spare copy
        logger.warning("task %s: could not write the spare record", record.tool, exc_info=True)


async def save(record: TaskRecord) -> None:
    record.touch()
    await get_storage().write(record.path_type, record_name(record.task_id), record.model_dump_json().encode("utf-8"))


async def _read_record(task_id: str, path_type: PathType, name: str) -> dict[str, object] | None:
    """The file's JSON object, or None if it still does not parse after every attempt."""
    storage = get_storage()
    for attempt in range(_READ_ATTEMPTS):
        last = attempt + 1 == _READ_ATTEMPTS
        try:
            raw = await storage.read(path_type, name)
        except FileNotFoundError as exc:
            raise UnknownTaskError(task_id) from exc
        except ValueError as exc:
            # The local backend's way to say "missing" (`validate_safe_path`), but also what
            # a passing stat() failure looks like there: `Path.exists()` hides the OSError.
            if last:
                raise UnknownTaskError(task_id) from exc
            await anyio.sleep(_READ_BACKOFF_SECONDS * (attempt + 1))
            continue
        except (OSError, httpx.HTTPError) as exc:  # e.g. EMFILE, EIO, a Databricks 5xx
            if last:
                raise TaskStorageError("Could not read the task's record right now; try again") from exc
            await anyio.sleep(_READ_BACKOFF_SECONDS * (attempt + 1))
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            # Storage writes truncate then fill, so a read racing a heartbeat or
            # the final write can see a partial file. That is a torn read, not a
            # missing task: wait a beat and read again before giving up.
            if not last:
                await anyio.sleep(_READ_BACKOFF_SECONDS * (attempt + 1))
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


async def load(task_id: str) -> TaskRecord:
    """Read a task for the current caller, or raise `UnknownTaskError`.

    Owner mismatch, an expired TTL, a record from an incompatible version and a
    file that does not parse all read as unknown: none of them is something the
    caller can act on except by not asking again.

    A storage failure is different: the task may be fine, and a client treats
    "not found" as final. It is retried here, then raised as `TaskStorageError`.

    A record that stays unparseable was cut off mid-write. The spare from `create`
    stands in for it: still `working`, with the provider job id, so the next poll
    re-reads the provider (or the staleness check settles a dead background task)
    and that write repairs the record. Its heartbeat clock starts when the damage was
    first seen here, which gives a live owner time to rewrite the record.
    """
    path_type = path_type_of(task_id)
    data = await _read_record(task_id, path_type, record_name(task_id))
    if data is None:
        logger.warning("tasks: a task record is damaged; reading its spare copy")
        data = await _read_record(task_id, path_type, first_copy_name(task_id))
        if data is not None:
            data["updated_at"] = _damaged_since.setdefault(task_id, time.time())
    else:
        _damaged_since.pop(task_id, None)
    if data is None or data.get("version") != RECORD_VERSION:
        raise UnknownTaskError(task_id)
    try:
        record = TaskRecord.model_validate(data)
    except ValueError as exc:
        raise UnknownTaskError(task_id) from exc
    # The stored id must be the one asked for: a record copied over another
    # task's filename (same tenant, same directory) does not become that task.
    if not secrets.compare_digest(record.task_id.encode(), task_id.encode()):
        raise UnknownTaskError(task_id)
    if record.owner != current_owner() or record.expired():
        raise UnknownTaskError(task_id)
    return record


async def request_cancel(record: TaskRecord) -> None:
    await get_storage().write(record.path_type, cancel_marker_name(record.task_id), b"{}")


async def cancel_requested(record: TaskRecord) -> bool:
    try:
        return await get_storage().exists(record.path_type, cancel_marker_name(record.task_id))
    except (OSError, ValueError):
        return False
