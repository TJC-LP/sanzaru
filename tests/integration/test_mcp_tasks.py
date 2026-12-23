"""MCP Tasks (SEP-2663) over the 2026-07-28 wire, against the real HTTP app.

Driven through `build_http_app()` because the interesting properties are wire
properties: whether a `tools/call` answers with `resultType: "task"`, whether
`tasks/get` resolves across requests (there is no session), and whether a
background task keeps running after the request that started it has returned.
"""

import importlib
import json
import os
import sys
import threading
import time

import httpx
import pytest
from starlette.testclient import TestClient

from sanzaru.mcp_tasks import store
from sanzaru.storage.factory import set_storage_backend
from sanzaru.storage.local import LocalStorageBackend
from sanzaru.tools.simulate_podcast import SimulatedPodcastResult
from sanzaru.user_context import get_user_context

PROTOCOL = "2026-07-28"
TASKS = "io.modelcontextprotocol/tasks"
JOB = "hf_00000000-0000-4000-8000-000000000001"

_ENV_TO_CLEAR = (
    "SANZARU_HTTP_TOKEN",
    "SANZARU_ALLOW_UNAUTHENTICATED_HTTP",
    "SANZARU_ALLOWED_HOSTS",
    "SANZARU_ALLOWED_ORIGINS",
    "SANZARU_IDENTITY_HEADER",
    "SANZARU_REQUIRE_USER_CONTEXT",
)


def _load_server(monkeypatch, tmp_path, *, tasks: str, hf_key: bool = True):
    monkeypatch.setenv("SANZARU_MEDIA_PATH", str(tmp_path))
    if hf_key:
        monkeypatch.setenv("HF_KEY", "kid:secret")
    else:
        monkeypatch.delenv("HF_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("SANZARU_TASKS", tasks)
    for name in _ENV_TO_CLEAR:
        monkeypatch.delenv(name, raising=False)
    return importlib.reload(importlib.import_module("sanzaru.server"))


@pytest.fixture
def media(tmp_path):
    dirs = {"video": tmp_path / "videos", "reference": tmp_path / "images", "audio": tmp_path / "audio"}
    for d in dirs.values():
        d.mkdir()
    set_storage_backend(LocalStorageBackend(path_overrides=dirs))
    try:
        yield dirs
    finally:
        set_storage_backend(None)


@pytest.fixture
def server(monkeypatch, tmp_path, media):
    mod = _load_server(monkeypatch, tmp_path, tasks="1")
    try:
        yield mod
    finally:
        sys.modules.pop("sanzaru.server", None)


def _post(client, method, params=None, *, name=None, tasks=True, email=None):
    body = dict(params or {})
    body["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": PROTOCOL,
        "io.modelcontextprotocol/clientCapabilities": {"extensions": {TASKS: {}} if tasks else {}},
        "io.modelcontextprotocol/clientInfo": {"name": "test-host", "version": "0"},
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "host": "127.0.0.1:8000",
        "MCP-Protocol-Version": PROTOCOL,
        "MCP-Method": method,
    }
    if name is not None:
        headers["MCP-Name"] = name
    if email is not None:
        headers["x-forwarded-email"] = email
    response = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": body}, headers=headers)
    # The SDK answers an invalid-params error with HTTP 400 on the 2026-07-28 wire.
    assert response.status_code in (200, 400), response.text
    text = response.text
    if not text.lstrip().startswith("{"):
        text = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")][-1]
    return json.loads(text)


def _payload(result):
    """The tool's dict: sanzaru's wrappers declare no output schema, so it arrives as one JSON text block."""
    (block,) = result["content"]
    return json.loads(block["text"])


def _call(client, tool, arguments, **kw):
    return _post(client, "tools/call", {"name": tool, "arguments": arguments}, name=tool, **kw)


def _get(client, task_id, **kw):
    return _post(client, "tasks/get", {"taskId": task_id}, name=task_id, **kw)


def _until(client, task_id, predicate, timeout=5.0, **kw):
    deadline = time.monotonic() + timeout
    while True:
        reply = _get(client, task_id, **kw)
        if predicate(reply) or time.monotonic() > deadline:
            return reply
        time.sleep(0.02)


_QUEUED = {
    "id": JOB,
    "status": "queued",
    "model": "seedance-2.5",
    "slug": "bytedance/seedance-2.5",
    "operation": "text",
    "cost": {"usd": 1.0, "source": "local"},
    "arguments": {"prompt": "a cat"},
}


# ---------------------------------------------------------------------------
# Off by default, and invisible to clients that did not ask
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestOptIn:
    def test_off_by_default_advertises_nothing_and_answers_inline(self, monkeypatch, tmp_path, media, mocker):
        mod = _load_server(monkeypatch, tmp_path, tasks="")
        try:
            mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
            with TestClient(mod.build_http_app()) as client:
                discover = _post(client, "server/discover")["result"]
                reply = _call(client, "create_video", {"prompt": "a cat"})
            assert TASKS not in discover["capabilities"].get("extensions", {})
            assert reply["result"]["resultType"] == "complete"
            assert _payload(reply["result"])["id"] == JOB
        finally:
            sys.modules.pop("sanzaru.server", None)

    def test_an_unrecognised_switch_value_is_refused(self, monkeypatch, tmp_path, media):
        from sanzaru.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError, match="SANZARU_TASKS"):
            _load_server(monkeypatch, tmp_path, tasks="enabled")
        sys.modules.pop("sanzaru.server", None)

    def test_the_cli_reports_a_bad_switch_as_exit_3_without_a_traceback(self, tmp_path):
        import subprocess

        env = {**os.environ, "SANZARU_TASKS": "enabled", "SANZARU_MEDIA_PATH": str(tmp_path)}
        code = "import sanzaru.cli; sanzaru.cli.cli.main([], standalone_mode=False)"
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL
        )
        assert proc.returncode == 3, proc.stderr
        assert "SANZARU_TASKS='enabled' is not a recognised boolean" in proc.stderr
        assert "Traceback" not in proc.stderr

    def test_discover_advertises_the_extension_when_on(self, server):
        with TestClient(server.build_http_app()) as client:
            discover = _post(client, "server/discover")["result"]
        assert TASKS in discover["capabilities"]["extensions"]

    def test_a_client_that_did_not_declare_tasks_gets_the_plain_result(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "create_video", {"prompt": "a cat"}, tasks=False)
        assert reply["result"]["resultType"] == "complete"
        assert _payload(reply["result"])["status"] == "queued"


# ---------------------------------------------------------------------------
# Provider-backed: the job id is the task
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestProviderBacked:
    def test_video_job_becomes_a_task_and_completes_with_the_download(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        status = mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={"id": JOB, "status": "in_progress", "done": False, "error": None, "video_url": None},
        )
        download = mocker.patch(
            "sanzaru.tools.video.download_video", return_value={"filename": f"{JOB}.mp4", "format": "mp4"}
        )
        with TestClient(server.build_http_app()) as client:
            created = _call(client, "create_video", {"prompt": "a cat"})["result"]
            assert created["resultType"] == "task"
            assert created["status"] == "working"
            assert created["pollIntervalMs"] == 10_000
            task_id = created["taskId"]
            assert JOB not in task_id  # the id is a fresh bearer token, not the provider's

            working = _get(client, task_id)["result"]
            assert working["status"] == "working"
            assert "in_progress" in working["statusMessage"]
            download.assert_not_called()

            status.return_value = {
                "id": JOB,
                "status": "completed",
                "done": True,
                "error": None,
                "video_url": "https://cdn/x.mp4",
            }
            done = _get(client, task_id)["result"]
            again = _get(client, task_id)["result"]

        assert done["status"] == "completed"
        assert done["resultType"] == "complete"
        structured = _payload(done["result"])
        assert structured["id"] == JOB and structured["status"] == "completed"
        assert structured["file"] == f"{JOB}.mp4"
        assert list(structured)[:5] == ["file", "media_type", "job_id", "title", "cost_usd"]
        assert (structured["media_type"], structured["job_id"]) == ("video", JOB)
        assert (structured["title"], structured["cost_usd"]) == ("a cat", 1.0)
        assert working["statusMessage"].startswith('create_video "a cat": ')
        assert structured["cost"] == _QUEUED["cost"]  # the submission's fields survive
        # A completed record answers from storage: no second status read, no second download.
        assert again == done
        download.assert_called_once_with(JOB)

    def test_a_failed_render_is_a_completed_task_with_an_error_result(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={
                "id": JOB,
                "status": "nsfw",
                "done": True,
                "error": "rejected by moderation",
                "video_url": None,
            },
        )
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            done = _get(client, task_id)["result"]
        # SEP-2663: `failed` is for JSON-RPC errors; a tool that ran and failed is `completed`.
        assert done["status"] == "completed"
        assert done["result"]["isError"] is True
        assert "rejected by moderation" in done["result"]["content"][0]["text"]

    def test_a_status_read_failure_keeps_the_task_working(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch("sanzaru.tools.video.get_video_status", side_effect=RuntimeError("503 upstream"))
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            reply = _get(client, task_id)["result"]
        assert reply["status"] == "working"
        assert "will retry" in reply["statusMessage"]

    def test_a_dry_run_submits_nothing_and_stays_a_plain_result(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value={**_QUEUED, "id": None, "status": "dry_run"})
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "create_video", {"prompt": "x", "dry_run": True})["result"]
        assert reply["resultType"] == "complete"
        assert _payload(reply)["status"] == "dry_run"

    def test_a_refused_submit_stays_a_plain_error(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", side_effect=ValueError("estimate $9.00 exceeds max_cost_usd"))
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "create_video", {"prompt": "x", "max_cost_usd": 1})["result"]
        assert reply["resultType"] == "complete"
        assert reply["isError"] is True

    def test_cancel_asks_the_provider_and_the_next_poll_settles_it(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        status = mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={"id": JOB, "status": "queued", "done": False, "error": None, "video_url": None},
        )
        cancel = mocker.patch("sanzaru.tools.video.cancel_video", return_value={"id": JOB, "canceled": True})
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            ack = _post(client, "tasks/cancel", {"taskId": task_id}, name=task_id)["result"]
            status.return_value = {"id": JOB, "status": "canceled", "done": True, "error": None, "video_url": None}
            done = _get(client, task_id)["result"]
        assert ack["resultType"] == "complete"
        cancel.assert_called_once_with(JOB)
        assert done["status"] == "cancelled"

    def test_create_image_is_provider_backed_too(self, server, mocker):
        mocker.patch(
            "sanzaru.tools.image.create_image",
            return_value={"id": "resp_abc", "status": "queued", "created_at": 1.0},
        )
        mocker.patch(
            "sanzaru.tools.image.get_image_status",
            return_value={"id": "resp_abc", "status": "completed", "created_at": 1.0},
        )
        download = mocker.patch(
            "sanzaru.tools.image.download_image",
            return_value={"filename": "resp_abc.png", "size": (1024, 1024), "format": "png"},
        )
        with TestClient(server.build_http_app()) as client:
            created = _call(client, "create_image", {"prompt": "an icon"})["result"]
            done = _get(client, created["taskId"])["result"]
        assert created["resultType"] == "task"
        assert _payload(done["result"])["file"] == "resp_abc.png"
        # Named by the job, not a timestamp: a repeated download overwrites instead of piling up copies.
        download.assert_called_once_with("resp_abc", filename="resp_abc.png")

    def test_a_named_image_is_saved_under_its_name(self, server, mocker):
        mocker.patch(
            "sanzaru.tools.image.create_image",
            return_value={"id": "resp_abc", "status": "queued", "created_at": 1.0, "filename": "logo.png"},
        )
        mocker.patch("sanzaru.tools.image.get_image_status", return_value={"id": "resp_abc", "status": "completed"})
        download = mocker.patch(
            "sanzaru.tools.image.download_image",
            return_value={"filename": "logo.png", "size": (1024, 512), "format": "png"},
        )
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_image", {"prompt": "x" * 200, "filename": "logo.png"})["result"]["taskId"]
            done = _get(client, task_id)["result"]
        payload = _payload(done["result"])
        download.assert_called_once_with("resp_abc", filename="logo.png")
        assert payload["file"] == "logo.png" and payload["size"] == [1024, 512]
        assert payload["title"].endswith("…") and len(payload["title"]) == 80

    def test_a_finished_image_job_with_no_image_ends_instead_of_retrying(self, server, mocker):
        mocker.patch("sanzaru.tools.image.create_image", return_value={"id": "resp_abc", "status": "queued"})
        mocker.patch("sanzaru.tools.image.get_image_status", return_value={"id": "resp_abc", "status": "completed"})
        download = mocker.patch(
            "sanzaru.tools.image.download_image",
            side_effect=ValueError("No image generation found in response resp_abc"),
        )
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_image", {"prompt": "x"})["result"]["taskId"]
            done = _get(client, task_id)["result"]
            again = _get(client, task_id)["result"]
        assert done["status"] == "completed"
        assert done["result"]["isError"] is True
        assert "No image generation found" in done["result"]["content"][0]["text"]
        assert again == done
        download.assert_called_once()

    def test_a_job_the_provider_no_longer_knows_ends_the_task(self, server, mocker):
        from sanzaru.higgsfield.errors import error_from_response

        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch("sanzaru.tools.video.get_video_status", side_effect=error_from_response(404, "not found"))
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            done = _get(client, task_id)["result"]
        assert done["status"] == "completed"
        assert done["result"]["isError"] is True

    @pytest.mark.parametrize("kind", ["higgsfield_200", "json"])
    def test_a_garbled_status_reply_is_retried_not_final(self, server, mocker, kind):
        import json as _json

        from sanzaru.higgsfield.errors import HiggsfieldAPIError

        exc = (
            HiggsfieldAPIError("unexpected status response", status_code=200, detail="<html>", kind="other")
            if kind == "higgsfield_200"
            else _json.JSONDecodeError("Expecting value", "<html>", 0)
        )
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch("sanzaru.tools.video.get_video_status", side_effect=exc)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            reply = _get(client, task_id)["result"]
        # One bad gateway page must not end a paid render.
        assert reply["status"] == "working"

    def test_transient_failures_end_the_task_after_the_retry_window(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.PROVIDER_RETRY_SECONDS", 0.2)
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        status = mocker.patch("sanzaru.tools.video.get_video_status", side_effect=RuntimeError("503 upstream"))
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            first = _get(client, task_id)["result"]
            time.sleep(0.3)
            done = _get(client, task_id)["result"]
        assert first["status"] == "working"
        assert done["status"] == "completed"
        text = done["result"]["content"][0]["text"]
        assert done["result"]["isError"] is True
        assert f"wait_for(['{JOB}'], download=true)" in text  # the job is not lost, only the task
        assert status.call_count == 2

    def test_a_recovered_status_read_resets_the_retry_window(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.PROVIDER_RETRY_SECONDS", 0.2)
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        queued = {"id": JOB, "status": "queued", "done": False, "error": None, "video_url": None}
        status = mocker.patch("sanzaru.tools.video.get_video_status", side_effect=RuntimeError("503"))
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            _get(client, task_id)
            status.side_effect, status.return_value = None, queued
            _get(client, task_id)
            time.sleep(0.3)
            status.side_effect = RuntimeError("503 again")
            reply = _get(client, task_id)["result"]
        # The window counts failures in a row: an earlier, recovered outage does not end the task.
        assert reply["status"] == "working"

    @pytest.mark.parametrize("source", ["higgsfield_401", "higgsfield_403_credits", "openai_401"])
    def test_an_account_error_is_retried_and_ends_with_the_way_back(self, server, monkeypatch, mocker, source):
        """A rotated key or an empty balance says nothing about the billed job: fixing it must still work."""
        import openai

        from sanzaru.higgsfield.errors import error_from_response

        monkeypatch.setattr("sanzaru.mcp_tasks.extension.PROVIDER_RETRY_SECONDS", 0.2)
        if source == "openai_401":
            job, tool = "resp_abc", "create_image"
            response = httpx.Response(401, request=httpx.Request("GET", "https://api.openai.com/v1/responses/x"))
            exc: Exception = openai.AuthenticationError("Incorrect API key", response=response, body=None)
            mocker.patch("sanzaru.tools.image.create_image", return_value={"id": job, "status": "queued"})
            mocker.patch("sanzaru.tools.image.get_image_status", side_effect=exc)
        else:
            job, tool = JOB, "create_video"
            exc = error_from_response(401 if source == "higgsfield_401" else 403, "no")
            mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
            mocker.patch("sanzaru.tools.video.get_video_status", side_effect=exc)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, tool, {"prompt": "x"})["result"]["taskId"]
            first = _get(client, task_id)["result"]
            time.sleep(0.3)
            done = _get(client, task_id)["result"]
        assert first["status"] == "working"
        assert done["status"] == "completed" and done["result"]["isError"] is True
        assert f"wait_for(['{job}'], download=true)" in done["result"]["content"][0]["text"]

    def test_an_expired_output_ends_the_task_even_though_it_answers_403(self, server, mocker):
        from sanzaru.higgsfield.errors import HiggsfieldAPIError

        expired = HiggsfieldAPIError(
            "The output is no longer available", status_code=403, detail="output expired", kind="not_found"
        )
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={"id": JOB, "status": "completed", "done": True, "error": None, "video_url": "https://cdn/x"},
        )
        mocker.patch("sanzaru.tools.video.download_video", side_effect=expired)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            done = _get(client, task_id)["result"]
        assert done["status"] == "completed" and done["result"]["isError"] is True
        assert "no longer available" in done["result"]["content"][0]["text"]


# ---------------------------------------------------------------------------
# Background: work that outlives its request
# ---------------------------------------------------------------------------


_SCRIPT = {
    "script": {
        "speakers": [{"id": "h", "name": "Host", "voice": "marin"}],
        "segments": [{"speaker": "h", "text": "Hello."}],
    }
}
_HOSTS = [{"id": i, "name": i, "voice": v, "persona": "curious"} for i, v in (("a", "marin"), ("b", "cedar"))]


def _gate():
    """A tool body that blocks until the test releases it, recording who it ran as."""
    release = threading.Event()
    seen: dict[str, object] = {}

    async def body(*args, **kwargs):
        import anyio

        ctx = get_user_context()
        seen["user"] = ctx.email if ctx else None
        while not release.is_set():
            await anyio.sleep(0.01)
        return {"filename": "ep.mp3"}

    return release, seen, body


@pytest.mark.integration
class TestBackground:
    def test_a_podcast_runs_after_the_request_returned(self, server, mocker):
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            created = _call(client, "generate_podcast", _SCRIPT)["result"]
            assert created["resultType"] == "task"
            assert _get(client, created["taskId"])["result"]["status"] == "working"
            release.set()
            done = _until(client, created["taskId"], lambda r: r["result"]["status"] != "working")["result"]
        assert done["status"] == "completed"
        assert _payload(done["result"])["filename"] == "ep.mp3"

    @pytest.mark.parametrize("dry_run", [True, False])
    @pytest.mark.parametrize("as_text", [False, True])  # some clients send a sub-model as JSON text
    def test_only_a_real_simulation_becomes_a_task(self, server, mocker, dry_run, as_text):
        mocker.patch(
            "sanzaru.tools.simulate_podcast.simulate_podcast",
            return_value=SimulatedPodcastResult(run_id="abcd1234", title="Tails", dry_run=dry_run),
        )
        brief = {"premise": "why tails drop", "hosts": _HOSTS, "dry_run": dry_run}
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "simulate_podcast", {"brief": json.dumps(brief) if as_text else brief})["result"]
        assert not reply.get("isError"), reply
        assert reply["resultType"] == ("complete" if dry_run else "task")

    @pytest.mark.parametrize("arguments", [{}, {"script": {"speakers": []}}, {**_SCRIPT, "provider": "nope"}])
    def test_arguments_the_schema_refuses_are_answered_inline(self, server, media, arguments):
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "generate_podcast", arguments)["result"]
        assert reply["resultType"] == "complete" and reply["isError"] is True
        assert "validation error" in reply["content"][0]["text"]
        assert not list(media["audio"].iterdir())

    @pytest.mark.parametrize(
        ("tool", "arguments", "says"),
        [
            (
                "generate_podcast",
                {"script": {**_SCRIPT["script"], "segments": [{"speaker": "nobody", "text": "Hi."}]}},
                "nobody",
            ),
            ("generate_podcast", {**_SCRIPT, "output_filename": "ep.html"}, "audio extension"),
            ("simulate_podcast", {"brief": {}}, "nothing to record"),
        ],
    )
    def test_arguments_the_tool_refuses_are_answered_inline_too(self, server, media, tool, arguments, says):
        """The dogfooded bug: an unknown speaker became a task that failed a moment later."""
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, tool, arguments)["result"]
        assert reply["resultType"] == "complete" and reply["isError"] is True
        assert says in reply["content"][0]["text"]
        assert not list(media["audio"].iterdir())

    def test_a_podcast_result_leads_with_the_core_fields_and_keeps_its_own(self, server, mocker):
        mocker.patch(
            "sanzaru.tools.podcast.generate_podcast",
            return_value={"output_file": "ep.mp3", "title": "Tails", "verified": True},
        )
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        payload = _payload(done["result"])
        assert list(payload)[:3] == ["file", "media_type", "title"]
        assert payload["file"] == payload["output_file"] == "ep.mp3"
        assert payload["media_type"] == "audio" and payload["verified"] is True

    def test_parallel_failures_reach_the_caller_as_their_causes(self, server, mocker):
        group = ExceptionGroup("unhandled errors in a TaskGroup", [ValueError("voice gone"), ValueError("voice gone")])
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=group)
        script = {"script": {**_SCRIPT["script"], "title": "Batch 3"}}
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", script)["result"]["taskId"]
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        text = done["result"]["content"][0]["text"]
        assert "TaskGroup" not in text and text.count("voice gone") == 1
        assert 'generate_podcast "Batch 3"' in text
        assert "failed after" in done["statusMessage"]

    def test_a_short_synchronous_tool_answers_inline(self, server, mocker):
        mocker.patch("sanzaru.tools.images_api.generate_image", return_value={"filename": "out.png"})
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "generate_image", {"prompt": "x"})["result"]
        assert reply["resultType"] == "complete"
        assert _payload(reply)["filename"] == "out.png"

    def test_closing_one_app_leaves_tasks_on_for_another(self, server, mocker):
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            with TestClient(server.build_http_app()):
                pass
            created = _call(client, "generate_podcast", _SCRIPT)["result"]
            release.set()
            assert created["resultType"] == "task"
            done = _until(client, created["taskId"], lambda r: r["result"]["status"] != "working")["result"]
        assert done["status"] == "completed"

    def test_a_tool_error_completes_the_task_with_is_error(self, server, mocker):
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=ValueError("prompt refused"))
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        assert done["status"] == "completed"
        assert done["result"]["isError"] is True
        assert "prompt refused" in done["result"]["content"][0]["text"]

    def test_cancel_stops_the_work(self, server, mocker):
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            _post(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        release.set()
        assert done["status"] == "cancelled"

    def test_a_record_whose_worker_stopped_beating_is_reported_failed(self, server, mocker):
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            # Simulate another replica's dead worker: not ours, and silent for too long.
            mocker.patch.object(server._task_runner, "owns", return_value=False)
            mocker.patch(
                "sanzaru.mcp_tasks.extension.time.time",
                return_value=time.time() + 10 * 60,
            )
            reply = _get(client, task_id)["result"]
            release.set()
        assert reply["status"] == "failed"
        assert "stopped reporting progress" in reply["error"]["message"]

    def test_runs_as_the_caller_and_no_one_else_can_read_it(self, server, monkeypatch, mocker):
        monkeypatch.setenv("SANZARU_IDENTITY_HEADER", "x-forwarded-email")
        release, seen, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT, email="alice@example.com")["result"]["taskId"]
            mallory = _get(client, task_id, email="mallory@example.com")
            anonymous = _get(client, task_id)
            release.set()
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working", email="alice@example.com")[
                "result"
            ]
        # The spawned work kept the request's identity: storage scoping follows it.
        assert seen["user"] == "alice@example.com"
        assert done["status"] == "completed"
        for reply in (mallory, anonymous):
            assert reply["error"]["code"] == -32602
            assert reply["error"]["message"] == "Failed to retrieve task: Task not found"


# ---------------------------------------------------------------------------
# Ids and records
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestIdsAndRecords:
    @pytest.mark.parametrize("task_id", ["nope", "tkv_doesnotexist", "tkz_abc", "hf_" + "0" * 32, "../../etc"])
    def test_unknown_ids_are_invalid_params(self, server, task_id):
        with TestClient(server.build_http_app()) as client:
            reply = _get(client, task_id)
        assert reply["error"]["code"] == -32602

    def test_a_storage_error_is_not_reported_as_an_unknown_task(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        with TestClient(server.build_http_app(), raise_server_exceptions=False) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            mocker.patch.object(LocalStorageBackend, "read", side_effect=OSError(24, "Too many open files"))
            reply = _get(client, task_id)
        assert reply["error"]["code"] == -32603  # -32602 would tell the client the task is gone

    def test_the_record_file_is_named_by_digest_not_by_id(self, server, media, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
        names = [p.name for p in media["video"].iterdir()]
        assert sorted(names) == sorted([store.record_name(task_id), store.first_copy_name(task_id)])
        assert not any(task_id in name for name in names)

    def test_record_names_are_reserved_from_caller_chosen_outputs(self):
        from sanzaru.utils import reject_reserved_name

        name = store.record_name("tkv_x")
        with pytest.raises(ValueError, match="reserved"):
            reject_reserved_name(name)
        with pytest.raises(ValueError, match="reserved"):
            reject_reserved_name(store.cancel_marker_name("tkv_x"))
        with pytest.raises(ValueError, match="reserved"):
            reject_reserved_name(store.first_copy_name("tkv_x"))


# ---------------------------------------------------------------------------
# Paths that protect a submitted (billed) job, and the documented edge cases
# ---------------------------------------------------------------------------


def _legacy_call(client, tool, arguments):
    """A handshake-era (stateless, pre-2026) tools/call that nonetheless carries the tasks key."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool,
            "arguments": arguments,
            "_meta": {"io.modelcontextprotocol/clientCapabilities": {"extensions": {TASKS: {}}}},
        },
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "host": "127.0.0.1:8000",
    }
    response = client.post("/mcp", json=body, headers=headers)
    text = response.text
    if not text.lstrip().startswith("{"):
        text = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")][-1]
    return json.loads(text)


@pytest.mark.integration
class TestNeverLoseASubmittedJob:
    def test_a_legacy_wire_never_gets_a_task_even_with_the_capability_key(self, server, mocker):
        """The runner validates a legacy tools/call result as CallToolResult, so a task there
        would arrive malformed, after the job was already submitted and billed."""
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        with TestClient(server.build_http_app()) as client:
            reply = _legacy_call(client, "create_video", {"prompt": "a cat"})
        assert "error" not in reply, reply
        assert reply["result"].get("resultType") != "task"
        assert _payload(reply["result"])["id"] == JOB

    def test_a_failed_record_write_returns_the_job_inline(self, server, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch("sanzaru.mcp_tasks.extension.store.save", side_effect=OSError("disk full"))
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "create_video", {"prompt": "a cat"})["result"]
        # Same answer as with tasks off: the id survives, and wait_for can still collect it.
        assert reply["resultType"] == "complete"
        assert _payload(reply)["id"] == JOB

    def test_a_background_call_whose_record_cannot_be_written_runs_inline(self, server, mocker):
        mocker.patch(
            "sanzaru.tools.podcast.generate_podcast",
            return_value={"filename": "ep.mp3"},
        )
        mocker.patch("sanzaru.mcp_tasks.extension.store.save", side_effect=PermissionError("read-only volume"))
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, "generate_podcast", _SCRIPT)
        # Same answer as with tasks off, rather than a JSON-RPC error for a call that would have worked.
        assert "error" not in reply, reply
        assert reply["result"]["resultType"] == "complete"
        assert _payload(reply["result"])["filename"] == "ep.mp3"

    @pytest.mark.parametrize("damage", [b"", b'{"version": 1, "task_'])
    def test_a_record_cut_off_mid_write_keeps_the_job_and_repairs_itself(
        self, server, media, monkeypatch, mocker, damage
    ):
        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        status = mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={"id": JOB, "status": "completed", "done": True, "error": None, "video_url": "https://x/v"},
        )
        mocker.patch("sanzaru.tools.video.download_video", return_value={"filename": f"{JOB}.mp4"})
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
            path = media["video"] / store.record_name(task_id)
            path.write_bytes(damage)  # killed between the truncate and the write
            done = _get(client, task_id)["result"]
        assert status.call_args.args == (JOB,)
        assert done["status"] == "completed"
        assert json.loads(path.read_bytes())["status"] == "completed"

    def test_a_video_task_survives_a_server_restart(self, monkeypatch, tmp_path, media, mocker):
        mocker.patch("sanzaru.tools.video.create_video", return_value=_QUEUED)
        mocker.patch(
            "sanzaru.tools.video.get_video_status",
            return_value={"id": JOB, "status": "in_progress", "done": False, "error": None, "video_url": None},
        )
        first = _load_server(monkeypatch, tmp_path, tasks="1")
        with TestClient(first.build_http_app()) as client:
            task_id = _call(client, "create_video", {"prompt": "x"})["result"]["taskId"]
        # A fresh process: new module, new PROCESS_ID, no shared memory with the first.
        sys.modules.pop("sanzaru.server", None)
        second = _load_server(monkeypatch, tmp_path, tasks="1")
        try:
            with TestClient(second.build_http_app()) as client:
                reply = _get(client, task_id)["result"]
        finally:
            sys.modules.pop("sanzaru.server", None)
        assert reply["status"] == "working"
        assert JOB in reply["statusMessage"]


@pytest.mark.integration
class TestBackgroundLifecycle:
    def test_a_cancel_for_another_process_is_picked_up_by_the_owners_heartbeat(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.HEARTBEAT_SECONDS", 0.05)
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            # As if tasks/cancel landed on a replica that does not run this task.
            mocker.patch.object(server._task_runner, "cancel", return_value=False)
            _post(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        release.set()
        assert done["status"] == "cancelled"

    def test_a_heartbeat_error_neither_fails_the_task_nor_the_server(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.HEARTBEAT_SECONDS", 0.02)
        # Not an OSError/ValueError: e.g. Databricks' KeyError for a token reply with no access_token.
        mocker.patch("sanzaru.mcp_tasks.store.cancel_requested", side_effect=KeyError("access_token"))
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            first = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            second = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            time.sleep(0.2)  # several failing beats
            release.set()
            done = [_until(client, t, lambda r: r["result"]["status"] != "working")["result"] for t in (first, second)]
        assert [d["status"] for d in done] == ["completed", "completed"]

    def test_the_owner_never_overwrites_a_task_another_replica_ended(self, server, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.HEARTBEAT_SECONDS", 0.02)
        ended = threading.Event()
        real_load, real_save = store.load, store.save

        async def another_replica_ends_it(record):
            # Another replica saw no beat for 120 s and told the client the task failed.
            # Written from inside the beat, on the server's loop, so the test does not race
            # the owner's own read-then-write (that race is narrowed, not closed, by design).
            if not ended.is_set():
                stored = await real_load(record.task_id)
                stored.status, stored.error = "failed", {"code": -32603, "message": "stopped reporting progress"}
                await real_save(stored)
                ended.set()
            return False

        mocker.patch("sanzaru.mcp_tasks.store.cancel_requested", side_effect=another_replica_ends_it)
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            deadline = time.monotonic() + 5
            while server._task_runner.owns(task_id) and time.monotonic() < deadline:
                time.sleep(0.01)
            still_running = server._task_runner.owns(task_id)
            release.set()
            reply = _get(client, task_id)["result"]
        # The work stopped (the client may be re-running it), and `failed` stayed final (SEP-2663).
        assert ended.is_set()
        assert still_running is False
        assert reply["status"] == "failed"
        assert "stopped reporting progress" in reply["error"]["message"]

    @pytest.mark.parametrize("storage_recovers", [True, False])
    def test_a_finished_podcast_is_never_reported_lost_over_its_last_write(
        self, server, media, monkeypatch, mocker, storage_recovers
    ):
        monkeypatch.setattr("sanzaru.mcp_tasks.extension.FINAL_SAVE_BACKOFF_SECONDS", (0.01, 0.01))
        real_save, failures = store.save, []

        async def flaky_save(record):
            if record.terminal and not (storage_recovers and failures):
                failures.append(record.status)
                raise httpx.ConnectError("storage is down")
            await real_save(record)

        mocker.patch("sanzaru.mcp_tasks.store.save", side_effect=flaky_save)
        mocker.patch("sanzaru.tools.podcast.generate_podcast", return_value={"filename": "ep.mp3"})
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            deadline = time.monotonic() + 5
            while len(failures) < (1 if storage_recovers else 3) and time.monotonic() < deadline:
                time.sleep(0.01)
            # Long past the staleness limit, which used to turn this into `failed: run it again`.
            mocker.patch("sanzaru.mcp_tasks.extension.time.time", return_value=time.time() + 600)
            done = _until(client, task_id, lambda r: r["result"]["status"] != "working")["result"]
        assert failures
        assert done["status"] == "completed"
        assert _payload(done["result"])["filename"] == "ep.mp3"

    def test_a_damaged_record_does_not_stop_a_live_podcast(self, server, media, monkeypatch, mocker):
        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        now = time.time()
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
            (media["audio"] / store.record_name(task_id)).write_bytes(b"")  # one heartbeat write cut off
            # Asked through a replica that does not run the task, ten minutes into the work.
            mocker.patch.object(server._task_runner, "owns", return_value=False)
            clock = mocker.patch("sanzaru.mcp_tasks.store.time.time", return_value=now + 600)
            first = _get(client, task_id)["result"]
            clock.return_value = now + 600 + 121  # nobody repaired it: the worker really is gone
            later = _get(client, task_id)["result"]
            release.set()
        assert first["status"] == "working"
        assert later["status"] == "failed"

    def test_shutdown_mid_task_records_it_failed(self, server, mocker):
        import anyio

        release, _, body = _gate()
        mocker.patch("sanzaru.tools.podcast.generate_podcast", side_effect=body)
        with TestClient(server.build_http_app()) as client:
            task_id = _call(client, "generate_podcast", _SCRIPT)["result"]["taskId"]
        # The lifespan exited with the work still running.
        record = anyio.run(store.load, task_id)
        release.set()
        assert record.status == "failed"
        assert record.error is not None and "shut down" in str(record.error["message"])


@pytest.mark.unit
class TestStore:
    def test_a_torn_read_is_retried_rather_than_reported_unknown(self, media, monkeypatch):
        import anyio

        record = store.TaskRecord(
            task_id=store.new_task_id("audio"), kind="background", tool="t", path_type="audio", owner=None
        )
        anyio.run(store.save, record)
        path = media["audio"] / store.record_name(record.task_id)
        whole = path.read_bytes()
        path.write_bytes(whole[: len(whole) // 2])  # a reader caught the write halfway

        real_sleep = anyio.sleep

        async def finish_the_write(seconds: float) -> None:
            path.write_bytes(whole)
            await real_sleep(0)

        monkeypatch.setattr("sanzaru.mcp_tasks.store.anyio.sleep", finish_the_write)
        loaded = anyio.run(store.load, record.task_id)
        assert loaded.task_id == record.task_id

    @pytest.mark.parametrize("error", [OSError(24, "Too many open files"), httpx.ConnectError("reset")])
    def test_a_storage_error_is_retried_and_never_reads_as_unknown(self, media, monkeypatch, mocker, error):
        import anyio

        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        record = store.TaskRecord(
            task_id=store.new_task_id("audio"), kind="background", tool="t", path_type="audio", owner=None
        )
        anyio.run(store.save, record)
        raw = (media["audio"] / store.record_name(record.task_id)).read_bytes()
        read = mocker.patch.object(LocalStorageBackend, "read", side_effect=[error, raw])
        assert anyio.run(store.load, record.task_id).task_id == record.task_id
        read.side_effect = error
        with pytest.raises(store.TaskStorageError):
            anyio.run(store.load, record.task_id)

    def test_a_passing_missing_file_answer_is_retried(self, media, monkeypatch, mocker):
        import anyio

        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        record = store.TaskRecord(
            task_id=store.new_task_id("audio"), kind="background", tool="t", path_type="audio", owner=None
        )
        anyio.run(store.save, record)
        raw = (media["audio"] / store.record_name(record.task_id)).read_bytes()
        mocker.patch.object(LocalStorageBackend, "read", side_effect=[ValueError("File not found: x"), raw])
        assert anyio.run(store.load, record.task_id).task_id == record.task_id

    def test_a_record_that_never_parses_is_unknown(self, media, monkeypatch):
        import anyio

        record = store.TaskRecord(
            task_id=store.new_task_id("audio"), kind="background", tool="t", path_type="audio", owner=None
        )
        anyio.run(store.save, record)
        (media["audio"] / store.record_name(record.task_id)).write_bytes(b"{not json")
        monkeypatch.setattr("sanzaru.mcp_tasks.store._READ_BACKOFF_SECONDS", 0)
        with pytest.raises(store.UnknownTaskError):
            anyio.run(store.load, record.task_id)


@pytest.mark.integration
class TestTaskIdsInTheWrongPlace:
    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [
            ("get_video_status", lambda i: {"video_id": i}),
            ("cancel_video", lambda i: {"video_id": i}),
            ("get_image_status", lambda i: {"response_id": i}),
            ("wait_for", lambda i: {"ids": [i]}),
            ("extend_video", lambda i: {"prompt": "x", "source_video": i}),
        ],
    )
    def test_the_refusal_says_what_the_id_is(self, server, tool, arguments):
        task_id = store.new_task_id("video")
        with TestClient(server.build_http_app()) as client:
            reply = _call(client, tool, arguments(task_id))["result"]
        text = reply["content"][0]["text"]
        assert reply["isError"] is True and "is an MCP task id, not a job id" in text
        assert task_id not in text  # a bearer token


@pytest.mark.integration
class TestRoutes:
    @staticmethod
    def _registered(server):
        import anyio

        return {tool.name for tool in anyio.run(server.mcp.list_tools)}

    def test_every_route_names_a_registered_tool(self, server):
        assert set(server.TASK_ROUTES) <= self._registered(server)
        assert "create_video" in server.TASK_ROUTES and "generate_podcast" in server.TASK_ROUTES

    def test_a_tool_the_server_does_not_serve_gets_no_task(self, monkeypatch, tmp_path, media):
        mod = _load_server(monkeypatch, tmp_path, tasks="1", hf_key=False)  # no key: no video tools
        try:
            assert "create_video" not in self._registered(mod)
            assert set(mod.TASK_ROUTES) <= self._registered(mod)
            with TestClient(mod.build_http_app()) as client:
                reply = _call(client, "create_video", {"prompt": "x"})
            assert reply.get("result", {}).get("resultType") != "task"
            assert not list(media["video"].glob("sanzaru-task_*"))
        finally:
            sys.modules.pop("sanzaru.server", None)
