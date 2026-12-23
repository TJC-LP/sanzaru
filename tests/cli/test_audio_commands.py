# SPDX-License-Identifier: MIT
"""Integration tests for `sanzaru audio` and `sanzaru podcast` (tool layer mocked)."""

import json

import pytest
from click.testing import CliRunner

from sanzaru.cli import cli

pytest.importorskip("pydub", reason="audio CLI tests exercise modules that import pydub")

from sanzaru.audio.models import AudioProcessingResult, ChatResult, TranscriptionResult, TTSResult  # noqa: E402
from sanzaru.tools.podcast import PodcastResult, SegmentVerdict  # noqa: E402


@pytest.mark.integration
def test_audio_transcribe_single_file(mocker):
    transcribe = mocker.patch(
        "sanzaru.tools.audio.transcribe_audio",
        mocker.AsyncMock(return_value=TranscriptionResult(text="hello world")),
    )

    result = CliRunner().invoke(cli, ["audio", "transcribe", "meeting.mp3"])

    assert result.exit_code == 0, result.stderr
    parsed = json.loads(result.stdout)
    assert parsed["result"]["text"] == "hello world"
    assert parsed["input"] == {"index": 0, "file": "meeting.mp3"}
    assert transcribe.call_args.kwargs["input_file_name"] == "meeting.mp3"
    assert transcribe.call_args.kwargs["model"] == "gpt-transcribe"


@pytest.mark.integration
def test_audio_transcribe_enhance_routes_to_enhancement(mocker):
    enhanced = mocker.patch(
        "sanzaru.tools.audio.transcribe_with_enhancement",
        mocker.AsyncMock(return_value=TranscriptionResult(text="professional text")),
    )
    plain = mocker.patch("sanzaru.tools.audio.transcribe_audio", mocker.AsyncMock())

    result = CliRunner().invoke(cli, ["audio", "transcribe", "talk.mp3", "--enhance", "professional"])

    assert result.exit_code == 0
    assert enhanced.call_args.kwargs["enhancement_type"] == "professional"
    plain.assert_not_called()


@pytest.mark.integration
def test_audio_transcribe_prompt_and_enhance_conflict():
    result = CliRunner().invoke(cli, ["audio", "transcribe", "talk.mp3", "--prompt", "names", "--enhance", "detailed"])

    assert result.exit_code == 2
    parsed = json.loads(result.stdout)
    assert parsed["error"]["type"] == "usage"


@pytest.mark.integration
def test_audio_transcribe_multi_file_partial_failure(mocker):
    async def fake_transcribe(input_file_name, **kwargs):
        if input_file_name == "bad.mp3":
            raise ValueError("unsupported codec")
        return TranscriptionResult(text=f"text of {input_file_name}")

    mocker.patch("sanzaru.tools.audio.transcribe_audio", fake_transcribe)

    result = CliRunner().invoke(cli, ["audio", "transcribe", "good.mp3", "bad.mp3"])

    assert result.exit_code == 6
    lines = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert len(lines) == 2
    failures = [line for line in lines if not line["ok"]]
    assert failures[0]["input"]["file"] == "bad.mp3"


@pytest.mark.integration
def test_audio_transcribe_accepts_inputs_from_two_directories(mocker, tmp_path):
    """#38: the episode in one directory, its QC windows in another.

    This exact call used to exit 2 with "all audio inputs must share one
    directory", forcing a copy first. Reads go through the real storage
    backend, so the per-file anchoring is what makes each file resolvable.
    """
    from sanzaru.storage import get_storage

    episodes, windows = tmp_path / "episodes", tmp_path / "windows"
    episodes.mkdir()
    windows.mkdir()
    (episodes / "ep.mp3").write_bytes(b"EPISODE")
    (windows / "w1.mp3").write_bytes(b"WINDOW")

    seen: dict[str, bytes] = {}

    async def fake_transcribe(input_file_name, **kwargs):
        seen[input_file_name] = await get_storage().read("audio", input_file_name)
        return TranscriptionResult(text=f"text of {input_file_name}")

    mocker.patch("sanzaru.tools.audio.transcribe_audio", fake_transcribe)

    result = CliRunner().invoke(cli, ["audio", "transcribe", str(episodes / "ep.mp3"), str(windows / "w1.mp3")])

    assert result.exit_code == 0, result.stderr
    assert seen == {"ep.mp3": b"EPISODE", "w1.mp3": b"WINDOW"}
    assert len(result.stdout.strip().splitlines()) == 2


@pytest.mark.integration
def test_audio_transcribe_refuses_two_inputs_with_one_basename(tmp_path):
    """All that survives of the old restriction: a genuinely ambiguous batch."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "ep.mp3").write_bytes(b"x")
    (b / "ep.mp3").write_bytes(b"y")

    result = CliRunner().invoke(cli, ["audio", "transcribe", str(a / "ep.mp3"), str(b / "ep.mp3")])

    assert result.exit_code == 2
    assert "both named" in result.stderr


@pytest.mark.integration
def test_audio_speak_writes_to_output(mocker, tmp_path):
    async def fake_tts(text_prompt, model, voice, instructions, speed, output_file_name, provider, voice_settings):
        (tmp_path / output_file_name).write_bytes(b"mp3")
        return TTSResult(output_file=output_file_name)

    tts = mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock(side_effect=fake_tts))

    result = CliRunner().invoke(
        cli, ["audio", "speak", "hello there", "--voice", "nova", "-o", str(tmp_path / "greeting.mp3")]
    )

    assert result.exit_code == 0, result.stderr
    assert tts.call_args.kwargs["output_file_name"] == "greeting.mp3"
    assert tts.call_args.kwargs["voice"] == "nova"
    parsed = json.loads(result.stdout)
    assert parsed["result"]["file"]["path"] == str(tmp_path / "greeting.mp3")
    assert (tmp_path / "greeting.mp3").exists()


@pytest.mark.integration
def test_audio_convert_moves_output_across_dirs(mocker, tmp_path):
    """Input pins the audio dir; -o elsewhere triggers the tmp-write + move path."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "raw.wav"
    src.write_bytes(b"wav")

    async def fake_convert(input_file_name, target_format, output_file_name):
        (in_dir / output_file_name).write_bytes(b"converted")
        return AudioProcessingResult(output_file=output_file_name)

    convert = mocker.patch("sanzaru.tools.audio.convert_audio", mocker.AsyncMock(side_effect=fake_convert))

    result = CliRunner().invoke(cli, ["audio", "convert", str(src), "-o", str(out_dir / "final.mp3")])

    assert result.exit_code == 0, result.stderr
    staged = convert.call_args.kwargs["output_file_name"]
    # Unguessable staging name (CWE-59): nothing sharing the input's directory
    # can pre-plant a symlink for the tool's write to follow.
    assert staged.startswith("sanzaru_tmp_") and staged.endswith(".mp3")
    parsed = json.loads(result.stdout)
    assert parsed["result"]["file"]["path"] == str(out_dir / "final.mp3")
    # #54: the envelope must not leak the internal staging name — that file is
    # gone by the time the caller reads this.
    assert parsed["result"]["output_file"] == "final.mp3"
    assert (out_dir / "final.mp3").read_bytes() == b"converted"
    assert list(in_dir.iterdir()) == [in_dir / "raw.wav"]  # staging file cleaned up


@pytest.mark.integration
def test_a_symlink_at_the_output_path_stops_the_command(mocker, tmp_path):
    """CWE-59 end to end: `-o` leaves the media sandbox, so security.py's
    check_not_symlink never sees this path. A link planted at it used to make
    the CLI truncate the link's target with the operator's privileges."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "raw.wav").write_bytes(b"wav")
    victim = tmp_path / "bashrc"
    victim.write_text("# the operator's shell")
    (out_dir / "final.mp3").symlink_to(victim)
    convert = mocker.patch("sanzaru.tools.audio.convert_audio", mocker.AsyncMock())

    result = CliRunner().invoke(cli, ["audio", "convert", str(in_dir / "raw.wav"), "-o", str(out_dir / "final.mp3")])

    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["type"] == "usage"
    assert victim.read_text() == "# the operator's shell"
    convert.assert_not_called()  # refused before anything was generated


@pytest.mark.integration
def test_compress_across_dirs_keeps_the_input_when_nothing_needed(tmp_path):
    """#59: `-o` into another directory used to *move the input away*.

    Deliberately not mocked at `sanzaru.tools.*` like its neighbours. The bug
    was the interaction between the service returning the input's own name and
    the CLI's cross-directory `shutil.move` — a fake tool that returns the
    fixed contract cannot reproduce it. An already-small file reaches neither
    the API nor pydub, so the real path is free to run here.
    """
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "small.mp3"
    src.write_bytes(b"well under the budget")

    result = CliRunner().invoke(cli, ["audio", "compress", str(src), "-o", str(out_dir / "small.mp3")])

    assert result.exit_code == 0, result.stderr
    assert src.exists(), "#59: the input must survive a compress that had nothing to do"
    assert src.read_bytes() == b"well under the budget"
    assert (out_dir / "small.mp3").read_bytes() == b"well under the budget"
    parsed = json.loads(result.stdout)
    assert parsed["result"]["file"]["path"] == str(out_dir / "small.mp3")
    assert parsed["result"]["output_file"] == "small.mp3"


@pytest.mark.integration
def test_compress_in_place_honors_the_requested_name(tmp_path):
    """#59's quieter symptom: same directory, so no move — and `-o` was ignored.

    The envelope reported the input's name while the caller had asked for
    another, which is the two-answers problem #54 set out to remove.
    """
    src = tmp_path / "small.mp3"
    src.write_bytes(b"tiny")

    result = CliRunner().invoke(cli, ["audio", "compress", str(src), "-o", str(tmp_path / "renamed.mp3")])

    assert result.exit_code == 0, result.stderr
    assert src.exists()
    assert (tmp_path / "renamed.mp3").read_bytes() == b"tiny"
    assert json.loads(result.stdout)["result"]["output_file"] == "renamed.mp3"


@pytest.mark.integration
def test_compress_without_an_output_stays_a_no_op(tmp_path):
    """No `-o` and nothing to do: still no copy, still the input's own name."""
    src = tmp_path / "small.mp3"
    src.write_bytes(b"tiny")

    result = CliRunner().invoke(cli, ["audio", "compress", str(src)])

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["result"]["output_file"] == "small.mp3"
    assert [p.name for p in tmp_path.iterdir()] == ["small.mp3"]


@pytest.mark.integration
def test_audio_files_latest(mocker):
    from sanzaru.audio.models import FilePathSupportParams

    mocker.patch(
        "sanzaru.tools.audio.get_latest_audio",
        mocker.AsyncMock(
            return_value=FilePathSupportParams(file_name="newest.mp3", modified_time=100.0, size_bytes=10, format="mp3")
        ),
    )

    result = CliRunner().invoke(cli, ["audio", "files", "--latest"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["result"]["file_name"] == "newest.mp3"


@pytest.mark.integration
def test_audio_chat(mocker):
    chat = mocker.patch(
        "sanzaru.tools.audio.chat_with_audio",
        mocker.AsyncMock(return_value=ChatResult(text="two speakers")),
    )

    result = CliRunner().invoke(cli, ["audio", "chat", "call.mp3", "--prompt", "how many speakers?"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["result"]["text"] == "two speakers"
    assert chat.call_args.kwargs["user_prompt"] == "how many speakers?"


@pytest.mark.integration
def test_podcast_generate_from_stdin_script(mocker, tmp_path):
    script = {
        "title": "Test Cast",
        "speakers": [{"id": "h", "name": "Host", "voice": "nova", "speed": 1.0, "instructions": "warm"}],
        "segments": [{"speaker": "h", "text": "Welcome!"}],
        "config": {},
    }

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        # Mirrors the tool: write under the requested name, report that name.
        written = filename or "podcast_1.mp3"
        (tmp_path / written).write_bytes(b"audio")
        return PodcastResult(
            output_file=written,
            title=parsed_script["title"],
            segment_count=1,
            estimated_duration_seconds=3.2,
            speakers=["Host"],
            transcript="Host: Welcome!",
        )

    generate = mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "-o", str(tmp_path / "episode.mp3")],
        input=json.dumps(script),
    )

    assert result.exit_code == 0, result.stderr
    assert generate.call_args.args[0]["title"] == "Test Cast"
    assert generate.call_args.kwargs["filename"] == "episode.mp3"
    parsed = json.loads(result.stdout)
    assert parsed["result"]["file"]["path"] == str(tmp_path / "episode.mp3")
    # #54: output_file used to report the tool's autogenerated name while the
    # bytes lived at file.path under the -o name. One name, and it is the real one.
    assert parsed["result"]["output_file"] == "episode.mp3"
    assert (tmp_path / "episode.mp3").read_bytes() == b"audio"


def _verified_result(verdicts: list[SegmentVerdict], verified: bool) -> PodcastResult:
    return PodcastResult(
        output_file="ep.mp3",
        title="Verify",
        segment_count=len(verdicts),
        estimated_duration_seconds=3.0,
        speakers=["Host"],
        transcript="Host: ...",
        verified=verified,
        segment_verdicts=verdicts,
    )


def _run_generate_with(mocker, tmp_path, result: PodcastResult):
    script = {"speakers": [{"name": "Host", "voice": "ash"}], "segments": [{"speaker": "Host", "text": "Hi."}]}
    mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(return_value=result))
    mocker.patch("sanzaru.cli.podcast.finalize_output", mocker.AsyncMock(return_value=str(tmp_path / "ep.mp3")))
    return CliRunner().invoke(cli, ["podcast", "generate", "-", "--verify"], input=json.dumps(script))


@pytest.mark.integration
def test_podcast_generate_reports_unchecked_segments_as_unknown_not_missing(mocker, tmp_path):
    """Finding 09, the user-facing half. A segment nobody could transcribe is
    *unknown*; the old single line reported it as "0 of N NOT found" — a
    clean bill for audio nobody had listened to."""
    unchecked = SegmentVerdict(
        index=0, speaker="Host", ok=True, checked=False, reason="not_transcribed", similarity=0.0
    )
    result = _run_generate_with(mocker, tmp_path, _verified_result([unchecked], verified=False))

    assert result.exit_code == 0, result.stderr
    assert "NOT verified: 1 of 1 segments could not be checked" in result.stderr
    assert "segment 1 (Host): not_transcribed" in result.stderr
    assert "nothing confirms these segments are in it" in result.stderr
    assert "NOT found" not in result.stderr
    assert json.loads(result.stdout)["result"]["verified"] is False


@pytest.mark.integration
def test_podcast_generate_reports_missing_and_unchecked_segments_separately(mocker, tmp_path):
    missing = SegmentVerdict(index=0, speaker="Host", ok=False, reason="tail_missing", similarity=0.4, retried=True)
    unchecked = SegmentVerdict(index=1, speaker="Host", ok=True, checked=False, reason="too_large_to_verify")
    result = _run_generate_with(mocker, tmp_path, _verified_result([missing, unchecked], verified=False))

    assert result.exit_code == 0, result.stderr
    assert "verified: 1 of 2 segments NOT found after a retry" in result.stderr
    assert "segment 1 (Host): tail_missing, similarity 0.4" in result.stderr
    assert "NOT verified: 1 of 2 segments could not be checked" in result.stderr
    assert "segment 2 (Host): too_large_to_verify" in result.stderr


@pytest.mark.integration
def test_podcast_generate_confirms_a_verified_episode(mocker, tmp_path):
    ok = SegmentVerdict(index=0, speaker="Host", ok=True)
    result = _run_generate_with(mocker, tmp_path, _verified_result([ok], verified=True))

    assert result.exit_code == 0, result.stderr
    assert "verified: all 1 segments present in the audio" in result.stderr
    assert "NOT" not in result.stderr


@pytest.mark.integration
def test_podcast_generate_refuses_a_checkpoint_name_as_a_usage_error(mocker, tmp_path):
    """Not mocked at `generate_podcast`: the property is that the tool's
    pre-flight refusal reaches the CLI as *usage* (exit 2), the same code the
    separator and reserved-name refusals of the same `-o` argument get — not
    as an internal fault (exit 1) an agent would not think to fix its input for."""
    (tmp_path / "Show_a1b2c3d4_act1.mp3").write_bytes(b"VICTIM-PAID-AUDIO")
    (tmp_path / "Show_a1b2c3d4_act1.json").write_text(
        json.dumps({"act_id": "act1", "title": "Act 1", "stop_reason": "complete", "usage": {}, "turns": []})
    )
    synth = mocker.patch("sanzaru.tools.podcast.synthesize_speech", mocker.AsyncMock())
    script = {"speakers": [{"name": "Host", "voice": "ash"}], "segments": [{"speaker": "Host", "text": "Hi."}]}

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "-o", str(tmp_path / "Show_a1b2c3d4_act1.mp3")],
        input=json.dumps(script),
    )

    assert result.exit_code == 2, result.stderr
    error = json.loads(result.stdout)["error"]
    assert error["type"] == "usage"
    assert "refusing to overwrite" in error["message"]
    synth.assert_not_called()
    assert (tmp_path / "Show_a1b2c3d4_act1.mp3").read_bytes() == b"VICTIM-PAID-AUDIO"


@pytest.mark.integration
@pytest.mark.parametrize("bad", ["simrun_a1b2c3d4.json", "episode.html"])
def test_podcast_generate_refuses_a_reserved_or_non_audio_output_name(mocker, tmp_path, bad):
    synth = mocker.patch("sanzaru.tools.podcast.synthesize_speech", mocker.AsyncMock())
    script = {"speakers": [{"name": "Host", "voice": "ash"}], "segments": [{"speaker": "Host", "text": "Hi."}]}

    result = CliRunner().invoke(cli, ["podcast", "generate", "-", "-o", str(tmp_path / bad)], input=json.dumps(script))

    assert result.exit_code == 2, result.stderr
    assert json.loads(result.stdout)["error"]["type"] == "usage"
    synth.assert_not_called()
    assert not (tmp_path / bad).exists()


@pytest.mark.integration
def test_podcast_render_mode_flag_beats_config(mocker, tmp_path):
    """--render-mode is an override, so it wins over a render_mode already in
    the script's config rather than deferring to it."""
    script = {
        "title": "Test Cast",
        "speakers": [{"id": "h", "name": "Host", "voice": "nova", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "h", "text": "Welcome!"}],
        "config": {"default_pause_ms": 500, "normalize_loudness": True, "output_format": "mp3"},
    }
    script["config"]["render_mode"] = "segments"

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        return PodcastResult(
            output_file=filename or "ep.mp3",
            title="Test Cast",
            segment_count=1,
            estimated_duration_seconds=3.2,
            speakers=["Host"],
            transcript="Host: Welcome!",
        )

    generate = mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))
    mocker.patch("sanzaru.cli.podcast.finalize_output", mocker.AsyncMock(return_value=str(tmp_path / "ep.mp3")))

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "--render-mode", "dialogue"],
        input=json.dumps(script),
    )

    assert result.exit_code == 0, result.stderr
    assert generate.call_args.args[0]["config"]["render_mode"] == "dialogue"


@pytest.mark.integration
def test_podcast_render_mode_flag_leaves_config_alone_when_absent(mocker, tmp_path):
    """Without the flag the script's own render_mode must survive untouched."""
    script = {
        "title": "Test Cast",
        "speakers": [{"id": "h", "name": "Host", "voice": "nova", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "h", "text": "Welcome!"}],
        "config": {
            "default_pause_ms": 500,
            "normalize_loudness": True,
            "output_format": "mp3",
            "render_mode": "dialogue",
        },
    }

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        return PodcastResult(
            output_file=filename or "ep.mp3",
            title="Test Cast",
            segment_count=1,
            estimated_duration_seconds=3.2,
            speakers=["Host"],
            transcript="Host: Welcome!",
        )

    generate = mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))
    mocker.patch("sanzaru.cli.podcast.finalize_output", mocker.AsyncMock(return_value=str(tmp_path / "ep.mp3")))

    result = CliRunner().invoke(cli, ["podcast", "generate", "-"], input=json.dumps(script))

    assert result.exit_code == 0, result.stderr
    assert generate.call_args.args[0]["config"]["render_mode"] == "dialogue"


@pytest.mark.integration
def test_podcast_render_mode_on_non_object_config_is_usage_error():
    """Merging the flag into a config that is not an object must be a usage
    error, not a TypeError surfacing as an internal failure."""
    script = {"title": "T", "speakers": [], "segments": [], "config": []}

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "--render-mode", "dialogue"],
        input=json.dumps(script),
    )

    assert result.exit_code == 2, result.stdout
    parsed = json.loads(result.stdout)
    assert parsed["error"]["type"] == "usage"
    assert "'config' must be a JSON object" in parsed["error"]["message"]


@pytest.mark.integration
def test_podcast_render_mode_applies_to_a_script_without_a_config(mocker, tmp_path):
    """`config` became optional in #36, so the flag now has to create one.

    It used to be merged only into an existing config, because fabricating one
    would have masked the "missing required field: 'config'" diagnostic. That
    error is gone — withholding the merge would now drop the flag in silence.
    """
    script = {
        "title": "T",
        "speakers": [{"name": "Host", "voice": "nova"}],
        "segments": [{"speaker": "Host", "text": "Hi."}],
    }

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        return PodcastResult(
            output_file="ep.mp3",
            title="T",
            segment_count=1,
            estimated_duration_seconds=1.0,
            speakers=["Host"],
            transcript="Host: Hi.",
        )

    generate = mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))
    mocker.patch("sanzaru.cli.podcast.finalize_output", mocker.AsyncMock(return_value=str(tmp_path / "ep.mp3")))

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "--render-mode", "dialogue"],
        input=json.dumps(script),
    )

    assert result.exit_code == 0, result.stderr
    assert generate.call_args.args[0]["config"]["render_mode"] == "dialogue"


@pytest.mark.integration
def test_podcast_generate_invalid_json_is_usage_error():
    result = CliRunner().invoke(cli, ["podcast", "generate", "{not json"])

    assert result.exit_code == 2
    parsed = json.loads(result.stdout)
    assert parsed["error"]["type"] == "usage"
    assert "not valid JSON" in parsed["error"]["message"]


# ==================== PROVIDER SELECTION ====================


@pytest.mark.integration
def test_audio_speak_elevenlabs_passes_provider_and_settings(mocker, tmp_path):
    tts = mocker.patch(
        "sanzaru.tools.audio.create_audio",
        mocker.AsyncMock(return_value=TTSResult(output_file="out.mp3")),
    )
    (tmp_path / "out.mp3").write_bytes(b"mp3")

    result = CliRunner().invoke(
        cli,
        [
            "audio",
            "speak",
            "hello",
            "--provider",
            "elevenlabs",
            "--voice",
            "voice_abc",
            "--voice-settings",
            '{"stability": 0.5}',
            "-o",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.stderr
    kwargs = tts.call_args.kwargs
    assert kwargs["provider"] == "elevenlabs"
    assert kwargs["voice"] == "voice_abc"
    assert kwargs["voice_settings"] == {"stability": 0.5}
    # eleven_v4 is the ElevenLabs default, not the OpenAI one.
    assert kwargs["model"] == "eleven_v4"


@pytest.mark.integration
def test_audio_speak_defaults_are_unchanged(mocker, tmp_path):
    tts = mocker.patch(
        "sanzaru.tools.audio.create_audio",
        mocker.AsyncMock(return_value=TTSResult(output_file="out.mp3")),
    )
    (tmp_path / "out.mp3").write_bytes(b"mp3")

    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "-o", str(tmp_path)])

    assert result.exit_code == 0, result.stderr
    kwargs = tts.call_args.kwargs
    assert kwargs["provider"] == "openai"
    assert kwargs["model"] == "gpt-realtime-2.1-mini"
    assert kwargs["voice"] == "alloy"
    assert kwargs["voice_settings"] is None


@pytest.mark.integration
@pytest.mark.parametrize(("flag", "value"), [("--model", "gpt-4o-mini-tts"), ("--voice", "onyx")])
def test_audio_speak_still_accepts_retired_openai_names(mocker, tmp_path, flag, value):
    """Retired speech-endpoint names reach the provider, which maps them (#112).

    Refusing them at the CLI would break every saved command that names one.
    """
    tts = mocker.patch(
        "sanzaru.tools.audio.create_audio",
        mocker.AsyncMock(return_value=TTSResult(output_file="out.mp3")),
    )
    (tmp_path / "out.mp3").write_bytes(b"mp3")

    result = CliRunner().invoke(cli, ["audio", "speak", "hello", flag, value, "-o", str(tmp_path)])

    assert result.exit_code == 0, result.stderr
    assert tts.call_args.kwargs[flag.removeprefix("--")] == value


@pytest.mark.integration
def test_audio_speak_elevenlabs_requires_a_voice():
    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "--provider", "elevenlabs"])

    assert result.exit_code == 2
    assert json.loads(result.stdout)["error"]["type"] == "usage"


@pytest.mark.integration
def test_audio_speak_rejects_elevenlabs_voice_on_openai():
    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "--voice", "voice_abc"])

    assert result.exit_code == 2
    assert "not an OpenAI voice" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.integration
def test_audio_speak_rejects_cross_provider_model():
    result = CliRunner().invoke(
        cli, ["audio", "speak", "hello", "--provider", "elevenlabs", "--voice", "v1", "--model", "tts-1"]
    )

    assert result.exit_code == 2
    assert "not valid for --provider elevenlabs" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.integration
def test_audio_speak_rejects_malformed_voice_settings():
    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "--voice-settings", "not-json"])

    assert result.exit_code == 2
    assert "not valid JSON" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.integration
def test_audio_speak_rejects_non_numeric_voice_setting(tmp_path):
    """A wrong value *type* is usage (exit 2), like every other --voice-settings
    complaint — it used to reach the provider's range check as a TypeError and
    surface as internal/exit 1. Unmocked on purpose: validation runs before any
    client is built, so nothing goes over the wire."""
    result = CliRunner().invoke(
        cli,
        [
            "audio",
            "speak",
            "hello",
            "--provider",
            "elevenlabs",
            "--voice",
            "voice_abc",
            "--voice-settings",
            '{"stability": "high"}',
            "-o",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2, result.stdout
    parsed = json.loads(result.stdout)
    assert parsed["error"]["type"] == "usage"
    assert "must be a number" in parsed["error"]["message"]


@pytest.mark.integration
def test_audio_speak_rejects_non_object_voice_settings():
    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "--voice-settings", "[1,2]"])

    assert result.exit_code == 2
    assert "must be a JSON object" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.integration
def test_podcast_generate_passes_provider(mocker, tmp_path):
    script = {
        "title": "Test Cast",
        "speakers": [{"id": "h", "name": "Host", "voice": "v1", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "h", "text": "Welcome!"}],
        "config": {"default_pause_ms": 500, "normalize_loudness": True, "output_format": "mp3"},
    }

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        return PodcastResult(
            output_file=filename or "ep.mp3",
            title="Test Cast",
            segment_count=1,
            estimated_duration_seconds=3.2,
            speakers=["Host"],
            transcript="Host: Welcome!",
        )

    generate = mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))
    mocker.patch("sanzaru.cli.podcast.finalize_output", mocker.AsyncMock(return_value=str(tmp_path / "ep.mp3")))

    result = CliRunner().invoke(cli, ["podcast", "generate", "-", "--provider", "elevenlabs"], input=json.dumps(script))

    assert result.exit_code == 0, result.stderr
    assert generate.call_args.kwargs["provider"] == "elevenlabs"
    assert generate.call_args.kwargs["model"] == "eleven_v4"


@pytest.mark.integration
def test_podcast_generate_rejects_cross_provider_model():
    result = CliRunner().invoke(cli, ["podcast", "generate", "{}", "--provider", "elevenlabs", "--model", "tts-1"])

    assert result.exit_code == 2
    assert "not valid for --provider elevenlabs" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.integration
def test_convert_appends_the_target_extension_to_a_suffix_less_output(mocker, tmp_path):
    """`-o ./out/episode` used to write mp3 bytes to a file called `episode`.

    The tool layer now insists on an audio extension; the CLI knows what
    `--to` will produce, so it supplies it rather than failing with a usage
    error that names the staging file.
    """
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    src = in_dir / "raw.wav"
    src.write_bytes(b"wav")

    async def fake_convert(input_file_name, target_format, output_file_name):
        (in_dir / output_file_name).write_bytes(b"converted")
        return AudioProcessingResult(output_file=output_file_name)

    convert = mocker.patch("sanzaru.tools.audio.convert_audio", mocker.AsyncMock(side_effect=fake_convert))

    result = CliRunner().invoke(cli, ["audio", "convert", str(src), "--to", "wav", "-o", str(out_dir / "episode")])

    assert result.exit_code == 0, result.stderr
    assert convert.call_args.kwargs["output_file_name"].endswith(".wav")  # staging name carries the suffix too
    parsed = json.loads(result.stdout)
    assert parsed["result"]["output_file"] == "episode.wav"
    assert parsed["result"]["file"]["path"] == str(out_dir / "episode.wav")
    assert (out_dir / "episode.wav").read_bytes() == b"converted"


@pytest.mark.integration
def test_convert_reports_a_non_audio_output_extension_against_the_flag(mocker, tmp_path):
    src = tmp_path / "raw.wav"
    src.write_bytes(b"wav")
    convert = mocker.patch("sanzaru.tools.audio.convert_audio", mocker.AsyncMock())

    result = CliRunner().invoke(cli, ["audio", "convert", str(src), "-o", str(tmp_path / "notes.json")])

    assert result.exit_code == 2
    error = json.loads(result.stdout)["error"]
    assert error["type"] == "usage"
    assert "-o" in error["message"] and "'.json'" in error["message"]
    convert.assert_not_called()


@pytest.mark.integration
def test_compress_refuses_a_suffix_less_output_and_says_why(mocker, tmp_path):
    """compress cannot guess: it re-encodes to mp3 but copies an already-small input verbatim."""
    src = tmp_path / "small.mp3"
    src.write_bytes(b"tiny")
    compress = mocker.patch("sanzaru.tools.audio.compress_audio", mocker.AsyncMock())

    result = CliRunner().invoke(cli, ["audio", "compress", str(src), "-o", str(tmp_path / "episode")])

    assert result.exit_code == 2
    error = json.loads(result.stdout)["error"]
    assert error["type"] == "usage"
    assert "episode.mp3" in error["message"] and "--max-mb" in error["message"]
    compress.assert_not_called()
    assert [p.name for p in tmp_path.iterdir()] == ["small.mp3"]


@pytest.mark.integration
def test_speak_appends_mp3_to_a_suffix_less_output(mocker, tmp_path):
    async def fake_create(**kwargs):
        (tmp_path / kwargs["output_file_name"]).write_bytes(b"speech")
        return TTSResult(output_file=kwargs["output_file_name"], provider="openai", model="gpt-4o-mini-tts")

    mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock(side_effect=fake_create))

    result = CliRunner().invoke(cli, ["audio", "speak", "hello", "-o", str(tmp_path / "greeting")])

    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["result"]["output_file"] == "greeting.mp3"
    assert (tmp_path / "greeting.mp3").read_bytes() == b"speech"


@pytest.mark.integration
def test_audio_files_pattern_is_documented_as_glob_not_regex():
    """The last user-facing "regex" string; the matcher stopped being one."""
    result = CliRunner().invoke(cli, ["audio", "files", "--help"])

    assert result.exit_code == 0
    assert "Regex" not in result.output and "regex" in result.output.lower()
    assert "glob" in result.output


@pytest.mark.integration
def test_audio_files_regex_pattern_is_a_usage_error(mocker):
    """The repository raises ValueError for regex syntax; the CLI contract for that is exit 2."""
    mocker.patch(
        "sanzaru.tools.audio.list_audio_files",
        mocker.AsyncMock(side_effect=ValueError("pattern '^ep' uses regex syntax (^), which is not supported")),
    )

    result = CliRunner().invoke(cli, ["audio", "files", "--pattern", "^ep"])

    assert result.exit_code == 2
    error = json.loads(result.stdout)["error"]
    assert error["type"] == "usage" and "regex syntax" in error["message"]


# ---------- word timing (forced alignment, Scribe) ----------


def _timing(words, turns=None):
    from sanzaru.audio.timing import TimedTurn, TimedWord, Timing

    return Timing(
        source="forced_alignment",
        text=" ".join(w for w, _ in words),
        words=[TimedWord(text=w, start=s, end=s + 0.2) for w, s in words],
        turns=[TimedTurn(**t) for t in turns] if turns else None,
        loss=0.6,
    )


@pytest.mark.integration
def test_audio_align_reads_the_file_and_writes_the_timing(mocker, tmp_path):
    (tmp_path / "n.mp3").write_bytes(b"mp3")
    align = mocker.patch("sanzaru.audio.timing.align", mocker.AsyncMock(return_value=_timing([("Growth", 0.1)])))

    result = CliRunner().invoke(
        cli, ["audio", "align", str(tmp_path / "n.mp3"), "Growth", "-o", str(tmp_path / "words.json")]
    )

    assert result.exit_code == 0, result.stderr
    assert align.call_args.args == (b"mp3", "n.mp3", "Growth")
    parsed = json.loads(result.stdout)
    assert parsed["result"]["words"] == [{"text": "Growth", "start": 0.1, "end": pytest.approx(0.3)}]
    assert json.loads((tmp_path / "words.json").read_text())["source"] == "forced_alignment"


@pytest.fixture
def elevenlabs_client():
    from sanzaru.config import set_elevenlabs_client

    set_elevenlabs_client(object())  # type: ignore[arg-type]
    yield
    set_elevenlabs_client(None)


@pytest.mark.integration
def test_audio_speak_timestamps_align_the_rendered_file(mocker, tmp_path, elevenlabs_client):
    async def fake_tts(text_prompt, model, voice, instructions, speed, output_file_name, provider, voice_settings):
        (tmp_path / output_file_name).write_bytes(b"spoken")
        return TTSResult(output_file=output_file_name)

    mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock(side_effect=fake_tts))
    align = mocker.patch(
        "sanzaru.audio.timing.align", mocker.AsyncMock(return_value=_timing([("Hello", 0.1), ("there", 0.5)]))
    )

    result = CliRunner().invoke(
        cli,
        [
            "audio",
            "speak",
            "[calm] Hello there",
            "--voice",
            "nova",
            "-o",
            str(tmp_path / "n.mp3"),
            "--timestamps",
            str(tmp_path / "n.json"),
        ],
    )

    assert result.exit_code == 0, result.stderr
    assert align.call_args.args == (b"spoken", "n.mp3", "[calm] Hello there")
    stamps = json.loads(result.stdout)["result"]["timestamps"]
    assert stamps["path"] == str((tmp_path / "n.json").resolve())
    assert stamps["words"] == 2 and stamps["first_word_start"] == 0.1
    assert [w["text"] for w in json.loads((tmp_path / "n.json").read_text())["words"]] == ["Hello", "there"]


@pytest.mark.integration
def test_podcast_generate_timestamps_align_the_episode_to_its_turns(mocker, tmp_path, elevenlabs_client):
    script = {
        "speakers": [{"name": "A", "voice": "ash"}, {"name": "B", "voice": "nova"}],
        "segments": [{"speaker": "A", "text": "Why?"}, {"speaker": "B", "text": "[laughs] Because."}],
    }

    async def fake_podcast(parsed_script, model, provider, filename=None, verify=False):
        (tmp_path / filename).write_bytes(b"episode")
        return PodcastResult(
            output_file=filename,
            title="t",
            segment_count=2,
            estimated_duration_seconds=2.0,
            speakers=["A", "B"],
            transcript="",
        )

    mocker.patch("sanzaru.tools.podcast.generate_podcast", mocker.AsyncMock(side_effect=fake_podcast))
    turns = [
        {"index": 0, "speaker": "A", "text": "Why?", "start": 0.1, "end": 0.4, "words": []},
        {"index": 1, "speaker": "B", "text": "Because.", "start": 0.9, "end": 1.5, "words": []},
    ]
    timing = _timing([("Why?", 0.1), ("Because.", 0.9)], turns)
    align_turns = mocker.patch(
        "sanzaru.audio.timing.align_turns", mocker.AsyncMock(return_value=(timing, timing.turns))
    )

    result = CliRunner().invoke(
        cli,
        ["podcast", "generate", "-", "-o", str(tmp_path / "ep.mp3"), "--timestamps", str(tmp_path / "ep.json")],
        input=json.dumps(script),
    )

    assert result.exit_code == 0, result.stderr
    assert align_turns.call_args.args == (b"episode", "ep.mp3", ["Why?", "[laughs] Because."], ["A", "B"])
    stamps = json.loads(result.stdout)["result"]["timestamps"]
    assert stamps["turns"] == 2 and stamps["words"] == 2
    written = json.loads((tmp_path / "ep.json").read_text())
    assert [(t["speaker"], t["start"]) for t in written["turns"]] == [("A", 0.1), ("B", 0.9)]


@pytest.mark.integration
def test_audio_transcribe_scribe_returns_word_times(mocker, tmp_path):
    (tmp_path / "ep.mp3").write_bytes(b"mp3")
    scribe = mocker.patch(
        "sanzaru.audio.timing.transcribe_scribe", mocker.AsyncMock(return_value=_timing([("Hi", 0.1)]))
    )
    openai_path = mocker.patch("sanzaru.tools.audio.transcribe_audio", mocker.AsyncMock())

    result = CliRunner().invoke(
        cli, ["audio", "transcribe", "--model", "scribe_v2", "--timestamps", "word", str(tmp_path / "ep.mp3")]
    )

    assert result.exit_code == 0, result.stderr
    assert scribe.call_args.args == (b"mp3", "ep.mp3", "scribe_v2")
    assert not openai_path.called
    assert json.loads(result.stdout)["result"]["words"] == [{"word": "Hi", "start": 0.1, "end": pytest.approx(0.3)}]


@pytest.mark.integration
def test_audio_transcribe_scribe_refuses_segment_timestamps():
    result = CliRunner().invoke(
        cli, ["audio", "transcribe", "--model", "scribe_v2", "--timestamps", "segment", "a.mp3"]
    )

    assert result.exit_code == 2
    assert "word timestamps only" in result.stdout + result.stderr


def _speak_with_timestamps(tmp_path, timestamps):
    return CliRunner().invoke(
        cli,
        ["audio", "speak", "Hello", "--voice", "nova", "-o", str(tmp_path / "n.mp3"), "--timestamps", timestamps],
    )


@pytest.mark.integration
def test_speak_timestamps_refuse_a_symlink_before_rendering(mocker, tmp_path, elevenlabs_client):
    tts = mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock())
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (tmp_path / "t.json").symlink_to(victim)

    result = _speak_with_timestamps(tmp_path, str(tmp_path / "t.json"))

    assert result.exit_code == 2
    assert not tts.called
    assert victim.read_text() == "keep"


@pytest.mark.integration
def test_speak_timestamps_need_elevenlabs_before_rendering(mocker, tmp_path, monkeypatch):
    from sanzaru.config import set_elevenlabs_client

    set_elevenlabs_client(None)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    tts = mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock())

    result = _speak_with_timestamps(tmp_path, str(tmp_path / "t.json"))

    assert result.exit_code == 3
    assert "--timestamps needs ElevenLabs" in result.stdout
    assert not tts.called


@pytest.mark.integration
def test_a_failed_alignment_still_reports_the_paid_audio(mocker, tmp_path, elevenlabs_client):
    from sanzaru.exceptions import TTSAPIError

    async def fake_tts(text_prompt, model, voice, instructions, speed, output_file_name, provider, voice_settings):
        (tmp_path / output_file_name).write_bytes(b"spoken")
        return TTSResult(output_file=output_file_name)

    mocker.patch("sanzaru.tools.audio.create_audio", mocker.AsyncMock(side_effect=fake_tts))
    mocker.patch("sanzaru.audio.timing.align", mocker.AsyncMock(side_effect=TTSAPIError("HTTP 422")))

    result = _speak_with_timestamps(tmp_path, str(tmp_path / "t.json"))

    assert result.exit_code != 0
    envelope = json.loads(result.stdout)
    assert envelope["ok"] is False
    assert envelope["file"]["path"] == str(tmp_path / "n.mp3")
    assert "still written" in envelope["error"]["message"]
    assert (tmp_path / "n.mp3").read_bytes() == b"spoken"


@pytest.mark.integration
@pytest.mark.parametrize("fmt", ["srt", "vtt", "verbose_json"])
def test_audio_transcribe_scribe_refuses_formats_it_cannot_return(fmt):
    result = CliRunner().invoke(cli, ["audio", "transcribe", "--model", "scribe_v2", "--format", fmt, "a.mp3"])

    assert result.exit_code == 2
