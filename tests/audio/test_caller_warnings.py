"""What a caller learns when speech or a simulated run did not come out clean."""

import json

import anyio
import pytest

from sanzaru.audio.providers import base
from sanzaru.audio.providers.elevenlabs_provider import _as_tts_error
from sanzaru.audio.realtime.qc import ActVerdict, QCReport
from sanzaru.audio.realtime.types import ActBrief, HostSpec, Rundown
from sanzaru.exceptions import TTSAPIError
from sanzaru.storage.factory import set_storage_backend
from sanzaru.storage.local import LocalStorageBackend
from sanzaru.tools import podcast
from sanzaru.tools.simulate_podcast import SimulatedPodcastResult, SimulationBrief, summarize_result

pytestmark = pytest.mark.unit

SCRIPT = {
    "title": "Tails",
    "speakers": [{"name": "Ana", "voice": "marin"}],
    "segments": [{"speaker": "Ana", "text": "First line."}, {"speaker": "Ana", "text": "Second line."}],
}


@pytest.fixture
def audio_dir(tmp_path):
    set_storage_backend(LocalStorageBackend(path_overrides={"audio": tmp_path}))
    yield tmp_path
    set_storage_backend(None)


class _Provider:
    """Says a word of doubt about any chunk that contains `doubtful`."""

    name = "openai"

    def validate(self, request):
        pass

    def max_chunk_chars(self, model):
        return 40

    async def synthesize_chunk(self, request):
        await anyio.sleep(0)
        if "doubtful" in request.text:
            base.warn_caller("not a clean reading")
        return b"mp3"


async def test_warnings_from_parallel_chunks_reach_the_result_and_no_other(mocker):
    mocker.patch("sanzaru.audio.processor.AudioProcessor.concatenate_audio_segments", return_value=b"joined")
    results = {}

    async def speak(key, text):
        results[key] = await base.synthesize_speech(_Provider(), base.SpeechRequest(text=text, voice="v", model="m"))

    async with anyio.create_task_group() as tg:
        tg.start_soon(speak, "bad", "This opening sentence is fine to read. This doubtful sentence is not so good.")
        tg.start_soon(speak, "good", "Nothing wrong here.")
    assert results["bad"].warnings == ("not a clean reading",)
    assert results["good"].warnings == ()
    base.warn_caller("outside a synthesis this is a no-op")


async def test_a_podcast_names_the_segment_a_warning_is_about(audio_dir, mocker):
    async def speech(provider, request, *, limiter=None):
        doubts = ("not a clean reading",) if request.text.startswith("Second") else ()
        return base.SpeechResult(b"mp3", base.SpeechUsage("openai", request.model), doubts)

    mocker.patch.object(podcast, "synthesize_speech", speech)
    mocker.patch.object(podcast, "_stitch_audio", return_value=b"episode")
    result = await podcast.generate_podcast(SCRIPT)
    assert result.warnings == ["segment 2 (Ana): not a clean reading"]


async def test_a_provider_refusal_is_one_readable_error(audio_dir, mocker):
    async def speech(provider, request, *, limiter=None):
        if request.text.startswith("First"):
            return base.SpeechResult(b"mp3", base.SpeechUsage("openai", request.model))
        await anyio.sleep(0.01)
        raise TTSAPIError("voice xyz was not found")

    mocker.patch.object(podcast, "synthesize_speech", speech)
    with pytest.raises(TTSAPIError, match="voice xyz was not found") as caught:
        await podcast.generate_podcast(SCRIPT)
    assert "No episode was saved" in str(caught.value)
    assert "1 of 2 parts had finished" in str(caught.value)
    assert not list(audio_dir.iterdir())


async def test_a_failed_rerender_keeps_the_first_take_and_the_episode(audio_dir, mocker):
    calls = []

    async def speech(provider, request, *, limiter=None):
        calls.append(request.text)
        if calls.count(request.text) > 1:
            raise TTSAPIError("rate limited")
        return base.SpeechResult(b"mp3", base.SpeechUsage("openai", request.model))

    async def heard(audio, name, *args, **kwargs):
        return "First line."  # so the second segment is never found

    mocker.patch.object(podcast, "synthesize_speech", speech)
    mocker.patch.object(podcast, "transcribe_bytes", heard)
    mocker.patch.object(podcast, "_stitch_audio", return_value=b"episode")
    result = await podcast.generate_podcast(SCRIPT, verify=True)
    assert (audio_dir / result.output_file).read_bytes() == b"episode"
    assert result.verified is False and result.verify_retries == 0
    (warning,) = result.warnings
    assert warning.startswith("segment 2 (Ana): ") and "rate limited" in warning and "first take was kept" in warning


async def test_a_finished_runs_text_can_be_fetched_without_recording(audio_dir):
    """The recovery the tool description teaches must stay a valid brief."""
    assert SimulationBrief(run_id="abcd1234", resume=True, qc=False).resume


def test_elevenlabs_errors_carry_the_providers_sentence_not_its_headers():
    class ApiError(Exception):
        body = {"detail": {"status": "voice_not_found", "message": "A voice with that id was not found."}}

        def __str__(self):
            return "headers: {'date': 'x'}, status_code: 404, body: ..."

    text = str(_as_tts_error(ApiError(), 404))
    assert text == "ElevenLabs request failed (HTTP 404): A voice with that id was not found."


def _run():
    return SimulatedPodcastResult(
        run_id="abcd1234",
        title="Tails",
        output_file="tails.mp3",
        transcript="**Ana:** a very long transcript",
        rundown=Rundown(
            title="Tails",
            hosts=[HostSpec(id="ana", name="Ana", persona="You are Ana.")],
            acts=[ActBrief(id="act1", title="One", topic="t"), ActBrief(id="act2", title="Two", topic="t")],
        ),
        qc=QCReport(
            verdict="warn",
            acts=[ActVerdict(act_id="act1"), ActVerdict(act_id="act2", missed_points=["the price"])],
            flagged_acts=["act2"],
        ),
    )


async def test_a_simulated_run_leads_with_its_findings_and_files_the_long_texts(audio_dir):
    summary = await summarize_result(_run())
    assert list(summary).index("qc") < list(summary).index("cost")
    assert [act["act_id"] for act in summary["qc"]["flagged_acts"]] == ["act2"]
    assert '"run_id": "abcd1234", "resume": true, "qc_retry": true' in summary["next_step"]
    assert "transcript" not in summary and "rundown" not in summary
    assert (audio_dir / summary["transcript_file"]).read_text() == _run().transcript
    # The file is a rundown another run can record.
    assert Rundown.model_validate(json.loads((audio_dir / summary["rundown_file"]).read_text())) == _run().rundown


async def test_texts_that_cannot_be_filed_come_back_inline(audio_dir, mocker):
    mocker.patch.object(LocalStorageBackend, "write", side_effect=OSError("disk full"))
    summary = await summarize_result(_run())
    assert summary["transcript"] == _run().transcript
    assert "transcript_file" not in summary
