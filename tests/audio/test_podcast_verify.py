"""Tests for the podcast verify + retry pass (#35).

TTS drops segment tails, and occasionally whole short segments, at random and
with no error — and `PodcastResult.transcript` is only an echo of the input
script, so it is no evidence the audio contains the words. These tests cover
the two halves: the predicate that decides a segment is missing, and the loop
that re-renders it once.

Unlike the other podcast tests, the end-to-end cases here let the *real*
`_stitch_audio` run. Every existing test stubs it, so nothing would have
noticed a change to how `segment_bytes_list` is assembled — which is exactly
what the retry mutates.
"""

import pytest
from conftest import patch_openai_chunks
from pydub import AudioSegment

from sanzaru.storage.local import LocalStorageBackend
from sanzaru.tools.podcast import (
    VERIFY_SHORT_SEGMENT_WORDS,
    VERIFY_TRANSCRIBE_ATTEMPTS,
    VERIFY_WINDOW_STRIDE_DIVISOR,
    _best_window_similarity,
    _verdict_for,
    generate_podcast,
)

pytestmark = pytest.mark.audio

SPOKEN = "the model is the easy part to demo and the hard part is everything after that"


def _tone(ms: int = 200) -> bytes:
    """A real mp3, so the stitcher has something it can actually decode."""
    from io import BytesIO

    buffer = BytesIO()
    AudioSegment.silent(duration=ms, frame_rate=16000).export(buffer, format="mp3")
    return buffer.getvalue()


@pytest.mark.unit
class TestVerdictFor:
    def test_a_faithful_render_passes(self):
        verdict = _verdict_for(0, "Alex", SPOKEN, SPOKEN)
        assert verdict.ok
        assert verdict.reason == ""
        assert verdict.similarity == 1.0

    def test_normal_asr_disagreement_still_passes(self):
        """Punctuation and casing wobble constantly; that is not a drop."""
        rendered = "The model is the easy part to demo, and the hard part is everything after that."
        assert _verdict_for(0, "Alex", SPOKEN, rendered).ok

    def test_a_dropped_tail_is_caught(self):
        """The documented failure: the last words simply are not there."""
        rendered = "the model is the easy part to demo and the hard part is"
        verdict = _verdict_for(3, "Alex", SPOKEN, rendered)
        assert not verdict.ok
        assert verdict.reason == "tail_missing"
        assert verdict.index == 3

    def test_a_whole_short_segment_missing_is_caught(self):
        """A three-word segment vanished entirely in a production run."""
        verdict = _verdict_for(7, "Sam", "Where does that stand?", "completely unrelated speech here")
        assert not verdict.ok
        assert verdict.reason == "segment_missing"

    def test_a_short_segment_that_is_present_passes(self):
        verdict = _verdict_for(7, "Sam", "Where does that stand?", "Where does that stand?")
        assert verdict.ok

    def test_a_short_segment_inside_a_longer_render_is_found(self):
        """Dialogue units render several turns into one buffer."""
        rendered = "Sure, I hear you. Where does that stand? Well, it depends on the quarter."
        assert _verdict_for(7, "Sam", "Where does that stand?", rendered).ok

    def test_the_short_segment_boundary_is_where_it_says(self):
        short = " ".join(["word"] * VERIFY_SHORT_SEGMENT_WORDS)
        assert _verdict_for(0, "A", short, "nothing like it at all").reason == "segment_missing"

    def test_a_render_that_lost_the_middle_is_caught(self):
        """The tail can survive while the body is gone."""
        verdict = _verdict_for(0, "Alex", SPOKEN, "the model is everything after that")
        assert not verdict.ok

    def test_empty_audio_fails_rather_than_passing_vacuously(self):
        verdict = _verdict_for(0, "Alex", SPOKEN, "")
        assert not verdict.ok
        assert verdict.similarity == 0.0

    # The next three are the eleven_v4 dogfood (2026-09-28): every word was in the
    # audio, and the check still failed and re-rendered the whole dialogue batch.

    def test_spelled_numbers_match_asr_digits(self):
        """Scored 0.375 on the tail before numbers compared by value."""
        intended = "It takes them, says thank you, and ignores them. Same length at point seven as at one point two."
        rendered = "It takes them, says thank you, and ignores them. Same length at 0.7 as at 1.2."
        verdict = _verdict_for(3, "Laura", intended, rendered)
        assert verdict.ok, verdict

    def test_audio_tags_are_not_expected_in_the_transcript(self):
        """Tags are performed, not read. A stacked-tag short line was two-thirds missing on arrival."""
        verdict = _verdict_for(0, "Laura", "[excited] [laughs] Yes!", "Right, so. Yes! And then")
        assert verdict.ok, verdict

    def test_a_respelled_name_and_a_joined_compound_pass(self):
        """ "Sanzaru dev log" heard as "Sansaru DevLog": two word misses, one letter by characters."""
        intended = (
            "[amused] Well. If you heard all of that, I suppose it passed. Thanks for listening to the Sanzaru dev log."
        )
        rendered = "Well, if you heard all of that, I suppose it passed. Thanks for listening to the Sansaru DevLog."
        assert _verdict_for(12, "George", intended, rendered).ok

    @pytest.mark.parametrize(
        "rendered",
        [
            # Tail cut after "listening": the character fallback must not rescue it.
            "Well, if you heard all of that, I suppose it passed. Thanks for listening",
            # Tail gone, and the render carries on with words of its own.
            "Well, if you heard all of that, I suppose it passed. See you next time everyone, bye now.",
        ],
    )
    def test_the_character_fallback_still_catches_a_dropped_tail(self, rendered):
        intended = "Well. If you heard all of that, I suppose it passed. Thanks for listening to the Sanzaru dev log."
        assert _verdict_for(12, "George", intended, rendered).reason == "tail_missing"

    def test_a_tagged_line_with_a_dropped_tail_is_still_caught(self):
        """Stripping tags must not make the check vacuous."""
        intended = "[whispers] " + SPOKEN
        verdict = _verdict_for(0, "Alex", intended, "the model is the easy part to demo and the hard part is")
        assert verdict.reason == "tail_missing"


@pytest.mark.unit
class TestBestWindowSimilarity:
    def test_finds_a_needle_anywhere_in_the_haystack(self):
        assert _best_window_similarity("needle words here", "lots of text needle words here and more") == 1.0

    def test_absent_text_scores_low(self):
        assert _best_window_similarity("needle words here", "nothing remotely similar") < 0.5

    def test_a_haystack_shorter_than_the_needle_still_compares(self):
        assert 0.0 < _best_window_similarity("one two three four", "one two") < 1.0

    def test_an_empty_needle_is_vacuously_present(self):
        assert _best_window_similarity("", "anything") == 1.0

    def test_an_empty_haystack_contains_nothing(self):
        assert _best_window_similarity("something", "") == 0.0

    def test_a_long_needle_is_found_at_an_unaligned_offset(self):
        """The scan strides for long needles, so the true position is usually
        between two windows. A faithful reading still has to score well clear
        of the 0.60 / 0.75 floors from the nearest one."""
        needle = " ".join(f"w{i}" for i in range(400))
        haystack = " ".join(["filler"] * 37) + " " + needle + " " + " ".join(["tail"] * 300)
        assert _best_window_similarity(needle, haystack) >= 1 - 1 / VERIFY_WINDOW_STRIDE_DIVISOR

    def test_a_long_scan_is_strided_not_word_by_word(self, mocker):
        """Finding 24: word-by-word was `windows × span²` — a thousand
        SequenceMatcher passes over ~6,600 tokens for one long segment whose
        transcript ran a thousand words long. Pinned by counting comparisons,
        not by timing."""
        from sanzaru.audio import verification
        from sanzaru.tools import podcast

        counted = mocker.patch.object(podcast, "similarity_tokens", side_effect=verification.similarity_tokens)
        needle = " ".join(f"w{i}" for i in range(800))
        haystack = " ".join(f"h{i}" for i in range(1800))

        _best_window_similarity(needle, haystack)

        # last start = 1000, stride = 800 // 8 = 100: starts 0, 100, ..., 1000.
        assert counted.call_count == 11

    def test_a_tail_sized_needle_still_slides_one_word_at_a_time(self, mocker):
        """The tail check is the load-bearing one and it is eight words long;
        a stride there would be a stride over the very thing being looked for."""
        from sanzaru.audio import verification
        from sanzaru.tools import podcast

        counted = mocker.patch.object(podcast, "similarity_tokens", side_effect=verification.similarity_tokens)

        _best_window_similarity(" ".join(["n"] * 8), " ".join(["h"] * 20))

        assert counted.call_count == 20 - 8 + 1

    def test_the_final_alignment_is_always_scanned(self):
        """When the stride steps past the end, the last window is scanned
        anyway — a needle sitting at the very end of a unit is the ordinary
        case for the last segment of a dialogue run."""
        needle = " ".join(f"w{i}" for i in range(400))
        haystack = " ".join(["lead"] * 10) + " " + needle  # last start 10, stride 50
        assert _best_window_similarity(needle, haystack) == 1.0


@pytest.fixture
def podcast_env(mocker, tmp_path):
    """Real storage and a real stitcher; only TTS and transcription are faked.

    Crucially, transcription answers based on the **actual bytes** it is handed,
    not on a filename or a call counter. Each render of a segment produces a
    distinguishable buffer, so a retry that renders new audio without putting it
    back into `segment_bytes_list` transcribes the *old* take and still fails —
    which is the whole property the retry has to have.
    """
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    mocker.patch(
        "sanzaru.infrastructure.file_system.get_storage",
        return_value=LocalStorageBackend(path_overrides={"audio": audio_dir}),
    )

    tts_calls: list[str] = []

    # No real back-off in tests: the retry loop is what is under test, not the clock.
    mocker.patch("sanzaru.tools.podcast.VERIFY_TRANSCRIBE_RETRY_DELAY_S", 0)

    def install(takes: dict[str, list[str]], failing_transcribe: bool = False, flaky_transcribe: int = 0):
        """`takes` maps segment text -> what each successive render sounds like.

        `failing_transcribe` makes every transcription raise; `flaky_transcribe`
        makes only the first N raise, the way a 429 does.
        """
        heard: dict[bytes, str] = {}
        attempts: dict[str, int] = {}
        transcribe_failures = {"left": flaky_transcribe}

        async def fake_speech(**kwargs):
            spoken = kwargs["input"]
            tts_calls.append(spoken)
            attempt = attempts.get(spoken, 0)
            attempts[spoken] = attempt + 1
            # A distinct duration per take makes the bytes distinguishable.
            audio = _tone(200 + 40 * len(tts_calls))
            sounds_like = takes.get(spoken, [spoken])
            heard[audio] = sounds_like[min(attempt, len(sounds_like) - 1)]
            response = mocker.MagicMock()
            response.content = audio
            return response

        mock_client = mocker.MagicMock()
        mock_client.audio.speech.create = mocker.AsyncMock(side_effect=fake_speech)
        patch_openai_chunks(mocker, mock_client.audio.speech.create)

        async def fake_transcribe(audio, filename, model=None):
            if failing_transcribe:
                raise RuntimeError("transcription is down")
            if transcribe_failures["left"] > 0:
                transcribe_failures["left"] -= 1
                raise RuntimeError("429 slow down")
            return heard.get(audio, "")

        mocker.patch("sanzaru.tools.podcast.transcribe_bytes", side_effect=fake_transcribe)
        return tts_calls

    return audio_dir, install


def _script(*texts: str) -> dict:
    return {
        "title": "Verify",
        "speakers": [{"id": "a", "name": "Alex", "voice": "ash"}],
        "segments": [{"speaker": "a", "text": text} for text in texts],
    }


@pytest.mark.integration
@pytest.mark.anyio
class TestVerifyPass:
    async def test_verify_off_by_default_costs_nothing(self, podcast_env, mocker):
        audio_dir, install = podcast_env
        install({})
        transcribe = mocker.patch("sanzaru.tools.podcast.transcribe_bytes")

        result = await generate_podcast(_script(SPOKEN, "A second segment of some length here."))

        assert result.verified is None
        assert result.segment_verdicts == []
        transcribe.assert_not_called()

    async def test_a_clean_render_verifies(self, podcast_env):
        audio_dir, install = podcast_env
        second = "A second segment of some length here."
        install({})  # every take sounds like its own script text

        result = await generate_podcast(_script(SPOKEN, second), verify=True)

        assert result.verified is True
        assert result.verify_retries == 0
        assert [v.ok for v in result.segment_verdicts] == [True, True]

    async def test_a_dropped_tail_is_re_rendered_once_and_recovers(self, podcast_env):
        audio_dir, install = podcast_env
        second = "A second segment of some length here."
        tts_calls = install(
            # First take of segment 0 lost its tail; the retry is clean.
            {SPOKEN: ["the model is the easy part to demo and the hard", SPOKEN]}
        )

        result = await generate_podcast(_script(SPOKEN, second), verify=True)

        assert result.verified is True
        assert result.verify_retries == 1
        assert [v.retried for v in result.segment_verdicts] == [True, False]
        # Segment 0 rendered twice, segment 1 once.
        assert tts_calls.count(SPOKEN) == 2
        assert tts_calls.count(second) == 1

    async def test_a_segment_that_fails_twice_is_reported_not_hidden(self, podcast_env):
        audio_dir, install = podcast_env
        # Every take drops the tail — a sticky failure, not a roving one.
        install({SPOKEN: ["the model is the easy part to demo and the hard"]})

        result = await generate_podcast(_script(SPOKEN), verify=True)

        assert result.verified is False
        assert result.segment_verdicts[0].reason == "tail_missing"
        assert result.segment_verdicts[0].retried is True
        # The episode is still written — a flawed take beats no take.
        assert (audio_dir / result.output_file).exists()

    async def test_the_retried_audio_actually_reaches_the_file(self, podcast_env):
        """The real stitcher runs here, so a retry that updated nothing shows up."""
        audio_dir, install = podcast_env
        install({})

        result = await generate_podcast(_script(SPOKEN), verify=True)

        written = (audio_dir / result.output_file).read_bytes()
        assert len(written) > 0
        assert AudioSegment.from_mp3(__import__("io").BytesIO(written)).duration_seconds > 0

    async def test_a_transcription_failure_does_not_lose_the_episode(self, podcast_env):
        """Verification degrades to "unverified", never to a lost render.

        Unverified means `verified is False`, not `True`: reporting success for
        audio nobody transcribed is the fail-open this pass exists to avoid
        (CWE-636). The episode is still written, and the unverifiable segment is
        still kept out of the paid re-render.
        """
        audio_dir, install = podcast_env
        install({}, failing_transcribe=True)

        result = await generate_podcast(_script(SPOKEN), verify=True)

        assert (audio_dir / result.output_file).exists()
        assert result.verified is False, "audio nobody could transcribe was not verified"
        assert result.segment_verdicts[0].reason == "not_transcribed"
        assert result.segment_verdicts[0].checked is False
        assert result.segment_verdicts[0].ok is True, "unchecked is not the same as found-missing"
        assert result.verify_retries == 0
        # Given up only after every attempt, not on the first error.
        from sanzaru.tools import podcast

        assert podcast.transcribe_bytes.call_count == VERIFY_TRANSCRIBE_ATTEMPTS

    async def test_a_transient_transcription_failure_is_retried_not_reported(self, podcast_env):
        """One 429 on one unit must not mark the whole episode unverified.

        Transcription is the cheap, idempotent half of verification, so it is
        retried; re-rendering is the expensive half and still happens once. A
        `verified=False` that fires on every transient error is noise callers
        learn to ignore — fail-open, arrived at socially.
        """
        audio_dir, install = podcast_env
        install({}, flaky_transcribe=1)

        result = await generate_podcast(_script(SPOKEN), verify=True)

        assert result.verified is True
        assert result.segment_verdicts[0].checked is True
        assert result.verify_retries == 0, "the render was fine; only the check needed a second try"
        from sanzaru.tools import podcast

        assert podcast.transcribe_bytes.call_count == 2

    async def test_a_unit_over_the_transcription_limit_is_not_reported_verified(self, podcast_env, monkeypatch):
        """A segment big enough to exceed the API's 25MB limit cannot bypass the check.

        This is the deterministic, input-driven route into the fail-open path:
        script validation accepts 40,000 characters, which renders a unit the
        transcription endpoint refuses outright.
        """
        audio_dir, install = podcast_env
        install({})
        # Shrink the ceiling rather than synthesizing 25MB of audio; the branch
        # under test is the size comparison, not the encoder.
        monkeypatch.setattr("sanzaru.tools.podcast.TRANSCRIBE_MAX_BYTES", 1)

        result = await generate_podcast(_script(SPOKEN), verify=True)

        assert (audio_dir / result.output_file).exists()
        assert result.verified is False
        assert result.segment_verdicts[0].reason == "too_large_to_verify"
        assert result.segment_verdicts[0].checked is False


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_retry_is_counted_against_the_character_budget(podcast_env):
    """#35 meets #52: a re-render is spent characters, and must show up as such.

    On a metered provider the retry is the expensive half of verification, so a
    usage total that ignored it would understate exactly the case a caller
    turned verification on to handle.
    """
    audio_dir, install = podcast_env
    install({SPOKEN: ["the model is the easy part to demo and the hard", SPOKEN]})

    result = await generate_podcast(_script(SPOKEN), verify=True)

    assert result.verify_retries == 1
    assert len(result.usage) == 1
    # Rendered twice, so the characters were spent twice.
    assert result.usage[0].requests == 2
    assert result.usage[0].characters == 2 * len(SPOKEN)
