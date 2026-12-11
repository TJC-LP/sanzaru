"""Tests for the multi-voice podcast generation tool."""

import copy
import re

import pytest
from conftest import patch_openai_chunks

from sanzaru.tools.podcast import (
    PodcastResult,
    RenderUnit,
    _build_pause_list,
    _estimate_duration,
    _safe_title,
    _validate_script,
)

pytestmark = pytest.mark.audio


@pytest.fixture
def two_speaker_script():
    """Two-speaker PodcastScript for testing."""
    return {
        "title": "tech_talk",
        "speakers": [
            {
                "id": "host",
                "name": "Alex",
                "voice": "ash",
                "speed": 1.0,
                "instructions": "Confident host",
            },
            {
                "id": "cohost",
                "name": "Sam",
                "voice": "nova",
                "speed": 1.05,
                "instructions": "Curious co-host",
            },
        ],
        "segments": [
            {"speaker": "host", "text": "Welcome to Tech Talk."},
            {"speaker": "cohost", "text": "Great to be here.", "pause_after": 1000},
            {"speaker": "host", "text": "Today we discuss Haskell."},
        ],
        "config": {
            "default_pause_ms": 600,
            "intro_silence_ms": 500,
            "outro_silence_ms": 1000,
            "normalize_loudness": True,
            "output_format": "mp3",
            "output_bitrate": "192k",
        },
    }


@pytest.mark.unit
class TestValidateScript:
    """Unit tests for _validate_script."""

    def test_valid_minimal_script(self, minimal_script):
        """Valid minimal script passes validation."""
        title, speakers, segments, config = _validate_script(minimal_script)
        assert title == "test_podcast"
        assert len(speakers) == 1
        assert len(segments) == 1

    def test_valid_two_speaker_script(self, two_speaker_script):
        """Valid two-speaker script passes validation."""
        title, speakers, segments, config = _validate_script(two_speaker_script)
        assert title == "tech_talk"
        assert len(speakers) == 2
        assert len(segments) == 3

    def test_missing_title_defaults_instead_of_raising(self, minimal_script):
        """#36: title is presentational, so it gets a plain default.

        No timestamp in it: the generated filename appends its own, and
        `podcast_<epoch>_<stamp>.mp3` reads as a bug.
        """
        del minimal_script["title"]
        title, _, _, _ = _validate_script(minimal_script)
        assert title == "podcast"

    def test_missing_speakers_key(self, minimal_script):
        """Missing speakers raises ValueError."""
        del minimal_script["speakers"]
        with pytest.raises(ValueError, match="missing required field: 'speakers'"):
            _validate_script(minimal_script)

    def test_missing_segments_key(self, minimal_script):
        """Missing segments raises ValueError."""
        del minimal_script["segments"]
        with pytest.raises(ValueError, match="missing required field: 'segments'"):
            _validate_script(minimal_script)

    def test_missing_config_defaults_instead_of_raising(self, minimal_script):
        """#36: the render path already defaulted every config field."""
        del minimal_script["config"]
        _, _, _, config = _validate_script(minimal_script)
        assert config == {}

    def test_blank_title_falls_back_to_the_default(self, minimal_script):
        """A whitespace-only title is as absent as no title at all."""
        minimal_script["title"] = "   "
        title, _, _, _ = _validate_script(minimal_script)
        assert title == "podcast"

    def test_no_speakers_raises(self, minimal_script):
        """Empty speakers list raises ValueError."""
        minimal_script["speakers"] = []
        with pytest.raises(ValueError, match="at least 1 speaker"):
            _validate_script(minimal_script)

    def test_too_many_speakers_raises(self, minimal_script):
        """More than 4 speakers raises ValueError."""
        base_speaker = minimal_script["speakers"][0]
        extra = [{**base_speaker, "id": f"s{i}", "name": f"Speaker{i}"} for i in range(5)]
        minimal_script["speakers"] = extra
        with pytest.raises(ValueError, match="at most 4 speakers"):
            _validate_script(minimal_script)

    def test_speaker_missing_field_raises(self, minimal_script):
        """Speaker missing required field raises ValueError."""
        del minimal_script["speakers"][0]["voice"]
        with pytest.raises(ValueError, match=r"missing required field\(s\): 'voice'"):
            _validate_script(minimal_script)

    def test_empty_segments_raises(self, minimal_script):
        """Empty segments list raises ValueError."""
        minimal_script["segments"] = []
        with pytest.raises(ValueError, match="at least 1 segment"):
            _validate_script(minimal_script)

    def test_segment_unknown_speaker_raises(self, minimal_script):
        """Segment referencing unknown speaker id raises ValueError."""
        minimal_script["segments"][0]["speaker"] = "nonexistent"
        with pytest.raises(ValueError, match="unknown speaker id"):
            _validate_script(minimal_script)

    def test_segment_missing_text_raises(self, minimal_script):
        """Segment missing text field raises ValueError."""
        del minimal_script["segments"][0]["text"]
        with pytest.raises(ValueError, match=r"missing required field\(s\): 'text'"):
            _validate_script(minimal_script)

    def test_segment_text_too_long_raises(self, minimal_script):
        """Segment text exceeding 40000 chars raises ValueError."""
        minimal_script["segments"][0]["text"] = "x" * 40001
        with pytest.raises(ValueError, match="text exceeds 40000 characters"):
            _validate_script(minimal_script)

    def test_invalid_output_format_raises(self, minimal_script):
        """Invalid output_format raises ValueError."""
        minimal_script["config"]["output_format"] = "ogg"
        with pytest.raises(ValueError, match="output_format"):
            _validate_script(minimal_script)

    def test_config_field_may_be_omitted(self, minimal_script):
        """#36: normalize_loudness already defaulted to True at render time."""
        del minimal_script["config"]["normalize_loudness"]
        _, _, _, config = _validate_script(minimal_script)
        assert "normalize_loudness" not in config

    def test_wav_output_format_is_valid(self, minimal_script):
        """WAV output format passes validation."""
        minimal_script["config"]["output_format"] = "wav"
        title, speakers, segments, config = _validate_script(minimal_script)
        assert config["output_format"] == "wav"

    def test_four_speakers_is_valid(self, minimal_script):
        """Exactly 4 speakers passes validation."""
        voices = ["ash", "nova", "onyx", "alloy"]
        minimal_script["speakers"] = [
            {"id": f"s{i}", "name": f"Speaker{i}", "voice": voices[i], "speed": 1.0, "instructions": "test"}
            for i in range(4)
        ]
        minimal_script["segments"][0]["speaker"] = "s0"
        _validate_script(minimal_script)  # Should not raise

    def test_segment_empty_text_raises(self, minimal_script):
        """Segment with empty/whitespace-only text raises ValueError."""
        minimal_script["segments"][0]["text"] = "   "
        with pytest.raises(ValueError, match="text must not be empty"):
            _validate_script(minimal_script)

    def test_speaker_speed_out_of_range_raises(self, minimal_script):
        """Speaker speed outside 0.25–1.5 raises ValueError."""
        minimal_script["speakers"][0]["speed"] = 5.0
        with pytest.raises(ValueError, match="speed must be between 0.25 and 1.5"):
            _validate_script(minimal_script)

    def test_a_speed_the_speech_endpoint_took_is_refused_not_clamped(self, minimal_script):
        """2.0 was legal on /v1/audio/speech; Realtime stops at 1.5 (#112).

        Refused before any render rather than clamped, so a saved script never
        quietly comes back slower than it asked for.
        """
        minimal_script["speakers"][0]["speed"] = 2.0
        with pytest.raises(ValueError, match="speed must be between 0.25 and 1.5"):
            _validate_script(minimal_script)

    def test_speaker_speed_too_low_raises(self, minimal_script):
        """Speaker speed below 0.25 raises ValueError."""
        minimal_script["speakers"][0]["speed"] = 0.1
        with pytest.raises(ValueError, match="speed must be between 0.25 and 1.5"):
            _validate_script(minimal_script)

    def test_segment_speed_override_out_of_range_raises(self, minimal_script):
        """Segment speed_override outside 0.25–1.5 raises ValueError."""
        minimal_script["segments"][0]["speed_override"] = 0.1
        with pytest.raises(ValueError, match="speed_override must be between 0.25 and 1.5"):
            _validate_script(minimal_script)

    def test_speed_at_boundaries_valid(self, minimal_script):
        """Speed values at exactly 0.25 and 1.5 pass validation."""
        minimal_script["speakers"][0]["speed"] = 0.25
        _validate_script(minimal_script)
        minimal_script["speakers"][0]["speed"] = 1.5
        _validate_script(minimal_script)


@pytest.mark.unit
class TestShippedExamplesValidate:
    """The examples in GENERATE_PODCAST are what an agent copies, so they are
    claims about the schema rather than illustrations of it. Extract and run
    them: an example that no longer validates teaches the wrong shape, and a
    reference like `{"speaker": "guest"}` against a speaker whose id now
    defaults to its name is exactly the mistake a hand-edit makes."""

    @staticmethod
    def _examples() -> list[tuple[str, dict]]:
        import json
        import re

        from sanzaru.descriptions import GENERATE_PODCAST

        found = []
        for match in re.finditer(r"\*\*Example \(([^)]+)\):\*\*\n", GENERATE_PODCAST):
            # Brace-match rather than pattern-match the close: the last example
            # ends at the string terminator with no trailing newline, which a
            # `\n\}\n` pattern silently skips.
            start = match.end()
            depth = 0
            for offset, char in enumerate(GENERATE_PODCAST[start:]):
                depth += (char == "{") - (char == "}")
                if depth == 0 and char == "}":
                    found.append((match.group(1), json.loads(GENERATE_PODCAST[start : start + offset + 1])))
                    break
        return found

    def test_examples_were_actually_found(self):
        # Guards the regex: a silently-empty parametrize would pass forever.
        assert len(self._examples()) >= 2

    def test_every_example_validates(self):
        for label, script in self._examples():
            try:
                _validate_script(script)
            except ValueError as exc:  # pragma: no cover - only on a broken example
                pytest.fail(f"GENERATE_PODCAST example {label!r} does not validate: {exc}")


@pytest.mark.unit
class TestMalformedScriptsStayUsageErrors:
    """A script arrives from a raw `json.loads` with no pydantic in the way, so
    every shape below is reachable from the CLI. Each must be a ValueError the
    runtime maps to exit 2 — a KeyError or AttributeError escaping from deeper
    in becomes an `internal` envelope at exit 1 and blames the tool."""

    def test_blank_name_cannot_derive_an_id(self, minimal_script):
        """`id` is only synthesized from a non-blank string name, and the
        presence check cannot see that — the key *is* there."""
        minimal_script["speakers"] = [{"name": "   ", "voice": "ash"}]

        with pytest.raises(ValueError, match="needs a non-empty string 'id'"):
            _validate_script(minimal_script)

    def test_non_string_name_cannot_derive_an_id(self, minimal_script):
        minimal_script["speakers"] = [{"name": 123, "voice": "ash"}]

        with pytest.raises(ValueError, match="needs a non-empty string 'id'"):
            _validate_script(minimal_script)

    @pytest.mark.parametrize("key", ["speakers", "segments"])
    def test_non_array_container_is_a_usage_error(self, key, minimal_script):
        """The element guard covered entries but not the containers themselves,
        so `len()`/`enumerate()` raised TypeError → exit 1."""
        minimal_script[key] = 5

        with pytest.raises(ValueError, match=rf"'{key}' must be an array, got int"):
            _validate_script(minimal_script)

    def test_speakers_keyed_by_id_is_a_usage_error(self, minimal_script):
        """A very plausible agent mistake — an object keyed by id instead of an
        array. It used to escape as 'dictionary update sequence element #0 has
        length 4; 2 is required', which names nothing an author can act on."""
        minimal_script["speakers"] = {"host": {"name": "Alex", "voice": "ash"}}

        with pytest.raises(ValueError, match="'speakers' must be an array, got dict"):
            _validate_script(minimal_script)

    @pytest.mark.parametrize(
        ("entry", "kind"),
        [(None, "NoneType"), (5, "int"), ("Alex: hello", "str")],
    )
    def test_non_object_segment_is_a_usage_error(self, entry, kind, minimal_script):
        """`["Alex: hello"]` is the one worth naming: `"speaker" in "Alex: ..."`
        is a *substring* test, so it did not crash — it reported missing fields
        on something that is not an object at all."""
        minimal_script["segments"] = [entry]

        with pytest.raises(ValueError, match=rf"Segment 0 must be an object, got {kind}"):
            _validate_script(minimal_script)

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [
            ("text", 5, "'text' must be a string, got int"),
            ("speaker", ["A"], "'speaker' must be a string, got list"),
            ("pause_after", "500", "'pause_after' must be an integer, got str"),
            ("speed_override", "1.0", "'speed_override' must be a number, got str"),
        ],
    )
    def test_segment_leaf_types_are_usage_errors(self, field, value, expected, minimal_script):
        """Non-string speaker is unhashable against the id set, non-string text
        has no .strip() — TypeError/AttributeError, i.e. exit 1."""
        minimal_script["segments"] = [{"speaker": "host", "text": "hi", field: value}]

        with pytest.raises(ValueError, match=re.escape(expected)):
            _validate_script(minimal_script)

    @pytest.mark.parametrize("field", ["name", "voice"])
    def test_non_string_name_or_voice_is_a_usage_error(self, field, minimal_script):
        """The sharpest case in the family. With an explicit `id`, a non-string
        `name` passed every other check: the episode rendered, the mp3 was
        *written*, and only then did PodcastResult fail pydantic — exit 1, with
        paid-for audio orphaned under a name the caller never learns."""
        minimal_script["speakers"] = [{"id": "a", "name": "A", "voice": "ash", field: 123}]
        minimal_script["segments"][0]["speaker"] = "a"

        with pytest.raises(ValueError, match=rf"field\(s\) must be strings: '{field}' is int"):
            _validate_script(minimal_script)

    @pytest.mark.parametrize("key", ["default_pause_ms", "intro_silence_ms", "outro_silence_ms"])
    def test_non_integer_silence_is_a_usage_error(self, key, minimal_script):
        """A string builds a pause list of strings, and `sum()` in the duration
        estimate raises TypeError — the segment-level `pause_after` was already
        checked, these were not."""
        minimal_script["config"][key] = "600"

        with pytest.raises(ValueError, match=rf"{key}' must be an integer, got str"):
            _validate_script(minimal_script)

    def test_string_speed_is_a_usage_error(self, minimal_script):
        """A classic hand-authored-JSON slip, and #36 making `speed` optional
        means the authors most likely to type it are writing it by hand."""
        minimal_script["speakers"][0]["speed"] = "1.0"

        with pytest.raises(ValueError, match="'speed' must be a number, got str"):
            _validate_script(minimal_script)

    def test_non_object_config_is_a_usage_error(self, minimal_script):
        minimal_script["config"] = "mp3"

        with pytest.raises(ValueError, match="'config' must be an object, got str"):
            _validate_script(minimal_script)

    def test_non_object_speaker_is_a_usage_error(self, minimal_script):
        minimal_script["speakers"] = ["Alex"]

        with pytest.raises(ValueError, match="Speaker 0 must be an object, got str"):
            _validate_script(minimal_script)


@pytest.mark.unit
class TestScriptDefaults:
    """#36 / #53: the fields that used to be exit-2 usage errors."""

    def test_the_minimum_renderable_script_is_speakers_plus_segments(self):
        """Everything else defaults. This is the whole point of #36."""
        title, speakers, segments, config = _validate_script(
            {
                "speakers": [{"name": "Alex", "voice": "ash"}],
                "segments": [{"speaker": "Alex", "text": "Hello."}],
            }
        )

        assert title == "podcast"
        assert speakers[0]["id"] == "Alex"  # id mirrors name
        assert speakers[0]["speed"] == 1.0
        assert "instructions" not in speakers[0]  # absent, not ""
        assert len(segments) == 1
        assert config == {}

    def test_id_defaults_to_name_so_segments_can_reference_by_name(self, minimal_script):
        del minimal_script["speakers"][0]["id"]
        minimal_script["speakers"][0]["name"] = "Alex"
        minimal_script["segments"][0]["speaker"] = "Alex"

        _, speakers, _, _ = _validate_script(minimal_script)

        assert speakers[0]["id"] == "Alex"

    def test_a_derived_id_is_stripped(self, minimal_script):
        """The decision used name.strip() but assigned the unstripped name, so
        {"name": "  Alex  "} demanded {"speaker": "  Alex  "} back — while every
        other id comparison here strips."""
        minimal_script["speakers"] = [{"name": "  Alex  ", "voice": "ash"}]
        minimal_script["segments"][0]["speaker"] = "Alex"

        _, speakers, _, _ = _validate_script(minimal_script)

        assert speakers[0]["id"] == "Alex"

    def test_an_explicit_id_still_wins_over_the_name(self, minimal_script):
        minimal_script["speakers"][0]["id"] = "host"
        minimal_script["speakers"][0]["name"] = "Alex"
        minimal_script["segments"][0]["speaker"] = "host"

        _, speakers, _, _ = _validate_script(minimal_script)

        assert speakers[0]["id"] == "host"

    def test_speed_defaults_to_neutral(self, minimal_script):
        del minimal_script["speakers"][0]["speed"]

        _, speakers, _, _ = _validate_script(minimal_script)

        assert speakers[0]["speed"] == 1.0

    def test_normalization_does_not_mutate_the_callers_script(self, minimal_script):
        del minimal_script["speakers"][0]["speed"]
        del minimal_script["speakers"][0]["id"]
        minimal_script["segments"][0]["speaker"] = minimal_script["speakers"][0]["name"]
        original = copy.deepcopy(minimal_script)

        _validate_script(minimal_script)

        assert minimal_script == original

    def test_duplicate_ids_are_rejected(self, minimal_script):
        """Newly reachable now that `id` defaults to `name`: two speakers with
        one id silently collapse in the render path's speaker_map."""
        minimal_script["speakers"] = [
            {"name": "Alex", "voice": "ash"},
            {"name": "Alex", "voice": "nova"},
        ]
        minimal_script["segments"][0]["speaker"] = "Alex"

        with pytest.raises(ValueError, match="duplicates the speaker id 'Alex'"):
            _validate_script(minimal_script)

    def test_elevenlabs_speaker_needs_neither_speed_nor_instructions(self, minimal_script):
        """#53: eleven_v3 rejects any speed change and ignores instructions, so
        demanding both cost the author two edit cycles for nothing."""
        minimal_script["speakers"] = [
            {"name": "Alex", "voice": "voice_abc", "provider": "elevenlabs", "model": "eleven_v3"}
        ]
        minimal_script["segments"][0]["speaker"] = "Alex"

        _, speakers, _, _ = _validate_script(minimal_script)

        assert speakers[0]["speed"] == 1.0  # the only value eleven_v3 accepts
        assert "instructions" not in speakers[0]


@pytest.mark.unit
class TestValidationReportsEveryProblem:
    """#53: one-error-at-a-time on a schema this wide is N round trips for an
    agent caller that has to re-read the whole spec each round."""

    def test_all_speaker_problems_are_reported_at_once(self, minimal_script):
        minimal_script["speakers"] = [
            {"name": "A"},  # no voice
            {"voice": "nova"},  # no name
            {"name": "C", "voice": "onyx", "speed": 9.0},  # out of range
        ]
        minimal_script["segments"][0]["speaker"] = "C"

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "3 problems" in message
        assert "'voice'" in message
        assert "'name'" in message
        assert "speed must be between" in message

    def test_config_and_speaker_problems_arrive_together(self, minimal_script):
        minimal_script["config"]["output_format"] = "ogg"
        minimal_script["config"]["max_concurrency"] = 0
        del minimal_script["speakers"][0]["voice"]

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "3 problems" in message
        assert "output_format" in message
        assert "max_concurrency" in message
        assert "'voice'" in message

    def test_every_bad_segment_is_reported_at_once(self, minimal_script):
        minimal_script["segments"] = [
            {"speaker": "host", "text": "fine"},
            {"speaker": "ghost", "text": "who?"},
            {"speaker": "host", "text": "   "},
            {"speaker": "host"},
        ]

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "3 problems" in message
        assert "unknown speaker id" in message
        assert "must not be empty" in message
        assert "'text'" in message

    def test_a_lone_problem_keeps_the_single_line_message(self, minimal_script):
        """One error must not grow a '1 problems:' preamble."""
        del minimal_script["speakers"][0]["voice"]

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "problems" not in message
        assert message.startswith("Speaker 0")

    def test_unknown_speaker_error_lists_the_ids_that_do_exist(self, minimal_script):
        minimal_script["segments"][0]["speaker"] = "nonexistent"

        with pytest.raises(ValueError, match="known ids: host"):
            _validate_script(minimal_script)

    def test_a_duplicate_id_is_reported_even_when_the_first_speaker_also_fails(self, minimal_script):
        """Duplicate detection reads the id-shape set, not the fully-validated
        one: a speaker that bails out early would otherwise never register its
        id, hiding the collision until the unrelated error is fixed — the extra
        round trip #53 exists to remove."""
        minimal_script["speakers"] = [
            {"name": "A", "voice": "ash", "speed": 9.0},  # fails on speed
            {"name": "A", "voice": "nova"},  # duplicate of the above
        ]
        minimal_script["segments"][0]["speaker"] = "A"

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "speed must be between" in message
        assert "duplicates the speaker id 'A'" in message

    def test_a_duplicate_id_is_reported_even_when_the_first_speaker_lacks_a_voice(self, minimal_script):
        """The missing-field guard used to `continue` before the id was
        registered, so this reported only the missing 'voice' and the duplicate
        arrived on the next run."""
        minimal_script["speakers"] = [{"name": "A"}, {"name": "A", "voice": "nova"}]
        minimal_script["segments"][0]["speaker"] = "A"

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "'voice'" in message
        assert "duplicates the speaker id 'A'" in message

    def test_a_nameless_speaker_is_not_also_blamed_for_its_id(self, minimal_script):
        """The missing name *causes* the id failure, so reporting both would
        describe one defect twice."""
        minimal_script["speakers"] = [{"voice": "nova"}]

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        message = str(excinfo.value)
        assert "'name'" in message
        assert "needs a non-empty string 'id'" not in message

    def test_a_duplicate_id_survives_a_bad_config_provider(self, minimal_script):
        """`config_provider_ok` makes every speaker bail before the bottom of
        the loop, so this is the wholesale version of the case above."""
        minimal_script["config"]["provider"] = "azure"
        minimal_script["speakers"] = [
            {"name": "A", "voice": "ash"},
            {"name": "A", "voice": "nova"},
        ]
        minimal_script["segments"][0]["speaker"] = "A"

        with pytest.raises(ValueError, match="duplicates the speaker id 'A'"):
            _validate_script(minimal_script)

    def test_a_bad_config_provider_does_not_restate_itself_per_speaker(self, minimal_script):
        """Every speaker inherits config.provider, so probing them would just
        repeat the same diagnostic once per speaker."""
        minimal_script["config"]["provider"] = "azure"
        minimal_script["speakers"] = [
            {"name": "A", "voice": "ash"},
            {"name": "B", "voice": "nova"},
        ]
        minimal_script["segments"][0]["speaker"] = "A"

        with pytest.raises(ValueError) as excinfo:
            _validate_script(minimal_script)

        assert str(excinfo.value).count("unknown provider") == 1


@pytest.mark.unit
class TestEstimateDuration:
    """Unit tests for _estimate_duration."""

    def test_basic_duration_estimate(self):
        """Single 150-word segment at 1.0x speed estimates to ~60s.

        Formula: word_count * 60 / (150 * speed) = 150 * 60 / 150 = 60s.
        """
        text = " ".join(["word"] * 150)
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": text}]
        config = {"default_pause_ms": 0}

        duration = _estimate_duration(segments, speakers, [0], config)
        assert duration == pytest.approx(60.0)

    def test_faster_speed_reduces_duration(self):
        """Higher speed multiplier reduces estimated duration proportionally.

        Formula: 150 * 60 / (150 * 2.0) = 30s.
        """
        text = " ".join(["word"] * 150)
        speakers = [{"id": "host", "speed": 2.0}]
        segments = [{"speaker": "host", "text": text}]
        config = {"default_pause_ms": 0}

        duration = _estimate_duration(segments, speakers, [0], config)
        assert duration == pytest.approx(30.0)

    def test_pause_contributes_to_duration(self):
        """Only the pauses actually handed to the stitch step count."""
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": "short"}] * 2
        config = {"default_pause_ms": 1000}

        duration_with_pause = _estimate_duration(segments, speakers, [1000, 0], config)
        duration_no_pause = _estimate_duration(segments, speakers, [0, 0], config)

        assert duration_with_pause - duration_no_pause == pytest.approx(1.0)

    def test_pause_after_is_never_read_behind_the_pause_lists_back(self):
        """The stitch step zeroes the trailing pause, so the estimate must too.
        The pause list is the single source of truth: a `pause_after` the list
        does not carry is silence the output never contains."""
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": "word", "pause_after": 5000}]
        config = {"default_pause_ms": 5000}

        # One word at 1.0x is 60/150 = 0.4s, and nothing else.
        assert _estimate_duration(segments, speakers, [0], config) == pytest.approx(0.4)

    def test_intro_outro_silence_included(self):
        """Intro and outro silence contribute to total duration."""
        text = "short"
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": text}]
        config = {
            "default_pause_ms": 0,
            "intro_silence_ms": 500,
            "outro_silence_ms": 1000,
        }

        duration = _estimate_duration(segments, speakers, [0], config)
        config_no_silence = {"default_pause_ms": 0}
        duration_no_silence = _estimate_duration(segments, speakers, [0], config_no_silence)

        assert duration - duration_no_silence == pytest.approx(1.5)

    def test_speed_override_on_segment(self):
        """speed_override on a segment overrides speaker default speed.

        Formula: 150 * 60 / (150 * 2.0) = 30s.
        """
        text = " ".join(["word"] * 150)
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": text, "speed_override": 2.0}]
        config = {"default_pause_ms": 0}

        duration = _estimate_duration(segments, speakers, [0], config)
        assert duration == pytest.approx(30.0)

    def test_speed_override_zero_not_ignored(self):
        """speed_override=0.25 (minimum) is not treated as falsy and ignored."""
        text = " ".join(["word"] * 150)
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": text, "speed_override": 0.25}]
        config = {"default_pause_ms": 0}

        duration = _estimate_duration(segments, speakers, [0], config)
        # At 0.25x speed: 150 * 60 / (150 * 0.25) = 240s
        assert duration == pytest.approx(240.0)

    def test_empty_intro_outro_defaults_to_zero(self):
        """Missing intro/outro silence defaults to zero without error."""
        text = "hello"
        speakers = [{"id": "host", "speed": 1.0}]
        segments = [{"speaker": "host", "text": text}]
        config = {"default_pause_ms": 0}  # No intro/outro keys

        duration = _estimate_duration(segments, speakers, [0], config)
        assert duration >= 0


@pytest.mark.unit
class TestBuildPauseList:
    """One pause per render unit, taken from that unit's LAST segment."""

    def test_one_pause_per_segment_and_no_trailing_pause(self):
        segments = [{"speaker": "a", "text": "x"} for _ in range(3)]
        units = [RenderUnit((0,), "a", False), RenderUnit((1,), "a", False), RenderUnit((2,), "a", False)]

        assert _build_pause_list(units, segments, 400) == [400, 400, 0]

    def test_dialogue_unit_takes_its_last_segments_pause(self):
        segments = [
            {"speaker": "a", "text": "x", "pause_after": 111},
            {"speaker": "b", "text": "x", "pause_after": 222},
            {"speaker": "a", "text": "x"},
        ]
        units = [RenderUnit((0, 1), "a", True), RenderUnit((2,), "a", False)]

        # 111 belongs to a turn inside the run; the model paces that gap.
        assert _build_pause_list(units, segments, 400) == [222, 0]

    def test_single_unit_gets_no_pause_at_all(self):
        segments = [{"speaker": "a", "text": "x", "pause_after": 5000}]

        assert _build_pause_list([RenderUnit((0,), "a", False)], segments, 400) == [0]


@pytest.mark.unit
class TestSafeTitle:
    """Unit tests for _safe_title."""

    def test_alphanumeric_unchanged(self):
        """Alphanumeric titles pass through unchanged."""
        assert _safe_title("mypodcast123") == "mypodcast123"

    def test_spaces_replaced_with_underscores(self):
        """Spaces are replaced with underscores."""
        assert _safe_title("my podcast title") == "my_podcast_title"

    def test_hyphens_and_underscores_preserved(self):
        """Hyphens and underscores are preserved."""
        assert _safe_title("my-podcast_ep1") == "my-podcast_ep1"

    def test_special_chars_replaced(self):
        """Special characters are replaced with underscores."""
        result = _safe_title("podcast: vol.1 (2024)")
        assert ":" not in result
        assert "(" not in result
        assert ")" not in result

    def test_empty_string_returns_fallback(self):
        """Empty-ish string returns 'podcast' fallback."""
        assert _safe_title("!!!") == "podcast"

    def test_unicode_preserved(self):
        """Unicode letters (accented chars) are treated as alphanumeric and preserved."""
        result = _safe_title("caf\u00e9 podcast")
        # \u00e9 is alphanumeric per str.isalnum(), so it is kept
        assert result == "caf\u00e9_podcast"


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_happy_path(mocker, tmp_audio_path):
    """generate_podcast produces a PodcastResult when TTS and storage succeed.

    The _stitch_audio and TTS calls are mocked so ffmpeg is not required.
    """
    from sanzaru.storage.local import LocalStorageBackend

    # Stub TTS response — raw bytes content doesn't matter (stitching is mocked)
    fake_audio_bytes = b"FAKE_MP3_SEGMENT"
    mock_response = mocker.MagicMock()
    mock_response.content = fake_audio_bytes

    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    # TTS now routes through the provider layer, which resolves the client there.
    patch_openai_chunks(mocker, mock_client.audio.speech.create)

    # Stub _stitch_audio so pydub/ffmpeg is never invoked
    fake_stitched = b"FAKE_STITCHED_OUTPUT"
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=fake_stitched)

    # Use local storage backend pointing at tmp dir
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "test_ep1",
        "speakers": [
            {"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "Confident"},
            {"id": "cohost", "name": "Sam", "voice": "nova", "speed": 1.0, "instructions": "Curious"},
        ],
        "segments": [
            {"speaker": "host", "text": "Welcome to the show."},
            {"speaker": "cohost", "text": "Great to be here."},
            {"speaker": "host", "text": "Let us get started."},
        ],
        "config": {
            "default_pause_ms": 300,
            "intro_silence_ms": 200,
            "outro_silence_ms": 200,
            "normalize_loudness": True,
            "output_format": "mp3",
            "output_bitrate": "128k",
        },
    }

    from sanzaru.tools.podcast import generate_podcast

    result = await generate_podcast(script)

    assert isinstance(result, PodcastResult)
    assert result.title == "test_ep1"
    assert result.segment_count == 3
    assert result.speakers == ["Alex", "Sam"]
    assert result.output_file.startswith("test_ep1_")
    assert result.output_file.endswith(".mp3")
    assert result.estimated_duration_seconds >= 0

    # TTS was called once per segment
    assert mock_client.audio.speech.create.call_count == 3

    # Output file was written to storage
    output_path = tmp_audio_path / result.output_file
    assert output_path.exists()
    assert output_path.read_bytes() == fake_stitched

    # Transcript includes all speakers with correct format
    assert result.transcript == (
        "**Alex:** Welcome to the show.\n\n**Sam:** Great to be here.\n\n**Alex:** Let us get started."
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_no_ffmpeg_stops_an_openai_episode_before_any_speech(mocker, tmp_audio_path):
    """OpenAI speech encodes Realtime PCM itself (#112); without ffmpeg nothing may be rendered."""
    from sanzaru.audio.providers import openai_provider
    from sanzaru.storage.local import LocalStorageBackend

    create = mocker.AsyncMock()
    patch_openai_chunks(mocker, create)
    mocker.patch.object(openai_provider.shutil, "which", return_value=None)
    mocker.patch(
        "sanzaru.infrastructure.file_system.get_storage",
        return_value=LocalStorageBackend(path_overrides={"audio": tmp_audio_path}),
    )

    from sanzaru.tools.podcast import generate_podcast

    with pytest.raises(RuntimeError, match="ffmpeg"):
        await generate_podcast(
            {
                "speakers": [{"id": "a", "name": "A", "voice": "ash"}, {"id": "b", "name": "B", "voice": "marin"}],
                "segments": [{"speaker": "a", "text": "hello"}, {"speaker": "b", "text": "hi"}],
            }
        )

    assert create.call_count == 0
    assert not list(tmp_audio_path.iterdir())


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_bad_speaker_type_costs_nothing(mocker, tmp_audio_path):
    """`_validate_script` promises to "fail before spending a single API call".
    A non-string `name` alongside an explicit `id` broke that promise the
    hardest: it rendered, wrote the file, then died in PodcastResult."""
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    stitch = mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    mocker.patch(
        "sanzaru.infrastructure.file_system.get_storage",
        return_value=LocalStorageBackend(path_overrides={"audio": tmp_audio_path}),
    )

    from sanzaru.tools.podcast import generate_podcast

    with pytest.raises(ValueError, match="must be strings"):
        await generate_podcast(
            {
                "speakers": [{"id": "a", "name": 123, "voice": "ash"}],
                "segments": [{"speaker": "a", "text": "hello"}],
            }
        )

    assert mock_client.audio.speech.create.call_count == 0
    assert stitch.call_count == 0
    assert not list(tmp_audio_path.iterdir())  # no orphaned mp3


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_honors_an_explicit_filename(mocker, tmp_audio_path):
    """`filename` is written verbatim and reported back — #54.

    Before this, the CLI let the tool auto-name the episode and renamed it
    afterwards, so `output_file` named a file that no longer existed.
    """
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "Some Long Title",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "host", "text": "Hello."}],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    from sanzaru.tools.podcast import generate_podcast

    result = await generate_podcast(script, filename="eleven-demo.mp3")

    assert result.output_file == "eleven-demo.mp3"
    assert (tmp_audio_path / "eleven-demo.mp3").read_bytes() == b"STITCHED"
    # The autogenerated name must not also have been written.
    assert not list(tmp_audio_path.glob("Some_Long_Title_*.mp3"))


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("bad", ["../escape.mp3", "sub/ep.mp3", "a\\b.mp3", "..", "x" * 201])
async def test_generate_podcast_rejects_a_bad_filename_before_spending(bad, mocker, tmp_audio_path):
    """The storage layer would catch traversal too — but only at the final
    write, after the whole episode has been synthesized and billed. And the
    Databricks backend *strips* directories instead of rejecting them, which
    would put a name in the envelope that no file on disk has."""
    from sanzaru.storage.local import LocalStorageBackend

    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock()
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    stitch = mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "host", "text": "Hello."}],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    from sanzaru.tools.podcast import generate_podcast

    with pytest.raises(ValueError, match="filename"):
        await generate_podcast(script, filename=bad)

    # Nothing was rendered and nothing was written.
    assert mock_client.audio.speech.create.call_count == 0
    assert stitch.call_count == 0
    assert not list(tmp_audio_path.iterdir())


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_treats_an_empty_filename_as_absent(mocker, tmp_audio_path, caplog):
    """`written_name = filename or <auto>` already read "" as absent, so warning
    about it described a file that was never written."""
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "host", "text": "Hello."}],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    from sanzaru.tools.podcast import generate_podcast

    with caplog.at_level("WARNING"):
        result = await generate_podcast(script, filename="")

    assert result.output_file.startswith("ep_")
    assert "does not end in" not in caplog.text


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_warns_when_filename_suffix_contradicts_format(mocker, tmp_audio_path, caplog):
    """A .wav name on an mp3 render is the caller's call, but it gets said out loud."""
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "host", "text": "Hello."}],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    from sanzaru.tools.podcast import generate_podcast

    with caplog.at_level("WARNING"):
        result = await generate_podcast(script, filename="episode.wav")

    assert result.output_file == "episode.wav"
    assert "output_format" in caplog.text


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_single_speaker_transcript(mocker, tmp_audio_path):
    """generate_podcast transcript for a single segment has correct format."""
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    # TTS now routes through the provider layer, which resolves the client there.
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")

    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)

    script = {
        "title": "solo",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "host", "text": "Hello there."}],
        "config": {
            "default_pause_ms": 600,
            "normalize_loudness": True,
            "output_format": "mp3",
        },
    }

    from sanzaru.tools.podcast import generate_podcast

    result = await generate_podcast(script)
    assert result.transcript == "**Alex:** Hello there."


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_validation_error():
    """generate_podcast raises ValueError on invalid script."""
    from sanzaru.tools.podcast import generate_podcast

    with pytest.raises(ValueError, match="missing required field"):
        await generate_podcast({"title": "oops"})  # Missing speakers, segments, config


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_unknown_speaker_raises():
    """generate_podcast raises ValueError when segment references unknown speaker."""
    from sanzaru.tools.podcast import generate_podcast

    script = {
        "title": "bad",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": ""}],
        "segments": [{"speaker": "nobody", "text": "This will fail."}],
        "config": {
            "default_pause_ms": 600,
            "normalize_loudness": True,
            "output_format": "mp3",
        },
    }

    with pytest.raises(ValueError, match="unknown speaker id"):
        await generate_podcast(script)


# ==================== PROVIDER SUPPORT ====================


@pytest.mark.unit
class TestValidateScriptProviders:
    """Provider-aware validation. Every existing OpenAI script must still pass."""

    def test_openai_is_the_default(self, minimal_script):
        # No provider anywhere — the OpenAI speed range applies (1.4 is outside
        # ElevenLabs' 0.7-1.2).
        minimal_script["speakers"][0]["speed"] = 1.4
        _validate_script(minimal_script)

    def test_unknown_speaker_provider_raises(self, minimal_script):
        minimal_script["speakers"][0]["provider"] = "azure"
        with pytest.raises(ValueError, match=r"Speaker 0 \('host'\) 'provider': unknown provider"):
            _validate_script(minimal_script)

    def test_unknown_config_provider_raises(self, minimal_script):
        minimal_script["config"]["provider"] = "azure"
        with pytest.raises(ValueError, match="PodcastConfig 'provider': unknown provider"):
            _validate_script(minimal_script)

    def test_elevenlabs_speaker_needs_a_voice_id(self, minimal_script):
        minimal_script["speakers"][0]["provider"] = "elevenlabs"
        minimal_script["speakers"][0]["voice"] = ""
        with pytest.raises(ValueError, match="requires an explicit voice id"):
            _validate_script(minimal_script)

    def test_elevenlabs_speed_range_is_narrower(self, minimal_script):
        minimal_script["speakers"][0]["provider"] = "elevenlabs"
        minimal_script["speakers"][0]["voice"] = "voice_abc"
        minimal_script["speakers"][0]["speed"] = 3.0
        with pytest.raises(ValueError, match="between 0.7 and 1.2 for provider='elevenlabs'"):
            _validate_script(minimal_script)

    def test_default_v4_rejects_speed(self, minimal_script):
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "speed": 1.1})
        with pytest.raises(ValueError, match="eleven_v4 ignores speed"):
            _validate_script(minimal_script)

    def test_default_v4_accepts_neutral_speed(self, minimal_script):
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "speed": 1.0})
        _validate_script(minimal_script)

    def test_config_provider_applies_to_all_speakers(self, minimal_script):
        minimal_script["config"]["provider"] = "elevenlabs"
        minimal_script["speakers"][0]["voice"] = "v1"
        minimal_script["speakers"][0]["speed"] = 2.0
        with pytest.raises(ValueError, match="provider='elevenlabs'"):
            _validate_script(minimal_script)

    def test_speaker_provider_overrides_config(self, minimal_script):
        # config says elevenlabs, the speaker says openai — 1.4 is legal there.
        minimal_script["config"]["provider"] = "elevenlabs"
        minimal_script["speakers"][0]["provider"] = "openai"
        minimal_script["speakers"][0]["speed"] = 1.4
        _validate_script(minimal_script)

    def test_default_provider_argument_applies(self, minimal_script):
        minimal_script["speakers"][0]["voice"] = "v1"
        minimal_script["speakers"][0]["speed"] = 2.0
        with pytest.raises(ValueError, match="provider='elevenlabs'"):
            _validate_script(minimal_script, default_provider="elevenlabs")

    def test_speed_override_uses_the_speakers_provider_range(self, minimal_script):
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "speed": 1.0})
        minimal_script["segments"][0]["speed_override"] = 3.0
        with pytest.raises(ValueError, match="speed_override must be between 0.7 and 1.2"):
            _validate_script(minimal_script)

    def test_speed_override_is_probed_against_the_speakers_model(self, minimal_script):
        """0.9 is inside ElevenLabs' 0.7-1.2 range, so only the per-model rule can
        reject it — and the speaker pass only ever probed speaker['speed'].

        Without the per-segment probe this raises inside the task group, after
        sibling segments have already spent API calls.
        """
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "model": "eleven_v3"})
        minimal_script["segments"][0]["speed_override"] = 0.9
        with pytest.raises(ValueError, match="Segment 0 speed_override: eleven_v3 ignores speed"):
            _validate_script(minimal_script)

    def test_supported_speed_override_passes_the_probe(self, minimal_script):
        minimal_script["speakers"][0].update(
            {"provider": "elevenlabs", "voice": "v1", "model": "eleven_multilingual_v2"}
        )
        minimal_script["segments"][0]["speed_override"] = 0.9
        _validate_script(minimal_script)

    def test_cross_provider_model_rejected(self, minimal_script):
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "model": "tts-1"})
        with pytest.raises(ValueError, match="not an ElevenLabs model"):
            _validate_script(minimal_script)

    def test_voice_settings_unknown_key(self, minimal_script):
        minimal_script["speakers"][0].update({"provider": "elevenlabs", "voice": "v1", "voice_settings": {"warmth": 1}})
        with pytest.raises(ValueError, match="unknown key 'warmth'"):
            _validate_script(minimal_script)

    def test_voice_settings_wrong_type(self, minimal_script):
        minimal_script["speakers"][0].update(
            {"provider": "elevenlabs", "voice": "v1", "voice_settings": {"stability": "high"}}
        )
        with pytest.raises(ValueError, match="voice_settings\\['stability'\\] must be a number"):
            _validate_script(minimal_script)

    @pytest.mark.parametrize("value", [True, False])
    def test_voice_settings_bool_is_not_a_number(self, minimal_script, value):
        """isinstance(True, int) is True, so bool has to be excluded explicitly —
        otherwise `{"stability": true}` clears both the type and range checks."""
        minimal_script["speakers"][0].update(
            {"provider": "elevenlabs", "voice": "v1", "voice_settings": {"stability": value}}
        )
        with pytest.raises(ValueError, match="voice_settings\\['stability'\\] must be a number"):
            _validate_script(minimal_script)

    def test_voice_settings_out_of_range(self, minimal_script):
        minimal_script["speakers"][0].update(
            {"provider": "elevenlabs", "voice": "v1", "voice_settings": {"style": 1.5}}
        )
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            _validate_script(minimal_script)

    def test_valid_voice_settings_pass(self, minimal_script):
        minimal_script["speakers"][0].update(
            {
                "provider": "elevenlabs",
                "voice": "v1",
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.9, "use_speaker_boost": True},
            }
        )
        _validate_script(minimal_script)

    @pytest.mark.parametrize("value", [0, -1, "three"])
    def test_invalid_max_concurrency(self, minimal_script, value):
        minimal_script["config"]["max_concurrency"] = value
        with pytest.raises(ValueError, match="max_concurrency' must be a positive integer"):
            _validate_script(minimal_script)

    def test_valid_max_concurrency(self, minimal_script):
        minimal_script["config"]["max_concurrency"] = 2
        _validate_script(minimal_script)


@pytest.fixture
def podcast_env(mocker, tmp_audio_path):
    """Mock storage + stubbed stitching so ffmpeg/pydub is never invoked."""
    from sanzaru.storage.local import LocalStorageBackend

    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    storage = LocalStorageBackend(path_overrides={"audio": tmp_audio_path})
    mocker.patch("sanzaru.infrastructure.file_system.get_storage", return_value=storage)
    return storage


def _openai_client(mocker, content=b"OPENAI_MP3"):
    response = mocker.MagicMock()
    response.content = content
    client = mocker.MagicMock()
    client.audio.speech.create = mocker.AsyncMock(return_value=response)
    patch_openai_chunks(mocker, client.audio.speech.create)
    return client


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_mixed_providers(mocker, podcast_env, fake_elevenlabs):
    """One episode, one speaker per provider — each must hit its own client."""
    from sanzaru.tools.podcast import generate_podcast

    openai_client = _openai_client(mocker)
    el_client = fake_elevenlabs.Client(chunks=(b"EL_MP3",))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=el_client)

    script = {
        "title": "mixed_ep",
        "speakers": [
            {"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "Confident"},
            {
                "id": "guest",
                "name": "Sam",
                "voice": "voice_xyz",
                "speed": 1.0,
                "instructions": "ignored by elevenlabs",
                "provider": "elevenlabs",
                "voice_settings": {"stability": 0.4},
            },
        ],
        "segments": [
            {"speaker": "host", "text": "Welcome back."},
            {"speaker": "guest", "text": "Glad to be here."},
            {"speaker": "host", "text": "Let us dig in."},
        ],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    result = await generate_podcast(script)

    # Two OpenAI segments, one ElevenLabs segment.
    assert openai_client.audio.speech.create.await_count == 2
    assert len(el_client.text_to_speech.calls) == 1

    el_call = el_client.text_to_speech.calls[0]
    assert el_call["voice_id"] == "voice_xyz"
    assert el_call["model_id"] == "eleven_v4"
    assert el_call["voice_settings"].stability == 0.4

    # Envelope shape is unchanged, so downstream QC tooling doesn't fork.
    assert isinstance(result, PodcastResult)
    assert result.segment_count == 3
    assert result.speakers == ["Alex", "Sam"]
    assert "**Sam:** Glad to be here." in result.transcript


@pytest.mark.integration
@pytest.mark.anyio
async def test_openai_segments_carry_voice_speed_and_instructions(mocker, podcast_env):
    """The per-segment kwargs actually reaching the API were previously untested."""
    from sanzaru.tools.podcast import generate_podcast

    client = _openai_client(mocker)
    script = {
        "title": "kwargs_ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "onyx", "speed": 1.25, "instructions": "Be warm"}],
        "segments": [
            {"speaker": "host", "text": "First."},
            {"speaker": "host", "text": "Second.", "speed_override": 0.8, "instruction_override": "Be terse"},
        ],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    await generate_podcast(script)

    calls = {c.kwargs["input"]: c.kwargs for c in client.audio.speech.create.await_args_list}
    # onyx was a speech-endpoint voice the Realtime API refuses; a saved script
    # naming it still renders, on the nearest voice it has (#112).
    assert calls["First."]["voice"] == "cedar"
    assert calls["First."]["speed"] == 1.25
    assert calls["First."]["instructions"] == "Be warm"
    assert calls["Second."]["speed"] == 0.8
    assert calls["Second."]["instructions"] == "Be terse"


@pytest.mark.integration
@pytest.mark.anyio
async def test_empty_instruction_override_is_honored(mocker, podcast_env):
    """An intentional empty override must not fall back to the speaker's instructions."""
    from sanzaru.tools.podcast import generate_podcast

    client = _openai_client(mocker)
    script = {
        "title": "override_ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "Be dramatic"}],
        "segments": [{"speaker": "host", "text": "Plainly.", "instruction_override": ""}],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    await generate_podcast(script)

    assert client.audio.speech.create.await_args.kwargs["instructions"] == ""


@pytest.mark.integration
@pytest.mark.anyio
async def test_speed_override_beats_the_speakers_voice_settings_speed(mocker, podcast_env, fake_elevenlabs):
    """The segment override is the most specific value in the script, so it must
    reach the API — a speaker-level voice_settings['speed'] would otherwise
    swallow it, since that is the knob ElevenLabs actually reads."""
    from sanzaru.tools.podcast import generate_podcast

    el_client = fake_elevenlabs.Client(chunks=(b"EL_MP3",))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=el_client)

    script = {
        "title": "override_speed_ep",
        "speakers": [
            {
                "id": "guest",
                "name": "Sam",
                "voice": "voice_xyz",
                "speed": 1.0,
                "instructions": "",
                "provider": "elevenlabs",
                "model": "eleven_multilingual_v2",
                "voice_settings": {"stability": 0.4, "speed": 1.1},
            }
        ],
        "segments": [
            {"speaker": "guest", "text": "Normal pace."},
            {"speaker": "guest", "text": "Slower now.", "speed_override": 0.8},
        ],
        "config": {"default_pause_ms": 300, "normalize_loudness": True, "output_format": "mp3"},
    }

    await generate_podcast(script)

    calls = {call["text"]: call["voice_settings"] for call in el_client.text_to_speech.calls}
    assert calls["Normal pace."].speed == 1.1
    assert calls["Slower now."].speed == 0.8
    # Only speed is replaced; the rest of the speaker's tuning still applies.
    assert calls["Slower now."].stability == 0.4
    # And the speaker's own dict is untouched, so segment order cannot matter.
    assert script["speakers"][0]["voice_settings"]["speed"] == 1.1


@pytest.mark.integration
@pytest.mark.anyio
async def test_elevenlabs_fan_out_respects_max_concurrency(mocker, podcast_env, fake_elevenlabs):
    import anyio

    from sanzaru.tools.podcast import generate_podcast

    in_flight = 0
    peak = 0

    async def track():
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await anyio.sleep(0)
        in_flight -= 1

    el_client = fake_elevenlabs.Client(chunks=(b"EL",), on_call=track)
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=el_client)

    script = {
        "title": "concurrency_ep",
        "speakers": [
            {
                "id": "host",
                "name": "Alex",
                "voice": "v1",
                "speed": 1.0,
                "instructions": "",
                "provider": "elevenlabs",
            }
        ],
        "segments": [{"speaker": "host", "text": f"Segment {i}."} for i in range(8)],
        "config": {
            "default_pause_ms": 200,
            "normalize_loudness": True,
            "output_format": "mp3",
            "max_concurrency": 2,
        },
    }

    result = await generate_podcast(script)

    assert peak <= 2
    assert len(el_client.text_to_speech.calls) == 8
    # Order is by index, not completion — the limiter only delays task entry.
    assert [c["text"] for c in el_client.text_to_speech.calls] != [] and result.segment_count == 8


@pytest.mark.integration
@pytest.mark.anyio
async def test_openai_fan_out_runs_at_the_provider_session_cap(mocker, podcast_env, monkeypatch):
    """Each OpenAI chunk is its own Realtime session now (#112), so the provider
    caps itself at DEFAULT_OPENAI_TTS_CONCURRENCY rather than reporting no cap."""
    import anyio

    from sanzaru.audio.providers.openai_provider import DEFAULT_OPENAI_TTS_CONCURRENCY
    from sanzaru.tools.podcast import generate_podcast

    in_flight = 0
    peak = 0

    async def create(**kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await anyio.sleep(0)
        in_flight -= 1
        response = mocker.MagicMock()
        response.content = b"MP3"
        return response

    client = mocker.MagicMock()
    client.audio.speech.create = mocker.AsyncMock(side_effect=create)
    patch_openai_chunks(mocker, client.audio.speech.create)

    script = {
        "title": "unbounded_ep",
        "speakers": [{"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "x"}],
        "segments": [{"speaker": "host", "text": f"Segment {i}."} for i in range(DEFAULT_OPENAI_TTS_CONCURRENCY + 4)],
        "config": {"default_pause_ms": 200, "normalize_loudness": True, "output_format": "mp3"},
    }

    monkeypatch.delenv("SANZARU_OPENAI_MAX_CONCURRENCY", raising=False)
    await generate_podcast(script)

    assert peak == DEFAULT_OPENAI_TTS_CONCURRENCY


@pytest.mark.integration
@pytest.mark.anyio
async def test_segment_order_is_preserved_under_a_limiter(mocker, podcast_env, fake_elevenlabs):
    """Stitching receives segments in script order even when renders finish out of order."""
    from sanzaru.tools.podcast import generate_podcast

    class OrderedTTS:
        def __init__(self):
            self.calls = []

        def convert(self, **kwargs):
            self.calls.append(kwargs)
            text = kwargs["text"]

            async def _stream():
                # Later segments finish first.
                import anyio

                await anyio.sleep(0.001 * (5 - len(text)))
                yield text.encode()

            return _stream()

    client = fake_elevenlabs.Client()
    client.text_to_speech = OrderedTTS()
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)
    stitch = mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")

    script = {
        "title": "order_ep",
        "speakers": [
            {"id": "h", "name": "A", "voice": "v1", "speed": 1.0, "instructions": "", "provider": "elevenlabs"}
        ],
        "segments": [{"speaker": "h", "text": t} for t in ("aaaa", "bbb", "cc", "d")],
        "config": {
            "default_pause_ms": 100,
            "normalize_loudness": True,
            "output_format": "mp3",
            "max_concurrency": 4,
        },
    }

    await generate_podcast(script)

    assert stitch.call_args.kwargs["segment_bytes_list"] == [b"aaaa", b"bbb", b"cc", b"d"]


@pytest.mark.integration
def test_stitch_normalizes_mixed_sample_rates(tmp_path):
    """OpenAI mp3 is 24kHz, ElevenLabs mp3_44100_128 is 44.1kHz.

    pydub resamples on concatenation anyway, but _stitch_audio pins the rate so
    a mixed-provider episode is deterministic regardless of segment order.
    Needs a real encoder, so it is skipped where ffmpeg is unavailable.
    """
    import io
    import shutil

    if not (shutil.which("ffmpeg") or shutil.which("avconv")):
        pytest.skip("ffmpeg not available")

    from pydub import AudioSegment
    from pydub.generators import Sine

    from sanzaru.tools.podcast import _stitch_audio

    def mp3_bytes(freq: int, rate: int, ms: int = 500) -> bytes:
        seg = Sine(freq, sample_rate=rate).to_audio_segment(duration=ms).set_channels(1)
        buf = io.BytesIO()
        seg.export(buf, format="mp3")
        return buf.getvalue()

    out = _stitch_audio(
        segment_bytes_list=[mp3_bytes(440, 24000), mp3_bytes(660, 44100), mp3_bytes(440, 24000)],
        pause_ms_list=[300, 300, 0],
        intro_ms=200,
        outro_ms=200,
        normalize_loudness=True,
        output_format="mp3",
        output_bitrate="192k",
    )

    final = AudioSegment.from_mp3(io.BytesIO(out))
    assert final.frame_rate == 44100
    assert final.channels == 1
    # 200 intro + 3x500 speech + 300 + 300 pauses + 200 outro = 2500ms.
    # A resampling bug would stretch or squash the 24kHz segments.
    assert 2400 <= len(final) <= 2600


# ==================== THE `model` ARGUMENT ====================
# It used to be dropped for anything but OpenAI speakers, so
# `--provider elevenlabs --model eleven_flash_v2_5` silently rendered on
# eleven_v3 — wrong chunk budget, wrong concurrency cap, wrong price.


def _elevenlabs_script(**speaker_extra):
    speaker = {"id": "host", "name": "Alex", "voice": "v1", "speed": 1.0, "instructions": "", "provider": "elevenlabs"}
    speaker.update(speaker_extra)
    return {
        "title": "model_ep",
        "speakers": [speaker],
        "segments": [{"speaker": "host", "text": "Hello there."}],
        "config": {"default_pause_ms": 200, "normalize_loudness": True, "output_format": "mp3"},
    }


@pytest.mark.integration
@pytest.mark.anyio
async def test_elevenlabs_model_argument_reaches_the_api(mocker, podcast_env, fake_elevenlabs):
    client = fake_elevenlabs.Client(chunks=(b"EL",))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)
    from sanzaru.tools.podcast import generate_podcast

    await generate_podcast(_elevenlabs_script(), model="eleven_flash_v2_5", provider="elevenlabs")

    assert client.text_to_speech.calls[0]["model_id"] == "eleven_flash_v2_5"


@pytest.mark.integration
@pytest.mark.anyio
async def test_speaker_model_still_beats_the_argument(mocker, podcast_env, fake_elevenlabs):
    client = fake_elevenlabs.Client(chunks=(b"EL",))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)
    from sanzaru.tools.podcast import generate_podcast

    await generate_podcast(
        _elevenlabs_script(model="eleven_multilingual_v2"),
        model="eleven_flash_v2_5",
        provider="elevenlabs",
    )

    assert client.text_to_speech.calls[0]["model_id"] == "eleven_multilingual_v2"


@pytest.mark.integration
@pytest.mark.anyio
async def test_foreign_model_falls_back_per_provider(mocker, podcast_env, fake_elevenlabs):
    """A mixed episode gets one `model`; the provider it does not name must not explode."""
    openai_client = _openai_client(mocker)
    el_client = fake_elevenlabs.Client(chunks=(b"EL",))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=el_client)
    from sanzaru.tools.podcast import generate_podcast

    script = {
        "title": "mixed_model_ep",
        "speakers": [
            {"id": "host", "name": "Alex", "voice": "ash", "speed": 1.0, "instructions": "Warm", "provider": "openai"},
            {"id": "guest", "name": "Sam", "voice": "v1", "speed": 1.0, "instructions": "", "provider": "elevenlabs"},
        ],
        "segments": [{"speaker": "host", "text": "Hi."}, {"speaker": "guest", "text": "Hello."}],
        "config": {"default_pause_ms": 200, "normalize_loudness": True, "output_format": "mp3"},
    }

    await generate_podcast(script, model="eleven_flash_v2_5", provider="elevenlabs")

    assert el_client.text_to_speech.calls[0]["model_id"] == "eleven_flash_v2_5"
    # OpenAI's resolve_model accepts unknown names, so a foreign one would
    # otherwise sail through to the API as-is.
    assert openai_client.audio.speech.create.await_args.kwargs["model"] == "gpt-realtime-2.1-mini"


@pytest.mark.audio
@pytest.mark.unit
def test_validation_checks_the_model_the_render_will_use():
    """Validation ran against a hardcoded "gpt-4o-mini-tts", so an ElevenLabs
    episode was rejected (or accepted) on the wrong model's rules.

    speed=1.1 is legal on eleven_flash_v2_5 and rejected by eleven_v3, so this
    also pins the error message to the model the caller actually chose.
    """
    from sanzaru.tools.podcast import _validate_script

    script = _elevenlabs_script()
    script["speakers"][0]["speed"] = 1.1

    _validate_script(script, default_provider="elevenlabs", default_model="eleven_flash_v2_5")

    with pytest.raises(ValueError, match="eleven_v3 ignores speed adjustment"):
        _validate_script(script, default_provider="elevenlabs", default_model="eleven_v3")


# ==================== DERIVED CONCURRENCY LIMITS ====================
# Every other concurrency test pins config.max_concurrency, which bypasses the
# derivation entirely. These exercise the derived path.


def _mixed_model_script(first: str, second: str):
    """One ElevenLabs episode using two models with different caps (flash 4, v3 2)."""
    return {
        "title": f"caps_{first}_{second}",
        "speakers": [
            {
                "id": name,
                "name": name,
                "voice": f"v_{name}",
                "speed": 1.0,
                "instructions": "",
                "provider": "elevenlabs",
                "model": model,
            }
            for name, model in (("first", first), ("second", second))
        ],
        # Enough segments per speaker that a cap of 4 is actually reachable.
        "segments": [{"speaker": s, "text": f"Segment {i}."} for i in range(4) for s in ("first", "second")],
        "config": {"default_pause_ms": 200, "normalize_loudness": True, "output_format": "mp3"},
    }


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "second"),
    [("eleven_flash_v2_5", "eleven_v3"), ("eleven_v3", "eleven_flash_v2_5")],
)
async def test_provider_limiter_takes_the_smallest_model_cap(mocker, podcast_env, fake_elevenlabs, first, second):
    """One limiter serves both models, so the tighter cap has to win.

    Listing the flash speaker first used to yield a limiter of 4 and run the
    eleven_v3 segments four-wide — the case that returns HTTP 429 on Free tier.
    """
    import anyio

    from sanzaru.tools.podcast import generate_podcast

    in_flight = 0
    peak = 0

    async def track():
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await anyio.sleep(0)
        in_flight -= 1

    client = fake_elevenlabs.Client(chunks=(b"EL",), on_call=track)
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

    await generate_podcast(_mixed_model_script(first, second), provider="elevenlabs")

    assert peak == 2
    assert len(client.text_to_speech.calls) == 8


@pytest.mark.integration
@pytest.mark.anyio
async def test_config_max_concurrency_still_overrides_the_derived_cap(mocker, podcast_env, fake_elevenlabs):
    """A paid tier raises the cap past what the model table knows about."""
    import anyio

    from sanzaru.tools.podcast import generate_podcast

    in_flight = 0
    peak = 0

    async def track():
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await anyio.sleep(0)
        in_flight -= 1

    client = fake_elevenlabs.Client(chunks=(b"EL",), on_call=track)
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

    script = _mixed_model_script("eleven_flash_v2_5", "eleven_v3")
    script["config"]["max_concurrency"] = 8

    await generate_podcast(script, provider="elevenlabs")

    assert peak == 8


@pytest.mark.audio
@pytest.mark.unit
def test_unbounded_never_wins_a_min_against_a_real_cap():
    """0 means unbounded, so min() would silently pin a provider to zero."""
    from sanzaru.tools.podcast import _derive_concurrency_limits

    class FakeProvider:
        def __init__(self, name, caps):
            self.name = name
            self._caps = caps

        def max_concurrency(self, model):
            return self._caps[model]

    capped = FakeProvider("elevenlabs", {"a": 0, "b": 2})
    unbounded = FakeProvider("openai", {"c": 0, "d": 0})

    limits = _derive_concurrency_limits(
        {"s1": capped, "s2": capped, "s3": unbounded, "s4": unbounded},
        {"s1": "a", "s2": "b", "s3": "c", "s4": "d"},
    )

    assert limits == {"elevenlabs": 2, "openai": 0}


@pytest.mark.integration
@pytest.mark.anyio
async def test_generate_podcast_reports_characters_submitted(mocker, tmp_audio_path):
    """#52: the envelope reported nothing about what an episode cost.

    On ElevenLabs' shared free tier of 10,000 characters a month this is the
    single most important number, and it had to be counted by hand from the
    script before rendering — a number the tool already knows.
    """
    from sanzaru.storage.local import LocalStorageBackend

    mock_response = mocker.MagicMock()
    mock_response.content = b"FAKE"
    mock_client = mocker.MagicMock()
    mock_client.audio.speech.create = mocker.AsyncMock(return_value=mock_response)
    patch_openai_chunks(mocker, mock_client.audio.speech.create)
    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    mocker.patch(
        "sanzaru.infrastructure.file_system.get_storage",
        return_value=LocalStorageBackend(path_overrides={"audio": tmp_audio_path}),
    )

    from sanzaru.tools.podcast import generate_podcast

    first, second = "Welcome to the show.", "Great to be here."
    result = await generate_podcast(
        {
            "speakers": [{"id": "a", "name": "Alex", "voice": "ash"}],
            "segments": [{"speaker": "a", "text": first}, {"speaker": "a", "text": second}],
        }
    )

    assert len(result.usage) == 1
    row = result.usage[0]
    assert row.provider == "openai"
    assert row.characters == len(first) + len(second)
    assert row.requests == 2


@pytest.mark.integration
@pytest.mark.anyio
async def test_usage_is_reported_per_provider(mocker, tmp_audio_path):
    """One episode can mix providers, and only ElevenLabs draws on a quota."""
    pytest.importorskip("elevenlabs")
    from sanzaru.storage.local import LocalStorageBackend

    openai_response = mocker.MagicMock()
    openai_response.content = b"FAKE"
    openai_client = mocker.MagicMock()
    openai_client.audio.speech.create = mocker.AsyncMock(return_value=openai_response)
    patch_openai_chunks(mocker, openai_client.audio.speech.create)

    async def fake_stream(**kwargs):
        yield b"ELEVEN"

    eleven_client = mocker.MagicMock()
    eleven_client.text_to_speech.convert = mocker.MagicMock(side_effect=lambda **kw: fake_stream(**kw))
    mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=eleven_client)

    mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    mocker.patch(
        "sanzaru.infrastructure.file_system.get_storage",
        return_value=LocalStorageBackend(path_overrides={"audio": tmp_audio_path}),
    )

    from sanzaru.tools.podcast import generate_podcast

    openai_line, eleven_line = "A line from OpenAI.", "A line from ElevenLabs."
    result = await generate_podcast(
        {
            "speakers": [
                {"id": "a", "name": "Alex", "voice": "ash", "provider": "openai"},
                {"id": "b", "name": "Sam", "voice": "voice_id_here", "provider": "elevenlabs"},
            ],
            "segments": [
                {"speaker": "a", "text": openai_line},
                {"speaker": "b", "text": eleven_line},
            ],
        }
    )

    by_provider = {row.provider: row for row in result.usage}
    assert set(by_provider) == {"openai", "elevenlabs"}
    assert by_provider["openai"].characters == len(openai_line)
    assert by_provider["elevenlabs"].characters == len(eleven_line)


@pytest.mark.unit
class TestResourceBoundsAreValidatedNotAllocated:
    """The silence knobs and segment count are allocation sizes, not preferences.

    `_stitch_audio` turns each millisecond value straight into a zero-filled
    buffer, and each segment becomes its own task and its own HTTPS connection,
    so both have to be bounded before any synthesis is paid for rather than
    discovered when the host runs out of memory or file descriptors.
    """

    @pytest.mark.parametrize("knob", ["intro_silence_ms", "outro_silence_ms", "default_pause_ms"])
    def test_an_unbounded_silence_knob_is_rejected(self, minimal_script, knob):
        # ~44GB of silence after a fraction of a cent of TTS (CWE-789).
        minimal_script["config"] = {knob: 2_000_000_000}
        with pytest.raises(ValueError, match=f"{knob}.*between 0 and 60000"):
            _validate_script(minimal_script)

    def test_a_negative_silence_knob_is_rejected(self, minimal_script):
        minimal_script["config"] = {"intro_silence_ms": -1}
        with pytest.raises(ValueError, match="between 0 and 60000"):
            _validate_script(minimal_script)

    def test_a_plausible_silence_knob_still_passes(self, minimal_script):
        minimal_script["config"] = {"intro_silence_ms": 2_000, "outro_silence_ms": 3_000}
        _validate_script(minimal_script)

    def test_segment_pause_after_is_bounded_too(self, minimal_script):
        # Same allocation, reachable one segment at a time.
        minimal_script["segments"][0]["pause_after"] = 2_000_000_000
        with pytest.raises(ValueError, match="between 0 and 60000"):
            _validate_script(minimal_script)

    def test_an_unbounded_segment_count_is_rejected(self, minimal_script):
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi"} for _ in range(2_001)]
        with pytest.raises(ValueError, match="at most 2000 segments"):
            _validate_script(minimal_script)

    def test_the_total_silence_is_bounded_even_when_every_knob_passes(self, minimal_script):
        """Per-knob bounds compose: 100 segments each at the per-pause maximum
        is 100 minutes of silence, well past the hour the episode may hold."""
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi", "pause_after": 60_000} for _ in range(100)]
        with pytest.raises(ValueError, match="6000s of silence in total, over the 3600s ceiling"):
            _validate_script(minimal_script)

    def test_exactly_the_ceiling_still_passes(self, minimal_script):
        """Inclusive, and the arithmetic is the sum and nothing else — a script
        that lands on the ceiling to the millisecond is not over it."""
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi", "pause_after": 60_000} for _ in range(60)]
        minimal_script["config"] = {"intro_silence_ms": 0, "outro_silence_ms": 0, "default_pause_ms": 0}
        _validate_script(minimal_script)

    def test_a_long_but_ordinary_episode_is_not_rejected(self, minimal_script):
        """The complement: the segment cap at the default gap is twenty minutes
        of silence and passes. The trade the ceiling makes is documented by
        what it lets through, not only by what it refuses."""
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi"} for _ in range(2_000)]
        minimal_script["config"] = {}
        _, _, segments, _ = _validate_script(minimal_script)
        assert len(segments) == 2_000

    def test_intro_and_outro_count_toward_the_total(self, minimal_script):
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi", "pause_after": 60_000} for _ in range(60)]
        minimal_script["config"] = {"intro_silence_ms": 1, "default_pause_ms": 0}
        with pytest.raises(ValueError, match="of silence in total"):
            _validate_script(minimal_script)


@pytest.mark.unit
class TestNullPausesMeanNotSet:
    """A JSON `null` on an optional pause is ordinary model output and means
    "not set", exactly as an absent key does.

    `dict.get(key, default)` substitutes only for an absent key, so a present
    null used to reach `int(None)` in the total-silence sum — an uncaught
    TypeError (CLI exit 1, an opaque traceback over MCP) from a script the
    parent level rendered. The type check just above it had tolerated `None`
    on purpose; the sum was the one path that did not.
    """

    def test_a_null_default_pause_validates(self, minimal_script):
        minimal_script["config"] = {"default_pause_ms": None}
        _validate_script(minimal_script)

    def test_a_null_default_pause_validates_with_several_segments(self, two_speaker_script):
        two_speaker_script["config"]["default_pause_ms"] = None
        _validate_script(two_speaker_script)

    def test_a_null_default_pause_resolves_to_the_default(self, two_speaker_script):
        from sanzaru.tools.podcast import DEFAULT_PAUSE_MS, _default_pause_ms

        two_speaker_script["config"]["default_pause_ms"] = None
        _, _, segments, config = _validate_script(two_speaker_script)

        assert _default_pause_ms(config) == DEFAULT_PAUSE_MS
        units = [RenderUnit((0,), "host", False), RenderUnit((1,), "cohost", False), RenderUnit((2,), "host", False)]
        # Segment 1 carries its own 1000ms; the others fall back to the default.
        assert _build_pause_list(units, segments, _default_pause_ms(config)) == [DEFAULT_PAUSE_MS, 1000, 0]

    def test_a_null_segment_pause_falls_back_to_the_default(self, two_speaker_script):
        two_speaker_script["segments"][1]["pause_after"] = None
        _, _, segments, config = _validate_script(two_speaker_script)

        units = [RenderUnit((0,), "host", False), RenderUnit((1,), "cohost", False), RenderUnit((2,), "host", False)]
        assert _build_pause_list(units, segments, 600) == [600, 600, 0]

    def test_zero_is_a_real_pause_not_a_missing_one(self, two_speaker_script):
        """The obvious `or` fix would have read an explicit 0 as unset."""
        from sanzaru.tools.podcast import _default_pause_ms

        two_speaker_script["config"]["default_pause_ms"] = 0
        two_speaker_script["segments"][1]["pause_after"] = 0
        _, _, segments, config = _validate_script(two_speaker_script)

        assert _default_pause_ms(config) == 0
        units = [RenderUnit((0,), "host", False), RenderUnit((1,), "cohost", False), RenderUnit((2,), "host", False)]
        assert _build_pause_list(units, segments, _default_pause_ms(config)) == [0, 0, 0]

    def test_a_null_default_pause_counts_as_the_default_in_the_total(self, minimal_script):
        """The regression site itself, at the segment count that made it matter."""
        speaker = minimal_script["segments"][0]["speaker"]
        minimal_script["segments"] = [{"speaker": speaker, "text": "hi"} for _ in range(2_000)]
        minimal_script["config"] = {"default_pause_ms": None}
        _validate_script(minimal_script)

    def test_a_non_integer_segment_pause_is_still_a_usage_error(self, minimal_script):
        """Tolerating null did not loosen the type check for anything else."""
        minimal_script["segments"][0]["pause_after"] = "500"
        with pytest.raises(ValueError, match="'pause_after' must be an integer, got str"):
            _validate_script(minimal_script)


@pytest.mark.integration
@pytest.mark.anyio
async def test_a_null_default_pause_renders_the_default_gap(mocker, podcast_env):
    """End to end: the null reaches the stitch as the default, not as None."""
    from sanzaru.tools.podcast import DEFAULT_PAUSE_MS, generate_podcast

    _openai_client(mocker)
    stitch = mocker.patch("sanzaru.tools.podcast._stitch_audio", return_value=b"STITCHED")
    script = {
        "speakers": [{"name": "Alex", "voice": "ash"}],
        "segments": [
            {"speaker": "Alex", "text": "First.", "pause_after": None},
            {"speaker": "Alex", "text": "Second."},
        ],
        "config": {"default_pause_ms": None, "intro_silence_ms": None, "outro_silence_ms": None},
    }

    result = await generate_podcast(script)

    assert result.segment_count == 2
    assert stitch.call_args.kwargs["pause_ms_list"] == [DEFAULT_PAUSE_MS, 0]
    assert stitch.call_args.kwargs["intro_ms"] == 0
    assert stitch.call_args.kwargs["outro_ms"] == 0


# ==================== OUTPUT NAME IS CHECKED BEFORE SYNTHESIS ====================


def _one_line_script() -> dict:
    return {
        "title": "My Episode",
        "speakers": [{"id": "a", "name": "Alex", "voice": "ash"}],
        "segments": [{"speaker": "a", "text": "Hello."}],
    }


def _plant_checkpoint(media, stem: str) -> None:
    """An act checkpoint as `simulate_podcast` leaves it: audio plus sidecar."""
    import json

    (media / f"{stem}.mp3").write_bytes(b"VICTIM-PAID-AUDIO")
    (media / f"{stem}.json").write_text(
        json.dumps({"act_id": "act1", "title": "Act 1", "stop_reason": "complete", "usage": {}, "turns": []})
    )


@pytest.mark.integration
@pytest.mark.anyio
class TestOutputNameIsRefusedBeforeAnySynthesis:
    """Every refusal of the caller's `filename` costs nothing: no TTS request
    has gone out and nothing has been written when it lands. The three checks
    are one argument's validation and raise the same type, so the CLI reports
    all of them as usage (exit 2) rather than one of them as a server fault."""

    @pytest.mark.parametrize(
        ("bad", "why"),
        [
            ("simrun_a1b2c3d4.json", "reserved for simulated-podcast run bookkeeping"),
            ("simrun_other-run_2.json", "reserved for simulated-podcast run bookkeeping"),
            ("episode.html", "must carry an audio extension"),
            ("notes.json", "must carry an audio extension"),
            ("episode", "must carry an audio extension"),
        ],
    )
    async def test_a_reserved_or_non_audio_name_is_refused(self, mocker, podcast_env, tmp_audio_path, bad, why):
        """`simrun_<id>.json` is another run's manifest: writing mp3 bytes over
        it stranded audio that run had already paid for (CWE-73). A non-audio
        extension parks mp3 bytes under a name some other consumer trusts."""
        from sanzaru.tools.podcast import generate_podcast

        synth = mocker.patch("sanzaru.tools.podcast.synthesize_speech", new_callable=mocker.AsyncMock)

        with pytest.raises(ValueError, match=why):
            await generate_podcast(_one_line_script(), filename=bad)

        synth.assert_not_called()
        assert not list(tmp_audio_path.iterdir())

    async def test_a_checkpoint_name_is_refused_before_any_synthesis(self, mocker, podcast_env, tmp_audio_path):
        """The copy of this check inside `write_audio_file` fires only after
        the whole episode has been rendered and billed — and the scripted path
        has no checkpoints to recover that spend from. The pre-flight copy in
        `generate_podcast` must refuse before a single TTS request goes out,
        and as a `ValueError`: it is the caller's argument being refused."""
        from sanzaru.tools.podcast import generate_podcast

        _plant_checkpoint(tmp_audio_path, "Show_a1b2c3d4_act1")
        synth = mocker.patch("sanzaru.tools.podcast.synthesize_speech", new_callable=mocker.AsyncMock)

        with pytest.raises(ValueError, match="refusing to overwrite"):
            await generate_podcast(_one_line_script(), filename="Show_a1b2c3d4_act1.mp3")

        synth.assert_not_called()
        assert (tmp_audio_path / "Show_a1b2c3d4_act1.mp3").read_bytes() == b"VICTIM-PAID-AUDIO"

    async def test_an_audio_extension_that_differs_from_the_format_is_still_allowed(self, mocker, podcast_env):
        """The extension rule is "an audio format", not "the configured one":
        a .wav name on an mp3 render stays the caller's call (warned, above)."""
        from sanzaru.tools.podcast import generate_podcast

        _openai_client(mocker)
        result = await generate_podcast(_one_line_script(), filename="episode.wav")
        assert result.output_file == "episode.wav"


# ==================== FAN-OUT HAS A FINITE DEFAULT ====================


def _tracking_openai_client(mocker):
    """An OpenAI TTS client that records how many requests are in flight at once."""
    import anyio

    peak = {"in_flight": 0, "peak": 0}

    async def create(**kwargs):
        peak["in_flight"] += 1
        peak["peak"] = max(peak["peak"], peak["in_flight"])
        await anyio.sleep(0)
        peak["in_flight"] -= 1
        response = mocker.MagicMock()
        response.content = b"OPENAI_MP3"
        return response

    client = mocker.MagicMock()
    client.audio.speech.create = mocker.AsyncMock(side_effect=create)
    patch_openai_chunks(mocker, client.audio.speech.create)
    return peak


def _many_segment_script(count: int) -> dict:
    return {
        "speakers": [{"name": "Alex", "voice": "ash"}],
        "segments": [{"speaker": "Alex", "text": f"Segment {i}."} for i in range(count)],
    }


@pytest.mark.integration
@pytest.mark.anyio
async def test_openai_fan_out_is_bounded_by_default(mocker, podcast_env, monkeypatch):
    """A provider reporting no cap of its own (OpenAI with
    SANZARU_OPENAI_MAX_CONCURRENCY=0) used to be read as "no limiter": every
    segment went out at once, and a 2,000 segment script was 2,000 concurrent
    sockets (CWE-770). `MAX_SEGMENTS` bounds the work; this is what bounds the
    concurrency."""
    from sanzaru.tools.podcast import DEFAULT_PODCAST_MAX_CONCURRENCY, generate_podcast

    monkeypatch.setenv("SANZARU_OPENAI_MAX_CONCURRENCY", "0")
    peak = _tracking_openai_client(mocker)

    await generate_podcast(_many_segment_script(DEFAULT_PODCAST_MAX_CONCURRENCY + 8))

    assert peak["peak"] == DEFAULT_PODCAST_MAX_CONCURRENCY


@pytest.mark.integration
@pytest.mark.anyio
async def test_the_provider_env_cap_still_wins_over_the_podcast_default(mocker, podcast_env, monkeypatch):
    from sanzaru.tools.podcast import generate_podcast

    monkeypatch.setenv("SANZARU_OPENAI_MAX_CONCURRENCY", "3")
    peak = _tracking_openai_client(mocker)

    await generate_podcast(_many_segment_script(12))

    assert peak["peak"] == 3


@pytest.mark.integration
@pytest.mark.anyio
async def test_config_max_concurrency_can_raise_the_podcast_default(mocker, podcast_env, monkeypatch):
    """The default is a default: a caller who wants more says so in the script."""
    from sanzaru.tools.podcast import DEFAULT_PODCAST_MAX_CONCURRENCY, generate_podcast

    monkeypatch.delenv("SANZARU_OPENAI_MAX_CONCURRENCY", raising=False)
    peak = _tracking_openai_client(mocker)
    script = _many_segment_script(DEFAULT_PODCAST_MAX_CONCURRENCY + 8)
    script["config"] = {"max_concurrency": DEFAULT_PODCAST_MAX_CONCURRENCY + 8}

    await generate_podcast(script)

    assert peak["peak"] == DEFAULT_PODCAST_MAX_CONCURRENCY + 8
