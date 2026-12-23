"""Tests for the TTS provider layer (registry, validation, chunk orchestration).

The ElevenLabs provider only ever touches `client.text_to_speech.convert(**kwargs)`
and iterates the result, so `FakeElevenLabsClient` needs no SDK import — these
tests run without the [elevenlabs] extra installed.
"""

import pathlib
import re

import pytest

from sanzaru.audio.providers import (
    SpeechRequest,
    get_provider,
    synthesize_speech,
)
from sanzaru.exceptions import TTSAPIError

pytestmark = pytest.mark.audio


def elevenlabs_request(**overrides) -> SpeechRequest:
    defaults = {"text": "hello", "voice": "voice_abc", "model": "eleven_multilingual_v2"}
    return SpeechRequest(**{**defaults, **overrides})


# ---------- registry ----------


@pytest.mark.unit
class TestRegistry:
    def test_default_provider_is_openai(self):
        assert get_provider(None).name == "openai"

    def test_named_providers(self):
        assert get_provider("openai").name == "openai"
        assert get_provider("elevenlabs").name == "elevenlabs"

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="unknown TTS provider"):
            get_provider("azure")


# ---------- model / voice resolution ----------


@pytest.mark.unit
class TestResolution:
    def test_openai_defaults(self):
        provider = get_provider("openai")
        assert provider.resolve_model(None) == "gpt-realtime-2.1-mini"
        assert provider.resolve_voice(None) == "alloy"

    @pytest.mark.parametrize(
        "model", ["gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15", "tts-1", "tts-1-hd", "tts-1-hd-1106"]
    )
    def test_retired_speech_models_map_to_the_realtime_default(self, model, caplog):
        # Shut down on 2027-01-06 (#112). Saved configs name them, so they map
        # with a warning instead of failing.
        assert get_provider("openai").resolve_model(model) == "gpt-realtime-2.1-mini"
        assert "shuts down on 2027-01-06" in caplog.text

    def test_realtime_models_pass_through(self):
        provider = get_provider("openai")
        assert provider.resolve_model("gpt-realtime-2.1") == "gpt-realtime-2.1"
        # Not an allowlist: a newer Realtime model must not need a release.
        assert provider.resolve_model("gpt-realtime-3") == "gpt-realtime-3"

    @pytest.mark.parametrize(("retired", "nearest"), [("onyx", "cedar"), ("nova", "marin"), ("fable", "ballad")])
    def test_voices_realtime_refuses_map_to_the_nearest_one(self, retired, nearest, caplog):
        # The API answers "Invalid value: 'onyx'" for these, so passing them
        # through would fail every saved script that names one.
        assert get_provider("openai").resolve_voice(retired) == nearest
        assert "not served by the OpenAI Realtime API" in caplog.text

    def test_realtime_voices_pass_through_unchanged(self, caplog):
        for voice in ("alloy", "marin", "cedar", "verse"):
            assert get_provider("openai").resolve_voice(voice) == voice
        assert caplog.text == ""

    def test_elevenlabs_defaults_to_v4(self):
        assert get_provider("elevenlabs").resolve_model(None) == "eleven_v4"

    def test_elevenlabs_rejects_openai_model(self):
        with pytest.raises(ValueError, match="not an ElevenLabs model"):
            get_provider("elevenlabs").resolve_model("tts-1")

    def test_elevenlabs_requires_a_voice_id(self):
        with pytest.raises(ValueError, match="requires an explicit voice id"):
            get_provider("elevenlabs").resolve_voice(None)

    def test_elevenlabs_strips_voice_id(self):
        assert get_provider("elevenlabs").resolve_voice("  abc  ") == "abc"

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("eleven_v3", 3000),
            ("eleven_multilingual_v2", 10000),
            ("eleven_flash_v2_5", 40000),
            ("eleven_turbo_v2_5", 40000),
        ],
    )
    def test_elevenlabs_chunk_limits_are_per_model(self, model, expected):
        assert get_provider("elevenlabs").max_chunk_chars(model) == expected

    def test_openai_chunk_limit(self):
        assert get_provider("openai").max_chunk_chars("gpt-realtime-2.1-mini") == 4000

    def test_openai_caps_realtime_sessions_by_default(self, monkeypatch):
        # One Realtime session per chunk: heavier than an HTTP request, so the
        # provider bounds itself; 8 in flight ran 288 sessions without a refusal.
        monkeypatch.delenv("SANZARU_OPENAI_MAX_CONCURRENCY", raising=False)
        assert get_provider("openai").max_concurrency("gpt-realtime-2.1-mini") == 8
        monkeypatch.setenv("SANZARU_OPENAI_MAX_CONCURRENCY", "0")
        assert get_provider("openai").max_concurrency("gpt-realtime-2.1-mini") == 0

    def test_elevenlabs_concurrency_default_and_env_override(self, monkeypatch):
        provider = get_provider("elevenlabs")
        # 2 is the Free-tier cap for non-Flash models; 3 returns HTTP 429 there.
        assert provider.max_concurrency("eleven_v3") == 2
        assert provider.max_concurrency("eleven_flash_v2_5") == 4
        monkeypatch.setenv("SANZARU_ELEVENLABS_MAX_CONCURRENCY", "7")
        assert provider.max_concurrency("eleven_v3") == 7

    def test_malformed_concurrency_env_falls_back(self, monkeypatch):
        monkeypatch.setenv("SANZARU_ELEVENLABS_MAX_CONCURRENCY", "lots")
        assert get_provider("elevenlabs").max_concurrency("eleven_v3") == 2

    def test_env_example_does_not_suggest_a_429(self):
        """The docs used to recommend 3, which this PR verified returns HTTP 429."""
        from sanzaru.audio.constants import ELEVENLABS_DEFAULT_CONCURRENCY

        env_example = pathlib.Path(__file__).resolve().parents[2] / ".env.example"
        suggested = re.findall(
            r"^#?\s*SANZARU_ELEVENLABS_MAX_CONCURRENCY=(\d+)", env_example.read_text(), flags=re.MULTILINE
        )

        assert suggested, "expected .env.example to document SANZARU_ELEVENLABS_MAX_CONCURRENCY"
        assert all(int(value) <= min(ELEVENLABS_DEFAULT_CONCURRENCY.values()) for value in suggested)


# ---------- validation ----------


@pytest.mark.unit
class TestOpenAIValidation:
    @pytest.mark.parametrize("speed", [0.25, 1.0, 1.5])
    def test_speed_in_range(self, speed):
        get_provider("openai").validate(
            SpeechRequest(text="t", voice="alloy", model="gpt-realtime-2.1-mini", speed=speed)
        )

    @pytest.mark.parametrize("speed", [0.1, 2.0, 5.0])
    def test_speed_out_of_range(self, speed):
        # 2.0 was legal on the speech endpoint; Realtime post-processing stops
        # at 1.5, and a refusal beats a silently slower render.
        with pytest.raises(ValueError, match="between 0.25 and 1.5"):
            get_provider("openai").validate(
                SpeechRequest(text="t", voice="alloy", model="gpt-realtime-2.1-mini", speed=speed)
            )

    def test_voice_settings_rejected(self):
        with pytest.raises(ValueError, match="ElevenLabs-only"):
            get_provider("openai").validate(
                SpeechRequest(text="t", voice="alloy", model="tts-1", voice_settings={"stability": 0.5})
            )

    def test_unknown_voice_warns_but_passes(self, caplog):
        # OpenAI adds voices between our releases; a hard allowlist would break.
        get_provider("openai").validate(SpeechRequest(text="t", voice="brand_new", model="tts-1"))
        assert "not a known OpenAI voice" in caplog.text


@pytest.mark.unit
class TestElevenLabsValidation:
    @pytest.mark.parametrize("speed", [0.7, 1.0, 1.2])
    def test_speed_in_range(self, speed):
        get_provider("elevenlabs").validate(elevenlabs_request(speed=speed))

    @pytest.mark.parametrize("speed", [0.5, 1.5])
    def test_speed_out_of_range(self, speed):
        with pytest.raises(ValueError, match="between 0.7 and 1.2"):
            get_provider("elevenlabs").validate(elevenlabs_request(speed=speed))

    def test_openai_speed_range_does_not_carry_over(self):
        # Out of range here (OpenAI takes up to 1.5); silently rescaling it
        # would make the same number mean two different things.
        with pytest.raises(ValueError, match="does not carry over"):
            get_provider("elevenlabs").validate(elevenlabs_request(speed=2.0))

    # The API answers 200 and renders at normal pace on these, so a refusal is
    # the only signal a caller gets that their speed did nothing.
    @pytest.mark.parametrize("model", ["eleven_v4", "eleven_v4_turbo", "eleven_v3"])
    def test_speed_ignoring_models_reject_any_speed_change(self, model):
        with pytest.raises(ValueError, match=f"{model} ignores speed"):
            get_provider("elevenlabs").validate(elevenlabs_request(model=model, speed=1.1))

    @pytest.mark.parametrize("model", ["eleven_v4", "eleven_v4_turbo", "eleven_v3"])
    def test_speed_ignoring_models_accept_neutral_speed(self, model):
        get_provider("elevenlabs").validate(elevenlabs_request(model=model, speed=1.0))

    def test_voice_settings_speed_takes_precedence(self):
        # request.speed is legal, voice_settings["speed"] is not — the latter wins.
        with pytest.raises(ValueError, match="between 0.7 and 1.2"):
            get_provider("elevenlabs").validate(elevenlabs_request(speed=1.0, voice_settings={"speed": 1.9}))

    def test_unknown_voice_settings_key(self):
        with pytest.raises(ValueError, match="unknown key 'warmth'"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice_settings={"warmth": 0.5}))

    @pytest.mark.parametrize("value", ["high", True, None])
    def test_non_numeric_voice_setting_is_a_value_error(self, value):
        # Not the TypeError the bare range comparison used to raise: the CLI maps
        # that to internal/exit 1 instead of usage/exit 2.
        with pytest.raises(ValueError, match="voice_settings\\['stability'\\] must be a number"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice_settings={"stability": value}))

    def test_bool_speed_is_rejected(self):
        # float(True) == 1.0, which sits happily inside 0.7-1.2.
        with pytest.raises(ValueError, match="voice_settings\\['speed'\\] must be a number"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice_settings={"speed": True}))

    def test_non_bool_speaker_boost_is_rejected(self):
        with pytest.raises(ValueError, match="voice_settings\\['use_speaker_boost'\\] must be a boolean"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice_settings={"use_speaker_boost": "yes"}))

    @pytest.mark.parametrize("key", ["stability", "similarity_boost", "style"])
    def test_voice_settings_ranges(self, key):
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice_settings={key: 1.5}))

    def test_cross_provider_model_rejected(self):
        with pytest.raises(ValueError, match="not an ElevenLabs model"):
            get_provider("elevenlabs").validate(elevenlabs_request(model="gpt-4o-mini-tts"))

    def test_instructions_warns_but_does_not_raise(self, caplog):
        # Speaker.instructions is a required field, so mixed-provider scripts
        # always carry one — this must never be fatal.
        get_provider("elevenlabs").validate(elevenlabs_request(instructions="Sound excited"))
        assert "OpenAI-only" in caplog.text


@pytest.mark.unit
class TestElevenLabsVoiceIdIsAPathSegment:
    """The voice id lands in f"v1/text-to-speech/{voice_id}" unencoded — the SDK
    string-concatenates it onto the base URL, and httpx collapses the dot
    segments when it builds the request — so a traversing voice retargets an
    authenticated POST that carries the operator's xi-api-key."""

    @pytest.mark.parametrize(
        "voice",
        [
            "../../v1/voices/VICTIM/settings/edit?",  # the reported exploit
            "../../v1/user?",
            "..",
            "abc/def",
            "abc\\def",
            "abc?optimize_streaming_latency=4",
            "abc#frag",
            "%2e%2e%2fabc",  # pre-encoded traversal: nothing legitimate carries '%'
            "voice abc",
            "a" * 65,
        ],
    )
    def test_resolve_voice_rejects_anything_that_could_move_the_url(self, voice):
        with pytest.raises(ValueError, match="not a valid ElevenLabs voice id"):
            get_provider("elevenlabs").resolve_voice(voice)

    @pytest.mark.parametrize("voice", ["21m00Tcm4TlvDq8ikWAM", "voice_abc", "voice-abc", "  21m00Tcm4TlvDq8ikWAM  "])
    def test_real_voice_ids_survive(self, voice):
        assert get_provider("elevenlabs").resolve_voice(voice) == voice.strip()

    def test_validate_is_the_backstop_for_a_hand_built_request(self):
        # resolve_voice is the one chokepoint every caller uses, but validate()
        # is the last thing to run before the URL exists.
        with pytest.raises(ValueError, match="not a valid ElevenLabs voice id"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice="../../v1/user?"))

    def test_validate_names_stray_whitespace_rather_than_calling_a_good_id_bad(self):
        # resolve_voice strips; a padded voice in a hand-built request skipped it.
        # The diagnostic must say so instead of "not a valid voice id".
        with pytest.raises(ValueError, match="surrounding whitespace"):
            get_provider("elevenlabs").validate(elevenlabs_request(voice="  21m00Tcm4TlvDq8ikWAM  "))


# ---------- synthesis ----------


@pytest.mark.integration
@pytest.mark.anyio
class TestElevenLabsSynthesis:
    async def test_accumulates_stream_chunks(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client(chunks=(b"AB", b"CD", b"EF"))
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        audio = await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request())

        assert audio == b"ABCDEF"

    async def test_requests_mp3_and_passes_voice_settings(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client()
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        await get_provider("elevenlabs").synthesize_chunk(
            elevenlabs_request(voice_settings={"stability": 0.4, "similarity_boost": 0.9})
        )

        call = client.text_to_speech.calls[0]
        assert call["voice_id"] == "voice_abc"
        assert call["model_id"] == "eleven_multilingual_v2"
        # mp3 keeps the podcast stitcher's AudioSegment.from_mp3 contract valid.
        assert call["output_format"] == "mp3_44100_128"
        assert call["voice_settings"].stability == 0.4
        assert call["voice_settings"].similarity_boost == 0.9

    async def test_no_voice_settings_when_nothing_to_override(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client()
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request())

        # The sentinel, not None — None would serialize as an explicit null.
        assert client.text_to_speech.calls[0]["voice_settings"] is ...

    async def test_speed_maps_into_voice_settings(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client()
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request(speed=1.15))

        assert client.text_to_speech.calls[0]["voice_settings"].speed == 1.15

    async def test_empty_response_raises(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client(chunks=())
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        with pytest.raises(TTSAPIError, match="no audio"):
            await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request())

    async def test_rate_limit_retries_then_wraps(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client(error=fake_elevenlabs.ApiError(429))
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)
        sleep = mocker.patch("sanzaru.audio.providers.elevenlabs_provider.anyio.sleep", mocker.AsyncMock())

        with pytest.raises(TTSAPIError, match="429"):
            await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request())

        assert len(client.text_to_speech.calls) == 4  # _MAX_ATTEMPTS
        assert sleep.await_count == 3

    async def test_hostile_voice_never_reaches_the_client(self, mocker, fake_elevenlabs):
        """No request may be built at all — the fake records every convert()."""
        client = fake_elevenlabs.Client()
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        with pytest.raises(ValueError, match="not a valid ElevenLabs voice id"):
            await synthesize_speech(get_provider("elevenlabs"), elevenlabs_request(voice="../../v1/user?"))

        assert client.text_to_speech.calls == []

    async def test_client_error_is_not_retried(self, mocker, fake_elevenlabs):
        client = fake_elevenlabs.Client(error=fake_elevenlabs.ApiError(401))
        mocker.patch("sanzaru.audio.providers.elevenlabs_provider.get_elevenlabs_client", return_value=client)

        with pytest.raises(TTSAPIError, match="ELEVENLABS_API_KEY"):
            await get_provider("elevenlabs").synthesize_chunk(elevenlabs_request())

        assert len(client.text_to_speech.calls) == 1


# ---------- chunk orchestration ----------


class StubProvider:
    """Minimal TTSProvider that echoes each chunk's text, for ordering tests."""

    name = "openai"

    def __init__(self, chunk_chars: int = 20):
        self.chunk_chars = chunk_chars
        self.seen: list[str] = []

    def resolve_model(self, model):
        return model or "stub"

    def resolve_voice(self, voice):
        return voice or "stub"

    def max_chunk_chars(self, model):
        return self.chunk_chars

    def max_concurrency(self, model):
        return 0

    def validate(self, request):
        return None

    async def synthesize_chunk(self, request):
        self.seen.append(request.text)
        return request.text.encode()


@pytest.mark.integration
@pytest.mark.anyio
class TestSynthesizeSpeech:
    async def test_single_chunk_skips_concatenation(self, mocker):
        concat = mocker.patch("sanzaru.audio.processor.AudioProcessor.concatenate_audio_segments")
        provider = StubProvider(chunk_chars=100)

        rendered = await synthesize_speech(provider, SpeechRequest(text="short text", voice="v", model="m"))

        assert rendered.audio == b"short text"
        concat.assert_not_called()
        assert rendered.usage.characters == len("short text")
        assert rendered.usage.requests == 1
        assert (rendered.usage.provider, rendered.usage.model) == (provider.name, "m")

    async def test_multi_chunk_preserves_order(self, mocker):
        # Concatenate by joining so the assertion reflects chunk order, not
        # completion order (chunks are rendered concurrently).
        async def fake_concat(audio_chunks, format="mp3"):
            return b"|".join(audio_chunks)

        mocker.patch(
            "sanzaru.audio.processor.AudioProcessor.concatenate_audio_segments",
            side_effect=fake_concat,
        )
        provider = StubProvider(chunk_chars=12)
        text = "Alpha one. Beta two. Gamma three. Delta four."

        rendered = await synthesize_speech(provider, SpeechRequest(text=text, voice="v", model="m"))
        audio = rendered.audio

        parts = audio.decode().split("|")
        assert len(parts) > 1
        assert "".join(parts).replace(" ", "") == text.replace(" ", "")

    async def test_validation_runs_before_any_request(self):
        provider = StubProvider()
        provider.validate = lambda request: (_ for _ in ()).throw(ValueError("nope"))

        with pytest.raises(ValueError, match="nope"):
            await synthesize_speech(provider, SpeechRequest(text="hi", voice="v", model="m"))

        assert provider.seen == []
