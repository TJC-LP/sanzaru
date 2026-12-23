"""Pricing from the estimate endpoint's prose, and the fallback behind it.

The descriptions are verbatim from the API on 2026-12-23, when every curated
model answered in prose: a Kling job with any cap was refused as unpriced, and
Seedance was estimated from a stale table at 1.7x the rate in the same response.
"""

import pytest

from sanzaru.higgsfield.errors import CostCapExceededError, UnpricedVideoError
from sanzaru.higgsfield.pricing import (
    FALLBACK_RATES,
    billed_seconds,
    cap_amount,
    described_rates,
    enforce_cap,
    rate_for,
    resolve_cost,
)
from sanzaru.video_models import VIDEO_MODELS

pytestmark = pytest.mark.unit

SEEDANCE = (
    "Standard self-serve rates in USD per video second: 480p: $0.1177; 720p: $0.2647; 1080p: $0.6518, 4K: $1.1052. "
    "Total price = selected rate × output duration in seconds."
)
SEEDANCE_EDIT = (
    "Standard self-serve rates in USD per video second: 480p: $0.1387; 720p: $0.3264; 1080p: $0.7858, 4K: $1.2309. "
    "The edited video duration is determined from the primary input video and rounded up to a whole second. "
    "Total price = selected rate × that duration in seconds; input duration is not added again."
)
SEEDANCE_EXTEND = (
    "Standard self-serve rates in USD per video second: 480p: $0.1387; 720p: $0.3264; 1080p: $0.7858, 4K: $1.2309. "
    "Total price = selected rate × requested extension duration in seconds. "
    "The duration of the existing input video is not added to the billed duration."
)
KLING_STD = (
    "Standard self-serve rates in USD per second of output video at 720p: audio off (sound=off): $0.0714; "
    "audio on (sound=on): $0.1071. Total price = selected rate × output duration in seconds. "
    "For explicit multi-shot requests, output duration is the sum of the shot durations. "
    "Applicable customer discounts are reflected in the pricing API."
)
KLING_PRO = KLING_STD.replace("720p", "1080p").replace("0.0714", "0.0962").replace("0.1071", "0.1443")
KLING_4K = (
    "Standard self-serve rates in USD per video second: 4K: $0.3151. "
    "Total price = selected rate × output duration in seconds. "
    "For explicit multi-shot requests, output duration is the sum of the shot durations."
)
KLING_TURBO = (
    "Standard self-serve rates in USD per video second: 720p: $0.0839; 1080p: $0.1049. "
    "Total price = selected rate × output duration in seconds."
)


class TestDescribedRates:
    @pytest.mark.parametrize(
        ("model", "operation", "text"),
        [
            ("seedance-2.5", "text", SEEDANCE),
            ("seedance-2.5", "edit", SEEDANCE_EDIT),
            ("seedance-2.5", "extend", SEEDANCE_EXTEND),
            ("kling-3.0-std", "text", KLING_STD),
            ("kling-3.0-pro", "image", KLING_PRO),
            ("kling-3.0-4k", "text", KLING_4K),
            ("kling-3.0-turbo", "image", KLING_TURBO),
        ],
    )
    def test_live_wording_is_read_and_matches_the_fallback(self, model, operation, text):
        assert described_rates(text) == FALLBACK_RATES[model, operation]

    @pytest.mark.parametrize(
        "text",
        [
            None,
            "",
            "roughly $0.46 per second at 720p",
            # The formula in force until late 2026: the source was billed as well.
            SEEDANCE.replace("output duration", "input plus output duration"),
            SEEDANCE.replace("per video second", "per 1,000 video tokens"),
            # A dollar figure nothing accounts for.
            SEEDANCE + " A minimum charge of $1.50 applies.",
            SEEDANCE.replace("$0.1177", "$0.0"),
            KLING_STD.replace("$0.0714", "TBD").replace("$0.1071", "TBD"),
        ],
    )
    def test_anything_unfamiliar_is_not_guessed_at(self, text):
        assert described_rates(text) is None


def test_every_curated_operation_has_a_fallback():
    for spec in VIDEO_MODELS.values():
        for operation in spec.operations:
            assert (spec.id, operation) in FALLBACK_RATES


class TestRateFor:
    def test_sound_selects_the_rate_and_unset_means_the_dearer(self):
        rates = FALLBACK_RATES["kling-3.0-std", "text"]
        assert rate_for(rates, {"sound": "off"}) == 0.0714
        assert rate_for(rates, {"sound": "on"}) == rate_for(rates, {}) == 0.1071

    def test_resolution_selects_the_rate(self):
        rates = FALLBACK_RATES["seedance-2.5", "text"]
        assert rate_for(rates, {"resolution": "480p"}, "720p") == 0.1177
        assert rate_for(rates, {}, "720p") == 0.2647

    def test_an_unstated_resolution_is_priced_at_the_dearest(self):
        assert rate_for(FALLBACK_RATES["kling-3.0-turbo", "text"], {}, None) == 0.1049


class TestBilledSeconds:
    def test_an_edit_bills_its_source_rounded_up(self):
        assert billed_seconds("edit", {}, input_video_seconds=4.04) == 5

    @pytest.mark.parametrize("seconds", [None, 0.0])
    def test_an_edit_of_unknown_length_is_not_guessed(self, seconds):
        assert billed_seconds("edit", {}, default_duration=5, input_video_seconds=seconds) is None

    def test_an_extend_bills_only_what_it_adds(self):
        assert billed_seconds("extend", {"duration": 7}, input_video_seconds=30.0) == 7

    def test_the_default_duration_applies_when_none_is_sent(self):
        assert billed_seconds("text", {}, default_duration=5) == 5
        assert billed_seconds("text", {}) is None

    def test_a_multi_shot_job_bills_the_sum_of_its_shots(self):
        shots = [{"prompt": "a", "duration": 4}, {"prompt": "b", "duration": 6}]
        assert billed_seconds("text", {"multi_prompt": shots}, default_duration=5) == 10

    @pytest.mark.parametrize("shots", ["a", [{"prompt": "a"}], ["a"]])
    def test_shots_of_unknown_length_are_not_guessed(self, shots):
        assert billed_seconds("text", {"multi_prompt": shots}, default_duration=5) is None


class TestResolveCost:
    def test_api_estimate(self):
        cost = resolve_cost(
            {
                "type": "estimate",
                "usd": "0.347",
                "credits": "5.544",
                "discount": {"percentage": "45", "credits": "4.5", "usd": "0.284"},
            }
        )
        assert cost["basis"] == "api"
        assert cost["usd"] == pytest.approx(0.347) and cost["credits"] == pytest.approx(5.544)
        assert cost["usd_after_discount"] == pytest.approx(0.284)
        assert cap_amount(cost) == pytest.approx(0.347)

    def test_the_live_rate_outranks_the_fallback(self):
        dearer = SEEDANCE.replace("0.1177", "0.5")
        cost = resolve_cost(
            {"type": "description", "pricing_description": dearer},
            fallback=FALLBACK_RATES["seedance-2.5", "text"],
            seconds=4,
            arguments={"resolution": "480p"},
        )
        assert cost["basis"] == "api_rate" and cost["usd"] == pytest.approx(2.0)
        assert cost["pricing_description"] == dearer

    def test_unfamiliar_prose_uses_the_fallback(self):
        cost = resolve_cost(
            {"type": "description", "pricing_description": "ask sales"},
            fallback=FALLBACK_RATES["seedance-2.5", "text"],
            seconds=4,
            arguments={"resolution": "480p"},
        )
        assert cost["basis"] == "local_table" and cost["usd"] == pytest.approx(0.4708)

    def test_nothing_to_price_from(self):
        cost = resolve_cost({"type": "description", "pricing_description": "ask sales"}, seconds=5)
        assert cost["basis"] == "unpriced" and cost["usd"] is None

    def test_a_rate_without_a_duration_is_unpriced(self):
        cost = resolve_cost({"type": "description", "pricing_description": SEEDANCE_EDIT})
        assert cost["basis"] == "unpriced" and "duration" in (cost["note"] or "")

    def test_estimate_failed(self):
        assert resolve_cost(None, seconds=5, estimate_failed=True)["basis"] == "unavailable"

    def test_estimate_failed_but_a_fallback_exists(self):
        cost = resolve_cost(
            None, fallback=FALLBACK_RATES["kling-3.0-4k", "text"], seconds=5, arguments={}, estimate_failed=True
        )
        assert cost["basis"] == "local_table" and cost["usd"] == pytest.approx(1.5755)


class TestCap:
    def _cost(self, usd, after=None):
        return resolve_cost(
            {
                "type": "estimate",
                "usd": str(usd),
                "credits": "1",
                "discount": {"percentage": "1", "credits": "1", "usd": str(after)} if after is not None else None,
            }
        )

    def test_no_cap_never_refuses(self):
        enforce_cap(resolve_cost(None), None, "m")

    def test_under_cap(self):
        enforce_cap(self._cost(0.5), 1.0, "m")

    def test_over_cap(self):
        with pytest.raises(CostCapExceededError, match="Nothing was submitted") as info:
            enforce_cap(self._cost(2.0), 1.0, "m")
        assert info.value.estimate_usd == pytest.approx(2.0)
        assert info.value.limit_usd == 1.0

    def test_cap_uses_the_larger_figure(self):
        with pytest.raises(CostCapExceededError):
            enforce_cap(self._cost(0.9, after=1.2), 1.0, "m")

    def test_unpriced_with_cap_refuses(self):
        with pytest.raises(UnpricedVideoError, match="cannot be enforced"):
            enforce_cap(resolve_cost({"type": "description", "pricing_description": "x"}), 5.0, "m")

    def test_unpriced_is_a_cap_error(self):
        assert issubclass(UnpricedVideoError, CostCapExceededError)
        assert issubclass(CostCapExceededError, ValueError)
