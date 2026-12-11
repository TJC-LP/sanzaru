"""image_models: the per-model capability table the image tools consult."""

import pytest

from sanzaru.image_models import (
    GPT_IMAGE_2_5_MODELS,
    capabilities_for,
    check_background,
    check_quality,
    honors_input_fidelity,
)


@pytest.mark.unit
class TestCapabilitiesLookup:
    @pytest.mark.parametrize(
        ("model", "family"),
        [
            ("gpt-image-2.5-sunburst", "gpt-image-2.5"),
            ("gpt-image-2.5-flare", "gpt-image-2.5"),
            ("gpt-image-2.5-sunburst-2026-09-08", "gpt-image-2.5"),
            ("gpt-image-2", "gpt-image-2"),
            ("gpt-image-2-2026-04-21", "gpt-image-2"),
        ],
    )
    def test_snapshots_resolve_to_their_family(self, model, family):
        caps = capabilities_for(model)
        assert caps is not None
        assert caps.family == family

    def test_gpt_image_2_5_is_not_mistaken_for_gpt_image_2(self):
        """Longest prefix wins: "gpt-image-2" is a prefix of "gpt-image-2.5-flare"."""
        assert capabilities_for("gpt-image-2.5-flare").family == "gpt-image-2.5"

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-image-9-nova",
            # Shut down by OpenAI (2026-05-12 .. 2026-12-01): no row any more, so a
            # call naming one reaches the API and gets its rejection verbatim.
            "dall-e-3",
            "dall-e-2",
            "gpt-image-1",
            "gpt-image-1.5",
            "gpt-image-1-mini",
            "chatgpt-image-latest",
        ],
    )
    def test_unknown_models_get_no_client_side_rules(self, model):
        assert capabilities_for(model) is None
        check_background(model, "transparent")
        check_quality(model, "max")
        assert honors_input_fidelity(model) is True

    def test_both_2_5_variants_share_one_capability_row(self):
        rows = {capabilities_for(m) for m in GPT_IMAGE_2_5_MODELS}
        assert len(rows) == 1
        (caps,) = rows
        assert caps.transparent_background and caps.arbitrary_resolutions
        assert caps.input_fidelity is False  # the API 400s on it, whatever the SDK docstring says
        assert {"xhigh", "max"} <= caps.qualities


@pytest.mark.unit
class TestBackgroundRule:
    @pytest.mark.parametrize("model", ["gpt-image-2", "gpt-image-2-2026-04-21"])
    def test_gpt_image_2_rejects_transparent(self, model):
        with pytest.raises(ValueError, match="gpt-image-2 does not support transparent"):
            check_background(model, "transparent")

    @pytest.mark.parametrize("model", ["gpt-image-2.6-flare", "gpt-image-2.5-flare", "gpt-image-2.5-sunburst"])
    def test_transparent_capable_models_pass(self, model):
        check_background(model, "transparent")

    def test_the_error_names_a_model_that_can_do_it(self):
        with pytest.raises(ValueError, match=r"e\.g\. gpt-image-2\.6-flare"):
            check_background("gpt-image-2", "transparent")

    def test_the_error_does_not_recommend_a_shut_down_model(self):
        with pytest.raises(ValueError) as excinfo:
            check_background("gpt-image-2", "transparent")
        assert "gpt-image-1" not in str(excinfo.value)

    @pytest.mark.parametrize("background", ["auto", "opaque", None])
    def test_non_transparent_backgrounds_never_raise(self, background):
        check_background("gpt-image-2", background)


@pytest.mark.unit
class TestQualityRule:
    @pytest.mark.parametrize("quality", ["xhigh", "max"])
    def test_extended_levels_are_2_5_only(self, quality):
        check_quality("gpt-image-2.5-flare", quality)
        check_quality("gpt-image-2.5-sunburst-2026-09-08", quality)
        with pytest.raises(ValueError, match=f"gpt-image-2 does not support quality={quality!r}"):
            check_quality("gpt-image-2", quality)

    @pytest.mark.parametrize("quality", ["auto", "low", "medium", "high", None])
    def test_base_levels_pass_everywhere(self, quality):
        for model in ("gpt-image-2.6-flare", "gpt-image-2.5-flare", "gpt-image-2"):
            check_quality(model, quality)

    def test_the_error_lists_the_accepted_values(self):
        with pytest.raises(ValueError, match="accepted: auto, high, low, medium"):
            check_quality("gpt-image-2", "max")


@pytest.mark.unit
class TestInputFidelityRule:
    @pytest.mark.parametrize(
        "model", ["gpt-image-2", "gpt-image-2-2026-04-21", "gpt-image-2.5-sunburst", "gpt-image-2.5-flare-2026-09-08"]
    )
    def test_gpt_image_2_and_2_5_strip_it(self, model):
        assert honors_input_fidelity(model) is False

    def test_no_known_model_honours_it(self):
        """The models that honoured input_fidelity (gpt-image-1, 1.5) are shut down."""
        from sanzaru.image_models import _CAPABILITIES

        assert not any(caps.input_fidelity for caps in _CAPABILITIES.values())


class TestGptImage26:
    """gpt-image-2.6 Flare and Sunburst, measured against the live API on 2026-11-28.

    Before they had a row, the longest-prefix lookup matched "gpt-image-2" and
    refused transparent backgrounds and xhigh/max for both.
    """

    MODELS = ("gpt-image-2.6-flare", "gpt-image-2.6-sunburst")

    @pytest.mark.parametrize("model", MODELS)
    def test_resolves_to_its_own_family(self, model):
        caps = capabilities_for(model)
        assert caps is not None and caps.family == "gpt-image-2.6"

    @pytest.mark.parametrize("model", MODELS)
    def test_accepts_transparent_backgrounds(self, model):
        check_background(model, "transparent")

    @pytest.mark.parametrize("model", MODELS)
    @pytest.mark.parametrize("quality", ["xhigh", "max"])
    def test_accepts_extended_quality(self, model, quality):
        check_quality(model, quality)

    @pytest.mark.parametrize("model", MODELS)
    def test_strips_input_fidelity(self, model):
        assert honors_input_fidelity(model) is False

    @pytest.mark.parametrize("model", MODELS)
    def test_accepts_arbitrary_resolutions(self, model):
        caps = capabilities_for(model)
        assert caps is not None and caps.arbitrary_resolutions
