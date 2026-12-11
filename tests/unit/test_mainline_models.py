# SPDX-License-Identifier: MIT
"""The mainline models `create_image` accepts, and which of them it advertises (#113)."""

import json
from typing import get_args

import pytest
from click.testing import CliRunner

from sanzaru.cli import cli
from sanzaru.mainline_models import (
    ACCEPTED_MAINLINE_MODELS,
    DEFAULT_MAINLINE_MODEL,
    LEGACY_MAINLINE_MODELS,
    MAINLINE_MODELS,
    MainlineModel,
)


@pytest.mark.unit
def test_the_type_accepts_exactly_the_current_and_legacy_models():
    """The MCP tool validates against the Literal; the CLI against the tuple. They must agree."""
    assert get_args(MainlineModel) == ACCEPTED_MAINLINE_MODELS


@pytest.mark.unit
def test_the_default_is_the_current_flagship():
    assert DEFAULT_MAINLINE_MODEL == "gpt-6.2-astra"
    assert MAINLINE_MODELS[0] == DEFAULT_MAINLINE_MODEL


@pytest.mark.unit
def test_legacy_models_are_still_accepted_but_not_advertised():
    """Dropping an id from the Literal turns a working pinned call into a validation error."""
    assert set(LEGACY_MAINLINE_MODELS) == {"gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}
    assert not set(LEGACY_MAINLINE_MODELS) & set(MAINLINE_MODELS)


@pytest.mark.integration
def test_cli_accepts_a_legacy_model(mocker):
    create = mocker.patch(
        "sanzaru.tools.image.create_image",
        mocker.AsyncMock(return_value={"id": "resp_x", "status": "queued", "created_at": 1.0}),
    )

    result = CliRunner().invoke(cli, ["image", "create", "a crane", "--model", "gpt-5.6-terra"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["ok"] is True
    assert create.call_args.kwargs["model"] == "gpt-5.6-terra"


@pytest.mark.integration
def test_cli_help_lists_only_the_current_models():
    result = CliRunner().invoke(cli, ["image", "create", "--help"])

    assert result.exit_code == 0
    help_text = " ".join(result.output.split())  # click wraps long help lines
    for model in MAINLINE_MODELS:
        assert model in help_text
    for model in LEGACY_MAINLINE_MODELS:
        assert model not in help_text
