# SPDX-License-Identifier: MIT
"""The mainline (text) models sanzaru lets a caller pick, kept import-light.

`create_image` drives the Responses API image_generation tool through a
mainline model: the image model renders, this one reads the prompt, calls the
tool and revises the prompt. Its tokens bill on top of the image, but an image
turn is a few hundred tokens, so even the flagship adds cents — the choice is
exposed so a caller can trade cost for judgement rather than to save money.

Lives outside config.py because the CLI shows these as `--model` choices at
import time, and `sanzaru --help` must not pay for the openai import that
config.py carries (enforced by the startup-weight test).

Verified against the account's model list on 2026-12-09; all four current
models support the Responses API and its image_generation tool per OpenAI's
model pages (1.05M context, 128K max output).
"""

from typing import Literal

MainlineModel = Literal[
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
    # Legacy (#113): still accepted so existing calls keep validating, no longer advertised.
    "gpt-6-astra",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
]
"""Current, list price per 1M tokens in/out (2026-12-09):

- gpt-6.2-astra: flagship, OpenAI's recommended starting point ($8/$40).
- gpt-6.2-sol: professional work ($2/$10).
- gpt-6.1-terra: balanced ($1/$5).
- gpt-6-luna: cost-optimised ($0.10/$0.50).

gpt-6.2-astra and gpt-6.2-sol reject `reasoning.effort: "none"`; sanzaru sets no
reasoning effort, so nothing here sends it.

Legacy, each the previous generation of the tier above it and pricier than its
replacement: gpt-6-astra ($10/$50), gpt-5.6-sol ($5/$30), gpt-5.6-terra
($2/$12), gpt-5.6-luna ($0.20/$1.20). None has a shutdown date yet; they stay in
the type so a caller pinned to one keeps working, and can be dropped once
OpenAI schedules them."""

MAINLINE_MODELS: tuple[MainlineModel, ...] = ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")
"""The models sanzaru advertises, flagship first."""

LEGACY_MAINLINE_MODELS: tuple[MainlineModel, ...] = ("gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna")
"""Accepted for compatibility, never advertised."""

ACCEPTED_MAINLINE_MODELS: tuple[MainlineModel, ...] = MAINLINE_MODELS + LEGACY_MAINLINE_MODELS
"""Everything validation lets through: the CLI's `--model` choices."""

DEFAULT_MAINLINE_MODEL: MainlineModel = "gpt-6.2-astra"
