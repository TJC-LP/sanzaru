# SPDX-License-Identifier: MIT
"""What a Higgsfield video job will cost, before it is submitted.

`POST /estimate/<slug>` is free and answers in one of two shapes: a numeric
`{"type": "estimate", "usd", "credits", "discount"}`, or prose,
`{"type": "description", "pricing_description"}`. On 2026-12-23 every curated
model answered in prose, Kling included, which had been numeric in September.
The prose is regular, one rate per tier and the formula:

    Standard self-serve rates in USD per video second: 480p: $0.1177; 720p:
    $0.2647; ... Total price = selected rate × output duration in seconds.

so the price is read from it. The live rates come first because a table goes
stale silently: the September one priced Seedance at 1.7x what the same
response said it cost, and had no Kling rates at all, so `max_cost_usd`
refused every Kling job once the numbers stopped coming. `FALLBACK_RATES` is
used only when the estimate request fails or its wording is not recognised.

`described_rates` is deliberately strict. A price that is guessed low defeats
the cap, so an unfamiliar formula ("× input plus output duration", a per-token
rate) is not parsed, and a tier the request does not name is priced at the
dearest rate it could mean.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from typing_extensions import TypedDict

from .errors import CostCapExceededError, UnpricedVideoError
from .types import EstimateResponse

PRICES_CAPTURED = "2026-12-23"


@dataclass(frozen=True, slots=True)
class SecondRates:
    """USD per billed second: by resolution, or by soundtrack (Kling std/pro)."""

    by_resolution: Mapping[str, float] = field(default_factory=dict)
    by_sound: Mapping[str, float] = field(default_factory=dict)


_SEEDANCE = SecondRates(by_resolution={"480p": 0.1177, "720p": 0.2647, "1080p": 0.6518, "4k": 1.1052})
_SEEDANCE_VIDEO_INPUT = SecondRates(by_resolution={"480p": 0.1387, "720p": 0.3264, "1080p": 0.7858, "4k": 1.2309})

# Keyed by curated model id and operation. Text and image share a rate.
FALLBACK_RATES: dict[tuple[str, str], SecondRates] = {
    ("seedance-2.5", "text"): _SEEDANCE,
    ("seedance-2.5", "image"): _SEEDANCE,
    ("seedance-2.5", "edit"): _SEEDANCE_VIDEO_INPUT,
    ("seedance-2.5", "extend"): _SEEDANCE_VIDEO_INPUT,
    **{
        (model, operation): rates
        for model, rates in {
            "kling-3.0-std": SecondRates(by_sound={"off": 0.0714, "on": 0.1071}),
            "kling-3.0-pro": SecondRates(by_sound={"off": 0.0962, "on": 0.1443}),
            "kling-3.0-4k": SecondRates(by_resolution={"4k": 0.3151}),
            "kling-3.0-turbo": SecondRates(by_resolution={"720p": 0.0839, "1080p": 0.1049}),
        }.items()
        for operation in ("text", "image")
    },
}

# Output frame sizes by (resolution, aspect ratio), for `prepare_reference_image`.
# The 16:9 row is confirmed; the others are the usual equal-area buckets.
DIMENSIONS: dict[tuple[str, str], tuple[int, int]] = {
    ("480p", "16:9"): (854, 480),
    ("480p", "4:3"): (736, 544),
    ("480p", "1:1"): (640, 640),
    ("480p", "3:4"): (544, 736),
    ("480p", "9:16"): (480, 854),
    ("480p", "21:9"): (960, 416),
    ("720p", "16:9"): (1280, 720),
    ("720p", "4:3"): (1112, 834),
    ("720p", "1:1"): (960, 960),
    ("720p", "3:4"): (834, 1112),
    ("720p", "9:16"): (720, 1280),
    ("720p", "21:9"): (1470, 630),
    ("1080p", "16:9"): (1920, 1080),
    ("1080p", "9:16"): (1080, 1920),
}

_PER_SECOND = re.compile(r"USD per (?:video second|second of output video)\b", re.IGNORECASE)
# The three durations a rate is multiplied by: what a text/image job renders,
# what an extend adds, and (edit) the source clip rounded up.
_FORMULA = re.compile(
    r"Total price = selected rate × (?:output duration|requested extension duration|that duration) in seconds",
    re.IGNORECASE,
)
_RESOLUTION_RATE = re.compile(r"\b(\d{3,4}p|\dK): \$(\d+(?:\.\d+)?)", re.IGNORECASE)
_SOUND_RATE = re.compile(r"\(sound=(on|off)\): \$(\d+(?:\.\d+)?)", re.IGNORECASE)
_ANY_RATE = re.compile(r"\$\d")


def described_rates(description: str | None) -> SecondRates | None:
    """The per-second rates in an estimate's prose, or None when it is not the known form.

    Every dollar figure in the text has to be accounted for: one that is not
    (a surcharge, a minimum, a tier worded differently) means the text says
    something this does not understand.
    """
    if not description or not _PER_SECOND.search(description) or not _FORMULA.search(description):
        return None
    by_resolution = {label.lower(): float(usd) for label, usd in _RESOLUTION_RATE.findall(description)}
    by_sound = {label.lower(): float(usd) for label, usd in _SOUND_RATE.findall(description)}
    if bool(by_resolution) == bool(by_sound):  # neither, or a mix whose combination is not stated
        return None
    if len(_ANY_RATE.findall(description)) != len(by_resolution) + len(by_sound):
        return None
    if min([*by_resolution.values(), *by_sound.values()]) <= 0:
        return None
    return SecondRates(by_resolution=by_resolution, by_sound=by_sound)


def _whole_number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def billed_seconds(
    operation: str,
    arguments: Mapping[str, object],
    *,
    default_duration: int | None = None,
    input_video_seconds: float | None = None,
) -> float | None:
    """Seconds the rate is multiplied by, or None when they cannot be known.

    An edit bills its source's length, rounded up; an extend bills only the
    seconds it adds. An explicit multi-shot job bills the sum of its shots.
    """
    if operation == "edit":
        if input_video_seconds is None or input_video_seconds <= 0:
            return None
        return float(math.ceil(input_video_seconds))
    duration = _whole_number(arguments.get("duration", default_duration))
    shots = arguments.get("multi_prompt")
    if shots:
        if not isinstance(shots, list):
            return None
        lengths = [_whole_number(shot.get("duration")) if isinstance(shot, Mapping) else None for shot in shots]
        known = [length for length in lengths if length is not None]
        if len(known) != len(lengths):
            return None
        return float(max(sum(known), duration or 0))
    return float(duration) if duration is not None else None


def rate_for(rates: SecondRates, arguments: Mapping[str, object], default_resolution: str | None = None) -> float:
    """The rate this request selects; the dearest one when it does not say."""
    if rates.by_sound:
        return rates.by_sound.get(str(arguments.get("sound")), max(rates.by_sound.values()))
    wanted = str(arguments.get("resolution") or default_resolution).lower()
    return rates.by_resolution.get(wanted, max(rates.by_resolution.values()))


class VideoCost(TypedDict):
    """What a job is expected to cost, and how sanzaru knows."""

    usd: float | None
    credits: float | None
    basis: Literal["api", "api_rate", "local_table", "unpriced", "unavailable"]
    """`api`: a figure from the API. `api_rate`: the API's per-second rate times the
    billed seconds. `local_table`: the same from sanzaru's fallback rates."""
    usd_after_discount: float | None
    pricing_description: str | None
    note: str | None


def _to_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def resolve_cost(
    remote: EstimateResponse | None,
    *,
    fallback: SecondRates | None = None,
    seconds: float | None = None,
    arguments: Mapping[str, object] | None = None,
    default_resolution: str | None = None,
    estimate_failed: bool = False,
) -> VideoCost:
    """One `VideoCost` from the API's estimate: its figure, else its rates, else the fallback rates."""
    if remote is not None and remote.get("type") == "estimate":
        discount = remote.get("discount")
        return VideoCost(
            usd=_to_float(remote.get("usd")),
            credits=_to_float(remote.get("credits")),
            basis="api",
            usd_after_discount=_to_float(discount.get("usd")) if discount else None,
            pricing_description=None,
            note=None,
        )
    description = remote.get("pricing_description") if remote is not None else None
    live = described_rates(description)
    rates = live or fallback
    if rates is not None and seconds is not None:
        rate = rate_for(rates, arguments or {}, default_resolution)
        source = "Higgsfield's published rate" if live else f"sanzaru's fallback rate (captured {PRICES_CAPTURED})"
        return VideoCost(
            usd=round(rate * seconds, 4),
            credits=None,
            basis="api_rate" if live else "local_table",
            usd_after_discount=None,
            pricing_description=description,
            note=f"{source}: ${rate:g}/s × {seconds:g} s, before any account discount",
        )
    if estimate_failed:
        return VideoCost(
            usd=None,
            credits=None,
            basis="unavailable",
            usd_after_discount=None,
            pricing_description=None,
            note="the estimate request failed",
        )
    return VideoCost(
        usd=None,
        credits=None,
        basis="unpriced",
        usd_after_discount=None,
        pricing_description=description,
        note="the billed duration is unknown" if rates is not None else "no price is available for this model",
    )


def cap_amount(cost: VideoCost) -> float | None:
    """The figure a cap is checked against: the larger of list and discounted price.

    Whether the API's `usd` is before or after the account discount is not yet
    settled, so the conservative reading is used.
    """
    values = [v for v in (cost["usd"], cost["usd_after_discount"]) if v is not None]
    return max(values) if values else None


def enforce_cap(cost: VideoCost, max_cost_usd: float | None, model: str) -> None:
    """Refuse a job over `max_cost_usd`, or one no price exists for while a cap is set."""
    if max_cost_usd is None:
        return
    amount = cap_amount(cost)
    if amount is None:
        raise UnpricedVideoError(
            f"max_cost_usd={max_cost_usd} cannot be enforced for {model}: {cost['note'] or 'no price available'}. "
            "Pass an explicit duration if you left it out (an edit is priced from its source clip's length), "
            "drop the cap, or choose another model. Nothing was submitted.",
            estimate_usd=None,
            limit_usd=max_cost_usd,
            basis=cost["basis"],
            model=model,
        )
    if amount > max_cost_usd:
        raise CostCapExceededError(
            f"estimated ${amount:.2f} for {model} is over max_cost_usd=${max_cost_usd:.2f} "
            f"(basis: {cost['basis']}). Lower the resolution or duration, or raise the cap. Nothing was submitted.",
            estimate_usd=amount,
            limit_usd=max_cost_usd,
            basis=cost["basis"],
            model=model,
        )
