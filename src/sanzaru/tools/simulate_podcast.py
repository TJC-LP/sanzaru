# SPDX-License-Identifier: MIT
"""Simulated podcasts: N realtime agents actually converse.

`generate_podcast` speaks a script you wrote. This records a conversation that
did not exist until the models had it. Each host is a `gpt-realtime` session
with a persona; the producer gives one of them the floor, then plays that audio
into every other host's ears, so they respond to delivery and timing rather than
to a transcript. See `audio/realtime/` for the machinery.

Three structural decisions worth knowing before reading the code:

**Acts, not one long session.** The Realtime API closes a WebSocket at 60
minutes, so a long episode cannot be one session at any price. Chunking into
acts also keeps per-session context flat — a 30-minute episode costs ~192k input
tokens across 6 acts versus ~992k as one — and lets acts record in parallel,
which is what makes a blocking tool viable: ~1.1 minutes of wall clock for 30
minutes of audio.

**Acts are recorded blind to each other.** An act cannot hear another act. All
coherence comes from the rundown — `prior_context` (what came before),
`upcoming` (what later acts own, so this one stays out of it), and `handoff`
(where to leave the conversation). That is a real constraint, and the QC judge
exists to catch the place it fails: two acts covering the same ground.

**Every act is checkpointed the moment it finishes.** Realtime is the most
expensive thing sanzaru does, so a crash, a timeout, or a cost abort must never
throw away audio that was already paid for. `resume` re-reads the checkpoints and
records only what is missing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import pathlib
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import anyio
from aioresult import ResultCapture  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, model_validator

from ..audio.realtime import (
    ActBrief,
    ActResult,
    ActSummary,
    CostBudget,
    HostSpec,
    RealtimeUsage,
    Rundown,
    RundownRequest,
    SimulationSettings,
    Turn,
    TurnAudio,
    plan_rundown,
    run_act,
)
from ..audio.realtime.mixdown import (
    MixedBlock,
    TimelineItem,
    decode_to_pcm,
    encode_pcm,
    pcm_to_segment,
    render_stem,
    slice_pcm_by_durations,
)
from ..audio.realtime.pricing import price_env_name, prices_for, project_usage, usage_cost
from ..audio.realtime.producer import DEFAULT_REALTIME_MODEL, DEFAULT_TURN_SECONDS, DEFAULT_TURN_TOKENS
from ..audio.realtime.qc import DEFAULT_JUDGE_MODEL, DEFAULT_TRANSCRIBE_MODEL, QCReport, run_qc
from ..audio.realtime.rundown import DEFAULT_PLANNER_MODEL, assign_rundown_voices
from ..audio.realtime.types import (
    MAX_ACT_SECONDS,
    MAX_ACTS,
    MAX_EPISODE_MINUTES,
    MAX_TURN_TOKENS,
    Bitrate,
    Filename,
    LiveMode,
    RunId,
    extension_cap,
)
from ..config import logger
from ..exceptions import CostCeilingError
from ..infrastructure import FileSystemRepository
from ..storage import StorageBackend, get_default_storage, get_storage
from ..utils import reject_reserved_name
from .podcast import _safe_title, _stitch_audio

DEFAULT_MAX_SESSIONS = 6
"""Concurrent Realtime sessions allowed across all acts. Each act opens one per
host, so this caps parallelism at `sessions // hosts` acts. Deliberately
conservative: the account-level ceiling is not published, and exceeding it fails
a session mid-act. Raise with SANZARU_REALTIME_MAX_SESSIONS once you know yours."""

DEFAULT_ACT_GAP_MS = 700
"""A beat between acts. Turns inside an act are butted together — the models pace
themselves, and inserting silence between their turns makes it sound scripted."""


# ---------- request / result ----------


class SimulationBrief(BaseModel):
    """Everything one simulated episode needs.

    Two ways in: hand over a full `rundown` (from `sanzaru podcast rundown`, then
    edited), or give a `premise` and let pre-production plan the acts.
    """

    premise: str = Field(default="", max_length=20_000)
    rundown: Rundown | None = None
    title: str | None = Field(default=None, max_length=200)
    style: str | None = None
    hosts: list[HostSpec] = Field(default_factory=list, max_length=8)
    acts: int = Field(default=4, ge=1, le=MAX_ACTS)
    target_minutes: float = Field(default=12.0, gt=0, le=MAX_EPISODE_MINUTES)

    model: str = DEFAULT_REALTIME_MODEL
    planner_model: str = DEFAULT_PLANNER_MODEL
    turn_seconds: float = Field(default=DEFAULT_TURN_SECONDS, ge=2.0, le=120.0)
    turn_tokens: int = Field(default=DEFAULT_TURN_TOKENS, ge=0, le=MAX_TURN_TOKENS)
    """0 → derived from `turn_seconds`; see `producer.turn_token_cap`."""
    turn_timeout_s: float = Field(default=0.0, ge=0, le=3600.0)
    """Wall clock a single turn may take before the act is declared stalled.
    0 → SANZARU_REALTIME_TURN_TIMEOUT, else derived from `turn_seconds`."""
    live_mode: LiveMode = "duplex"
    """gpt-live hosts only. `duplex`: every host hears every other host
    continuously and they take turns themselves, steered by silent producer
    notes; the act is a live mix. `cued`: one host at a time is cued by the
    producer (the Realtime loop). A table mixing Realtime and Live hosts is
    always cued. Ignored for Realtime models."""

    max_concurrent_sessions: int = Field(default=0, ge=0, le=64)
    """0 → SANZARU_REALTIME_MAX_SESSIONS, else DEFAULT_MAX_SESSIONS."""
    max_cost_usd: float | None = Field(default=None, gt=0)

    run_id: RunId | None = None
    """Name this run instead of taking a minted id, so `resume` is predictable.

    The minted id is printed on stderr only, which strands paid audio for a
    caller that reads stdout. Recording under an id that already has a run is
    refused rather than overwriting its manifest and checkpoints — resume it, or
    pick another id. Planning (`dry_run`) against an existing id is always fine."""
    resume: bool = False
    stems: bool = False
    dry_run: bool = False

    qc: bool = True
    qc_retry: bool = False
    transcribe_model: str = DEFAULT_TRANSCRIBE_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL

    output_format: Literal["mp3", "wav"] = "mp3"
    output_bitrate: Bitrate = "192k"
    filename: Filename | None = None
    act_gap_ms: int = Field(default=DEFAULT_ACT_GAP_MS, ge=0, le=60_000)
    intro_silence_ms: int = Field(default=0, ge=0, le=60_000)
    outro_silence_ms: int = Field(default=0, ge=0, le=60_000)
    normalize_loudness: bool = False
    """Off by default, unlike scripted podcasts. Peak-normalizing each act
    separately can *introduce* level jumps between acts recorded by the same
    models at consistent levels."""

    @model_validator(mode="after")
    def _check_filename_is_not_bookkeeping(self) -> SimulationBrief:
        """An episode may not be named after run state, its own included.

        `Filename` only forbids separators, so `simrun_<other id>.json` and
        another run's checkpoint name both passed — and the final write is an
        unconditional truncate (CWE-73).
        """
        if self.filename is not None:
            reject_reserved_name(self.filename)
        return self

    @model_validator(mode="after")
    def _check_there_is_something_to_record(self) -> SimulationBrief:
        """Reject a brief with no episode in it before anything else happens."""
        if not (self.premise.strip() or self.rundown is not None or self.resume):
            raise ValueError("nothing to record: give a premise, a rundown, or resume=true with a run_id")
        if self.resume and not self.run_id and self.rundown is None:
            raise ValueError("resume=true needs a run_id (or a rundown to record from scratch)")
        return self

    @model_validator(mode="after")
    def _check_the_acts_can_hold_the_episode(self) -> SimulationBrief:
        """Same guard `RundownRequest` carries, applied before the planner runs.

        `acts` and `target_minutes` only feed pre-production, so this is moot
        once a rundown exists — but when one does not, the quotient becomes each
        act's `target_seconds`, and letting an impossible pair through means
        paying for a planner call whose result cannot be constructed.

        Skipped on resume for the same reason, plus one that bites: the manifest
        stores this brief with its rundown stripped, and pydantic revalidates
        the nested model on write. Without the resume escape, a perfectly legal
        `rundown` + `target_minutes=200` brief passes here and then dies with a
        raw ValidationError at manifest-write time, after pre-production.
        """
        if self.rundown is not None or self.resume:
            return self
        seconds_each = self.target_minutes * 60.0 / self.acts
        if seconds_each > MAX_ACT_SECONDS:
            raise ValueError(
                f"{self.acts} act(s) over {self.target_minutes:.0f} minutes is {seconds_each:.0f}s per act, "
                f"above the {MAX_ACT_SECONDS:.0f}s ceiling a single realtime session can hold - "
                f"raise acts to at least {math.ceil(self.target_minutes * 60.0 / MAX_ACT_SECONDS)} "
                f"or lower target_minutes"
            )
        return self

    @model_validator(mode="after")
    def _note_unpriced_models(self) -> SimulationBrief:
        """Note an unpriceable model. Only ever a note — see `check_ceiling_is_enforceable`.

        A refusal cannot live in a validator. `RunManifest.brief` *is* a
        `SimulationBrief`, so `RunManifest.model_validate_json` re-runs every
        validator here just to read a manifest off disk. Raising made
        `--resume <id>` unrecoverable the moment a price fell out of the table:
        the parse failed before any caller override could apply, so not even
        dropping `--max-cost` helped, and finished acts that were already paid
        for became unreachable. Deserializing a record is not the moment to
        decide whether a run may proceed.
        """
        billable = {self.model} | {host.model for host in (self.rundown.hosts if self.rundown else []) if host.model}
        unpriced = sorted(model for model in billable if prices_for(model) is None)
        if unpriced:
            logger.info(
                "No price known for %s; spend will be reported as unknown (set %s)",
                ", ".join(repr(m) for m in unpriced),
                _price_env_names(unpriced),
            )
        return self

    @model_validator(mode="after")
    def _check_explicit_session_cap_can_fit_an_act(self) -> SimulationBrief:
        """An act is indivisible: it needs one session per host, all at once.

        Only checked when the cap is set explicitly. The default is resolved
        against SANZARU_REALTIME_MAX_SESSIONS at run time, and a schema
        validator that second-guessed the environment would reject episodes
        that are perfectly runnable.
        """
        if self.rundown is None or self.max_concurrent_sessions <= 0:
            return self
        hosts = len(self.rundown.hosts)
        if hosts > self.max_concurrent_sessions:
            raise ValueError(
                f"max_concurrent_sessions={self.max_concurrent_sessions} cannot fit one act: "
                f"{hosts} hosts need {hosts} sessions at once"
            )
        return self


class CostReport(BaseModel):
    """What the run cost, or is projected to cost."""

    usd: float | None = None
    """What the run actually charged, as the budget counted it turn by turn.
    None when nothing could be priced at all — see audio/realtime/pricing.py.
    It can exceed what `usage` implies: a take discarded by `--qc-retry` was
    still billed."""
    usage: RealtimeUsage = Field(default_factory=RealtimeUsage)
    """Tokens behind the audio that shipped. A breakdown, not the bill."""
    limit_usd: float | None = None
    unpriced_models: list[str] = Field(default_factory=list)
    estimated: bool = False


class SimulatedPodcastResult(BaseModel):
    """Result from simulate_podcast."""

    run_id: str
    title: str
    output_file: str = ""
    duration_seconds: float = 0.0
    turn_count: int = 0
    hosts: list[str] = Field(default_factory=list)
    acts: list[ActSummary] = Field(default_factory=list)
    cost: CostReport = Field(default_factory=CostReport)
    transcript: str = ""
    stems: dict[str, str] = Field(default_factory=dict)
    checkpoints: list[str] = Field(default_factory=list)
    preserved_takes: list[str] = Field(default_factory=list)
    """Takes `qc_retry` replaced, parked under `_takeN` names and left on disk.

    A retry is not automatically the better take — QC verdicts disagree
    run-to-run — so these are here to be chosen from. They are outside what
    `resume` reads, so the run still holds exactly one truth."""
    qc: QCReport | None = None
    rundown: Rundown | None = None
    dry_run: bool = False
    resume_command: str = ""
    """How to pick this run back up if it was interrupted."""


# ---------- checkpoints ----------


RUN_SECRET_ENV = "SANZARU_RUN_SECRET"


def _run_secret() -> bytes | None:
    """Key for authenticating this installation's own bookkeeping, if configured.

    Opt-in, and worth understanding before switching it on. Run bookkeeping is
    read back purely by name out of a flat, shared directory, so on a deployment
    where anything else can write there — a shared Unity Catalog volume, a
    multi-user media dir — the resume path will believe whatever it finds. With
    a secret set, a manifest or checkpoint that this installation did not write
    is refused rather than replayed.

    Setting it later invalidates in-flight runs: existing files carry no
    signature and will no longer verify. That is the intended direction (an
    unsigned file is exactly what an outsider can produce), but it means the
    switch is for between runs, not during one.
    """
    secret = os.environ.get(RUN_SECRET_ENV, "").strip()
    return secret.encode() if secret else None


def _sign(payload: str) -> str | None:
    secret = _run_secret()
    return hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest() if secret else None


def _signature_ok(payload: str, signature: str | None) -> bool:
    """Whether `signature` authenticates `payload` under the configured secret.

    True when no secret is configured — the signature is the opt-in layer. The
    run binding (`run_id`, and for a checkpoint the digest of its mp3) is a
    separate check that the readers apply whenever the record carries it,
    secret or not.
    """
    expected = _sign(payload)
    if expected is None:
        return True
    if signature is None:
        return False
    # Bytes, not str: `compare_digest` raises TypeError for a non-ASCII str, and
    # a sidecar with a garbage `sig` is exactly the input this must *reject*
    # rather than escape on with an opaque internal error.
    return hmac.compare_digest(expected.encode(), signature.encode())


SIGNATURE_VERSION = 2
"""Which fields a signature covers, and in what shape.

Bump when the signed tuple changes meaning; a record carrying another version
cannot be verified by this code and is refused under a secret. Adding a field
to any of the models below does *not* need a bump — that is the point.

v2 added `live_seconds` to the usage tuple: it is the one counter a Live-model
checkpoint's cost rests on, so leaving it unsigned would have let an edited
sidecar replay a `gpt-live` act into the ceiling for free."""

_SIGNED_USAGE_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "input_text_tokens",
    "input_audio_tokens",
    "cached_text_tokens",
    "cached_audio_tokens",
    "output_text_tokens",
    "output_audio_tokens",
    "live_seconds",
)
"""The counters `usage_cost` multiplies — spelled out rather than taken from
`RealtimeUsage.model_fields`, so a counter added later is not silently pulled
into signatures that existing files never covered."""

_SIGNED_BRIEF_FIELDS: tuple[str, ...] = (
    "model",
    "planner_model",
    "max_cost_usd",
    "filename",
    "output_format",
    "output_bitrate",
    "stems",
    "qc",
    "qc_retry",
    "transcribe_model",
    "judge_model",
    "turn_seconds",
    "turn_tokens",
    "turn_timeout_s",
    # Added while signature v2 was still unreleased, so no bump: it changes what
    # gets recorded (a live mix vs cued turns), which is the signing criterion.
    "live_mode",
    "max_concurrent_sessions",
    "act_gap_ms",
    "intro_silence_ms",
    "outro_silence_ms",
    "normalize_loudness",
)
"""What a resume restores from the manifest and acts on: the ceiling, the
models, the output name, and every knob that changes what gets recorded or
billed. All scalars, so the canonical JSON of the tuple is stable."""


class _SignedRecord(BaseModel):
    """Base for on-disk bookkeeping that resume trusts.

    What gets signed is an *explicit tuple* of the fields that decide what a
    resume does — never the whole model dump. Signing `model_dump_json()` meant
    that any field with a default added by a later version changed the bytes an
    older file hashed to, so the first upgrade after enabling the secret made
    every in-flight manifest unresumable ("not signed by this installation")
    and re-billed every signed act as corrupt. That is the same "strand paid
    acts on version skew" failure the pricing refusal was moved out of a
    validator to avoid. With a fixed tuple, adding a field leaves existing
    signatures valid; changing which fields matter bumps `SIGNATURE_VERSION`.

    `sig` defaults to None so a file written before signing was enabled still
    parses — it just fails verification once a secret exists.
    """

    _record_kind: ClassVar[str] = "record"
    """Bound into the payload so a checkpoint's signature can never be presented
    as a manifest's, or vice versa."""

    sig: str | None = None
    sig_version: int = SIGNATURE_VERSION

    def signed_fields(self) -> list[object]:
        """The tuple the signature covers, as JSON-serializable values."""
        raise NotImplementedError

    def signed_payload(self) -> str:
        """Canonical JSON of the version, the record kind and the signed tuple."""
        return json.dumps([self.sig_version, self._record_kind, *self.signed_fields()], separators=(",", ":"))

    def verify(self) -> bool:
        if self.sig_version != SIGNATURE_VERSION:
            # Signed under a tuple this code cannot rebuild. Without a secret
            # nothing is verified anyway; with one, refuse rather than guess.
            return _run_secret() is None
        return _signature_ok(self.signed_payload(), self.sig)


def _signed_json(record: _SignedRecord) -> str:
    """Serialize a bookkeeping record with its signature attached."""
    return record.model_copy(update={"sig": _sign(record.signed_payload())}).model_dump_json(indent=2)


class ActCheckpoint(_SignedRecord):
    """Sidecar written next to each act's audio.

    Holds everything the audio cannot: what was said, how long each turn ran, and
    what it cost. Without it a resumed run reports zero usage, has no transcript,
    and cannot rebuild per-speaker stems.

    `run_id` and `audio_sha256` bind the pair to its run and to each other, and
    `_load_checkpoint` checks both whenever they are present — with or without
    a secret. That is what catches the cheap attack, which needs no forgery at
    all: record a run of your own, then copy its (perfectly genuine) checkpoint
    pair over a victim's act names. The copied sidecar says which run it belongs
    to and which mp3 it describes, so it is refused on its own word.

    The signature is the layer for *edited* files, which is why the two fields
    are inside the signed tuple too: the threat model for `SANZARU_RUN_SECRET`
    is a shared installation, where the attacker can have this very code mint
    them a validly-signed checkpoint carrying any `usage` they like. A
    signature that bound neither the run nor the audio would verify wherever it
    was dropped.
    """

    _record_kind: ClassVar[str] = "act"

    act_id: str
    title: str
    stop_reason: str
    usage: RealtimeUsage
    turns: list[Turn]
    run_id: str = ""
    """Which run this act belongs to. Empty only on a checkpoint written before
    this field existed, which is the one case the binding is skipped."""
    audio_sha256: str = ""
    """Digest of the act's mp3, so the pair is checked together."""
    usage_by_model: dict[str, RealtimeUsage] = Field(default_factory=dict)
    """`usage` split by the model each slice was billed to, so a resume can
    replay the act's spend at each model's own price (a mixed Realtime/Live
    table has token-billed and duration-billed slices that no single model
    prices). Empty on a checkpoint written before the field existed; such an
    act replays at the dearest billable model, erring closed. Signed, for the
    same reason `usage` is: it is exactly what the restored ceiling counts."""
    mode: str = "turns"
    """`turns`: the mp3 is the turns concatenated and slices back into them by
    duration. `duplex`: the mp3 is a live mix of overlapping hosts; the turns
    describe it but cannot be cut from it, so the per-host streams are
    checkpointed as their own files (`stems`) and the mix is carried whole."""
    collision_seconds: float = 0.0
    stems: dict[str, str] = Field(default_factory=dict)
    """Duplex only: host id → checkpointed stem file beside the mix. Empty on a
    duplex checkpoint written before stems were kept; such an act resumes with
    its mix but cannot render stems, and `_write_stems` refuses to overwrite a
    stem file the first run exported with the silence that would result."""
    stem_sha256: dict[str, str] = Field(default_factory=dict)
    """host id → digest of that stem file, checked on load like `audio_sha256`
    and inside the signature, so a swapped stem is caught rather than mixed
    into somebody's episode."""

    def signed_fields(self) -> list[object]:
        return [
            self.run_id,
            self.act_id,
            self.audio_sha256,
            self.stop_reason,
            self.mode,
            [[host, self.stems[host], self.stem_sha256.get(host, "")] for host in sorted(self.stems)],
            [getattr(self.usage, name) for name in _SIGNED_USAGE_FIELDS],
            [
                [model, [getattr(usage, name) for name in _SIGNED_USAGE_FIELDS]]
                for model, usage in sorted(self.usage_by_model.items())
            ],
            # What the transcript and the stem slicing are rebuilt from.
            # `seconds` as fixed-point text: a float's repr is stable, but a
            # string cannot drift between serializers at all.
            [[turn.speaker_id, turn.text, f"{turn.seconds:.3f}", turn.truncated] for turn in self.turns],
        ]


class RunManifest(_SignedRecord):
    """One file, named by run id alone, that makes `resume` self-sufficient.

    Which also makes it the run's configuration: on resume every field the
    caller did not pass is restored from here, including `max_cost_usd`, the
    models, and the output filename. A manifest that this installation did not
    write is therefore attacker-supplied configuration for somebody else's
    invocation (CWE-15), which is what `run_id` binding and the optional
    signature above defend.
    """

    _record_kind: ClassVar[str] = "manifest"

    run_id: str
    slug: str
    created: float
    rundown: Rundown
    brief: SimulationBrief

    def signed_fields(self) -> list[object]:
        rundown = self.rundown
        return [
            self.run_id,
            self.slug,
            [getattr(self.brief, name) for name in _SIGNED_BRIEF_FIELDS],
            rundown.title,
            [[host.id, host.name, host.voice, host.model, host.persona] for host in rundown.hosts],
            # The billing shape of the episode (how long, how many turns, on
            # which model via the hosts above) plus what the hosts are told to
            # say. Derived context (`prior_context`, `upcoming`) is left out:
            # it is recomputed on resume anyway.
            [
                [
                    act.id,
                    act.title,
                    act.topic,
                    act.talking_points,
                    act.target_seconds,
                    act.max_turns,
                    act.direction,
                    sorted(act.turn_notes.items()),
                    act.closing_note,
                    act.speaking_order,
                ]
                for act in rundown.acts
            ],
        ]


def checkpoint_storage() -> StorageBackend:
    """Where the run manifest and act checkpoints live — never the ``-o`` target.

    ``-o ./out/ep1.mp3`` repoints the entire "audio" path type at ``./out`` for
    that one invocation, but the resume hint the CLI prints (and the ``resume``
    field in the ceiling envelope) carries no ``-o``. Writing the bookkeeping
    under the override would put it somewhere ``simulate --resume <id>`` never
    looks, on exactly the runs that need to be resumed. It also keeps 2N+1
    intermediate files out of the user's output directory.

    Deliverables — the episode and the stems — still follow ``-o``; only what is
    addressed by run id alone is pinned here.
    """
    from ..config import is_path_configured
    from ..storage.local import LocalStorageBackend

    default = get_default_storage()
    if isinstance(default, LocalStorageBackend) and not is_path_configured("audio"):
        # No media dir at all: there is nowhere more durable than wherever this
        # run is already writing, so keep the checkpoints beside the episode
        # rather than failing a recording that would otherwise succeed. Say so —
        # resume then only works from the same working directory.
        active = get_storage()
        if active is not default:
            logger.warning(
                "No media directory configured (set SANZARU_MEDIA_PATH or AUDIO_PATH), so this run's "
                "checkpoints go to the output directory - resume will need the same -o"
            )
        return active
    return default


def _price_env_names(models: Iterable[str]) -> str:
    return ", ".join(price_env_name(m) for m in models)


def _billable_models(brief: SimulationBrief, rundown: Rundown | None) -> set[str]:
    """Every model a run can bill a turn to: the episode's, plus per-host overrides."""
    hosts = rundown.hosts if rundown is not None else brief.hosts
    return {brief.model} | {host.model for host in hosts if host.model}


def _unpriced(models: Iterable[str]) -> list[str]:
    return sorted(model for model in models if prices_for(model) is None)


def check_ceiling_is_enforceable(brief: SimulationBrief, rundown: Rundown | None = None) -> None:
    """Refuse a spend ceiling over a model whose spend cannot be counted.

    Every model the run can *bill*, not just the episode-level one:
    `HostSpec.model` is a free-text per-host override inside the caller-supplied
    rundown and `run_act` resolves each agent as `host.model or settings.model`,
    so checking only `brief.model` left the override as a silent way to put every
    turn on a model `usage_cost()` returns None for — at which point `charge()`
    counted nothing and `max_cost_usd` was off (CWE-636).

    Called here rather than from a pydantic validator because the same class is
    what a run manifest stores: validating on construction meant a missing price
    made an existing run's manifest unparseable, i.e. unresumable. This runs once
    the effective brief and rundown are both known, still before any session
    opens. `charge()` keeps its own copy of the rule, which is what covers a
    resume — `model_copy(update=...)` does not re-run validators.

    Called twice when the rundown has to be planned first: once with only the
    brief (`rundown=None` — the episode model and any hosts the caller named),
    so a premise-only run is refused *before* the planner call is billed, and
    again once the planned rundown's per-host models are known.

    Not applied to a dry run. A dry run spends nothing, so there is nothing for
    a ceiling to enforce, and its projection is the cheapest way to *find out*
    that a model cannot be priced — `project_run` reports the unpriced models
    and leaves the dollar figure empty instead.
    """
    if brief.max_cost_usd is None or brief.dry_run:
        return
    unpriced = _unpriced(_billable_models(brief, rundown))
    if not unpriced:
        return
    # A resume restores the ceiling from the manifest and the CLI has no flag
    # for "no ceiling", so "drop max_cost_usd" is advice a resume cannot follow.
    remedy = (
        f"Set {_price_env_names(unpriced)} to their rates"
        if brief.resume
        else f"Set {_price_env_names(unpriced)} to their rates, or drop max_cost_usd to run uncapped"
    )
    raise ValueError(
        f"max_cost_usd={brief.max_cost_usd:.2f} cannot be enforced: no price is known for "
        f"{', '.join(repr(m) for m in unpriced)}, so their spend would not be counted at all. "
        f"{remedy}. A dry run still projects the episode and lists the unpriced models."
    )


def _refuse_stem_names_that_collide(rundown: Rundown) -> None:
    """A stem and an act checkpoint of the same run must not share a name.

    Stems are `<slug>_<run>_stem_<host>.<fmt>` and checkpoints
    `<slug>_<run>_<act>.mp3`, so an act literally named `stem_<host id>` puts
    the two on one name. The stem write would then meet the checkpoint guard
    and be refused — after the whole episode had been recorded and paid for.
    Checked up front instead, where it costs nothing.
    """
    clashes = sorted({f"stem_{host.id}" for host in rundown.hosts} & {act.id for act in rundown.acts})
    if clashes:
        raise ValueError(
            f"act id(s) {', '.join(repr(c) for c in clashes)} collide with the per-host stem names this run "
            "would write; rename the act(s) or record without stems"
        )


def _manifest_name(run_id: str) -> str:
    return f"simrun_{run_id}.json"


def _act_audio_name(slug: str, run_id: str, act_id: str) -> str:
    return f"{slug}_{run_id}_{act_id}.mp3"


def _act_meta_name(slug: str, run_id: str, act_id: str) -> str:
    return f"{slug}_{run_id}_{act_id}.json"


def _act_stem_name(slug: str, run_id: str, act_id: str, host_id: str) -> str:
    """A duplex act's per-host stream, checkpointed beside its mix."""
    return f"{slug}_{run_id}_{act_id}_stem_{host_id}.mp3"


_MAX_PRESERVED_TAKES = 50
"""Sanity bound on the `_takeN` scan; a real run retries an act once or twice."""


def _take_name(checkpoint_name: str, take: int) -> str:
    """`foo.mp3`, 2 -> `foo_take2.mp3`; an extensionless name keeps its shape.

    `Identifier` permits an act id ending in `_take1`, which would make that
    act's live checkpoint indistinguishable from another act's preserved take.
    Exotic enough to note rather than guard against, but it is the one input
    that breaks the "`_takeN` names are never read by resume" promise.
    """
    stem, dot, ext = checkpoint_name.rpartition(".")
    if not dot:
        return f"{checkpoint_name}_take{take}"
    return f"{stem}_take{take}.{ext}"


async def _next_take_number(storage: StorageBackend, *checkpoint_names: str) -> int | None:
    """The first take number NONE of `checkpoint_names` has been parked under.

    None when the scan runs past `_MAX_PRESERVED_TAKES` — see below.

    A fixed `_take1` would be correct for the single retry one invocation can
    run, and wrong the moment a resumed run retries the same act again: the
    second backup would overwrite the first take — the one a caller keeps
    precisely because QC verdicts disagree run-to-run — and the storage layer
    has no delete, so it would not be recoverable.

    Scanning every name in the pair rather than just the audio is what keeps the
    pairing honest from both sides: a `_take1.json` whose `.mp3` is gone (hand
    pruned, or a pair that lost its audio) would otherwise hand back 1 and
    overwrite that sidecar.
    """
    take = 1
    # A list comprehension, not a generator: you cannot `await` inside the
    # generator expression `any()` would consume. (Short-circuiting is not the
    # issue — it would return the same number either way.)
    while any([await storage.exists("audio", _take_name(name, take)) for name in checkpoint_names]):
        take += 1
        if take > _MAX_PRESERVED_TAKES:
            # Bounded in case a backend ever answers `exists` wrong. Returning
            # None rather than raising: by here the acts are recorded and paid
            # for, and losing the episode over bookkeeping would be the worse
            # failure. The caller skips preservation and says so.
            return None
    return take


def _with_format_suffix(filename: str | None, output_format: str) -> str | None:
    """Re-point a filename at the container that is actually being written."""
    if not filename:
        return filename
    stem = pathlib.PurePosixPath(filename).stem
    return f"{stem}.{output_format}"


def new_run_id() -> str:
    """Short, sortable, and unique enough for one media directory.

    The CLI mints this *before* recording starts and prints it, so an interrupted
    run is always resumable.
    """
    return format(int(time.time() * 1000) % 0x100000000, "08x")


# ---------- planning ----------


def _max_sessions(brief: SimulationBrief) -> int:
    if brief.max_concurrent_sessions > 0:
        return brief.max_concurrent_sessions
    raw = os.getenv("SANZARU_REALTIME_MAX_SESSIONS", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            logger.warning("SANZARU_REALTIME_MAX_SESSIONS=%r is not an integer - using %d", raw, DEFAULT_MAX_SESSIONS)
            return DEFAULT_MAX_SESSIONS
        if value > 0:
            return value
    return DEFAULT_MAX_SESSIONS


async def resolve_rundown(brief: SimulationBrief) -> Rundown:
    """Use the supplied rundown, or plan one from the premise."""
    if brief.rundown is not None:
        rundown = brief.rundown
        if not rundown.hosts:
            raise ValueError("rundown has no hosts")
        if not rundown.acts:
            raise ValueError("rundown has no acts")
        # A supplied rundown gets the same treatment as a planned one. It skips
        # `_merge_hosts` entirely, so this is the only place a hand-written
        # rundown's voiceless hosts are given distinct voices.
        return assign_rundown_voices(rundown)
    if not brief.premise.strip():
        raise ValueError("simulate_podcast needs either a rundown or a premise")
    return await plan_rundown(
        RundownRequest(
            premise=brief.premise,
            acts=brief.acts,
            target_minutes=brief.target_minutes,
            title=brief.title,
            style=brief.style,
            hosts=list(brief.hosts),
            turn_seconds=brief.turn_seconds,
            model=brief.planner_model,
        )
    )


UPCOMING_LOOKAHEAD = 2
"""How many later acts an act is warned off. Drift is overwhelmingly into the
*next* material, and naming all eleven remaining acts would bury the warning."""


def annotate_upcoming(rundown: Rundown) -> Rundown:
    """Tell each act what later acts own, unless the rundown already says.

    Derived rather than planned: it is exact by construction, it works for a
    hand-edited rundown that never went through the planner, and a human who
    writes their own `upcoming` still wins.
    """
    acts = list(rundown.acts)
    updated: list[ActBrief] = []
    for index, act in enumerate(acts):
        if act.upcoming or index == len(acts) - 1:
            updated.append(act)
            continue
        later = acts[index + 1 : index + 1 + UPCOMING_LOOKAHEAD]
        updated.append(act.model_copy(update={"upcoming": "; ".join(f"{a.title} — {a.topic}" for a in later)}))
    return rundown.model_copy(update={"acts": updated})


def _projected_usage(rundown: Rundown, acts: Sequence[ActBrief], model: str) -> RealtimeUsage:
    """Expected usage for some of a rundown's acts, at its host count.

    Turns are the *extended* ceiling, not `max_turns` (#50): an act runs to
    `extension_cap`, and the only turn-scaled term is `text_in`, so projecting
    against the planned count quoted a number the run could legitimately
    exceed. Audio terms scale with `target_seconds` and are unaffected, which
    is why the difference is small — but a projection that reads low is worse
    than one that reads high, since the resume refusal projects from this too.

    `model` decides the axis: a Live model projects session-seconds per host
    and no tokens (see `project_usage`). Projected at the episode model even
    when hosts override it — the projection is priced there too.
    """
    total = RealtimeUsage()
    for act in acts:
        total = total + project_usage(
            seconds=act.target_seconds,
            turns=extension_cap(act.max_turns),
            hosts=len(rundown.hosts),
            model=model,
        )
    return total


def project_run(rundown: Rundown, brief: SimulationBrief) -> CostReport:
    """Project usage and cost for a rundown without recording anything.

    Priced at the episode model, but *reported* against every billable one: a
    per-host override onto an unpriced model used to leave the projection
    quoting a confident figure at `brief.model` while the real run could not
    count those turns at all. Any unpriced billable model now empties the
    dollar figure and is named, which is what a dry run is for.
    """
    total = _projected_usage(rundown, rundown.acts, brief.model)
    unpriced = _unpriced(_billable_models(brief, rundown))
    cost = None if unpriced else usage_cost(total, brief.model)
    return CostReport(
        usd=None if cost is None else round(cost, 4),
        usage=total,
        limit_usd=brief.max_cost_usd,
        unpriced_models=unpriced,
        estimated=True,
    )


def _replay_model(usage: RealtimeUsage, billable: Iterable[str], fallback: str) -> str:
    """Legacy path: the model to charge a pooled `usage` at — the dearest it could have used.

    Only for a checkpoint written before `ActCheckpoint.usage_by_model`
    existed. Such a sidecar has one aggregated `usage` and no per-model split,
    while the live run charged every turn at its own host's model, so the
    replay errs closed: the priced billable model that makes this usage cost
    the most. It still cannot be exact for a table mixing token- and
    duration-billed hosts — one model prices one kind of slice — which is why
    new checkpoints carry the breakdown and `_replay_charges` prefers it.
    """
    priced = [(cost, model) for model in billable if (cost := usage_cost(usage, model)) is not None]
    return max(priced)[1] if priced else fallback


def _replay_charges(act: _RecordedAct, billable: Iterable[str], fallback: str) -> list[tuple[RealtimeUsage, str]]:
    """What to charge a reused act as: (usage slice, model) pairs.

    With a per-model breakdown every slice goes to its own model, which makes
    the replayed total exactly what the original run charged. Without one, the
    whole pooled usage goes to the dearest billable model, with a warning.
    """
    by_model = act.result.usage_by_model
    if by_model:
        return [(usage, model) for model, usage in by_model.items()]
    model = _replay_model(act.result.usage, billable, fallback)
    if act.result.usage != RealtimeUsage():
        logger.warning(
            "act %s: checkpoint has no per-model usage breakdown - replaying its whole spend at %r, the "
            "dearest billable model (an older checkpoint; a mixed Realtime/Live table cannot be priced "
            "exactly this way)",
            act.result.act_id,
            model,
        )
    return [(act.result.usage, model)]


def _refuse_a_resume_that_cannot_finish(budget: CostBudget, run_id: str, remaining_acts: int) -> None:
    """Stop a resume that would re-record, re-charge, and abort at the same total.

    A resume restores the run's ceiling from the manifest and replays the spend
    of every act it read off disk. So a bare `--resume RUN_ID` — precisely what
    the ceiling abort prints — charges the same acts against the same limit,
    re-records whatever is missing, trips at the same place, and checkpoints
    nothing new. Every retry costs money and makes no progress.

    Finding that out by recording first is the expensive way to find it out, so
    project the remaining acts before opening a session and name a ceiling that
    would actually work. An estimate can be wrong in either direction, which is
    why this only guards resumes: a first run's ceiling is a deliberate hard
    stop, and stopping partway there still buys checkpoints.
    """
    limit, projected, suggested = budget.limit_usd, budget.projected_usd, budget.suggested_limit_usd
    if limit is None or projected is None or suggested is None or projected <= limit:
        return
    raise CostCeilingError(
        f"cost ceiling too low to finish run {run_id}: ${projected:.2f} projected "
        f"(${budget.spent_usd:.2f} already recorded, {remaining_acts} act(s) still to record) "
        f"against a ${limit:.2f} ceiling - resume with max_cost_usd of about ${suggested:.2f}",
        spent_usd=budget.spent_usd,
        limit_usd=limit,
        completed_acts=budget.completed_acts,
        suggested_limit_usd=suggested,
    )


# ---------- recording ----------


@dataclass(slots=True)
class _RecordedAct:
    """One act, however it got here."""

    brief: ActBrief
    result: ActResult
    mp3: bytes
    reused: bool = False
    checkpoint: str = ""
    turn_pcm: list[bytes] = field(default_factory=list)
    """Per-turn audio for stems. Sliced proportionally for resumed acts."""


async def _load_checkpoint(
    storage: StorageBackend,
    slug: str,
    run_id: str,
    brief_act: ActBrief,
) -> _RecordedAct | None:
    """Read one act back from disk, or None when it is not (fully) there."""
    audio_name = _act_audio_name(slug, run_id, brief_act.id)
    meta_name = _act_meta_name(slug, run_id, brief_act.id)
    if not (await storage.exists("audio", audio_name) and await storage.exists("audio", meta_name)):
        return None
    try:
        mp3 = await storage.read("audio", audio_name)
        meta = ActCheckpoint.model_validate_json((await storage.read("audio", meta_name)).decode())
        # A checkpoint that is not this run's, or not this installation's, is
        # treated as corrupt, not as fatal: its `usage` is replayed straight
        # into the shared budget and its turns become part of the finished
        # episode, so re-recording the act is the right answer. (Negative token
        # counts already failed `RealtimeUsage` validation above.)
        #
        # The bindings apply whenever the sidecar carries them — secret or not.
        # They are free, and they catch the attack that needs no forgery: a
        # genuine pair recorded under another run and copied over this run's
        # act names, or an mp3 swapped out from under its own sidecar. Only a
        # checkpoint written before the fields existed (empty) is exempt.
        if meta.run_id and meta.run_id != run_id:
            raise ValueError(f"checkpoint belongs to run {meta.run_id!r}, not {run_id!r}")
        if meta.audio_sha256 and meta.audio_sha256 != hashlib.sha256(mp3).hexdigest():
            raise ValueError("checkpoint audio does not match the digest in its sidecar")
        # The signature is the layer for an *edited* sidecar, and the bindings
        # are inside it, so a validly-signed checkpoint minted by the attacker's
        # own run still cannot be re-addressed to this one.
        if not meta.verify():
            raise ValueError(f"checkpoint signature does not match ({RUN_SECRET_ENV} is set)")
        # Decoding belongs inside the guard, not after it. A truncated write —
        # LocalStorageBackend.write is a plain open+write, so a crash leaves one
        # reachable — and a zero-audio act both fail here rather than at the
        # read, and one bad act must not make every later --resume exit 1.
        pcm = await anyio.to_thread.run_sync(decode_to_pcm, mp3, "mp3")
        stems: dict[str, bytes] = {}
        if meta.mode == "duplex":
            if not pcm:
                raise ValueError("duplex checkpoint decoded to no audio")
            parts = [b"" for _ in meta.turns]
            for host_id, stem_name in meta.stems.items():
                # Bound to the sidecar the same way the mix is: a stem that is
                # missing or does not match its digest is a swapped or damaged
                # file, and the act is re-recorded rather than shipped with it.
                if not await storage.exists("audio", stem_name):
                    raise ValueError(f"checkpoint stem {stem_name!r} is missing")
                stem_mp3 = await storage.read("audio", stem_name)
                expected = meta.stem_sha256.get(host_id, "")
                if expected and expected != hashlib.sha256(stem_mp3).hexdigest():
                    raise ValueError(f"checkpoint stem {stem_name!r} does not match the digest in its sidecar")
                stem_pcm = await anyio.to_thread.run_sync(decode_to_pcm, stem_mp3, "mp3")
                stems[host_id] = stem_pcm[: len(pcm)].ljust(len(pcm), b"\x00")
        else:
            parts = await anyio.to_thread.run_sync(slice_pcm_by_durations, pcm, [t.seconds for t in meta.turns])
    except Exception as exc:  # noqa: BLE001 — a corrupt checkpoint just means re-record
        logger.warning("Checkpoint for %s unusable (%s) - re-recording", brief_act.id, exc)
        return None

    result = ActResult(
        act_id=meta.act_id,
        audio=[TurnAudio(turn=turn, pcm=part) for turn, part in zip(meta.turns, parts, strict=False)],
        usage=meta.usage,
        usage_by_model=dict(meta.usage_by_model),
        stop_reason=meta.stop_reason,
        mixed_pcm=pcm if meta.mode == "duplex" else None,
        stems=stems,
        collision_seconds=meta.collision_seconds,
    )
    return _RecordedAct(
        brief=brief_act,
        result=result,
        mp3=mp3,
        reused=True,
        checkpoint=audio_name,
        turn_pcm=[] if meta.mode == "duplex" else parts,
    )


async def _record_act(
    act: ActBrief,
    index: int,
    rundown: Rundown,
    brief: SimulationBrief,
    settings: SimulationSettings,
    *,
    checkpoints: FileSystemRepository,
    slug: str,
    run_id: str,
    budget: CostBudget,
    limiter: anyio.CapacityLimiter,
    on_progress: Callable[[str], None] | None,
) -> _RecordedAct:
    """Record one act and checkpoint it before returning."""

    def _note(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    async with limiter:
        _note(f"act {index + 1}/{len(rundown.acts)} recording ({act.title})")
        result = await run_act(
            act,
            rundown.hosts,
            settings,
            is_first_act=index == 0,
            is_last_act=index == len(rundown.acts) - 1,
            start_index=index % len(rundown.hosts),
            budget=budget,
            on_turn=lambda turn: _note(
                f"act {index + 1}/{len(rundown.acts)} turn {turn.index + 1} [{turn.speaker_name}] {turn.seconds:.1f}s"
            ),
        )

    turn_pcm = [] if result.is_mixed else [ta.pcm for ta in result.audio]
    mp3 = await anyio.to_thread.run_sync(encode_pcm, result.join_pcm(), "mp3", brief.output_bitrate)
    # A duplex act's per-host streams cannot be recovered from its mix, so
    # they are checkpointed as files of their own — otherwise a resume can only
    # render silence where the first run rendered speech.
    stem_files: dict[str, tuple[str, bytes]] = {}
    for host_id, stem_pcm in result.stems.items():
        stem_mp3 = await anyio.to_thread.run_sync(encode_pcm, stem_pcm, "mp3", brief.output_bitrate)
        stem_files[host_id] = (_act_stem_name(slug, run_id, act.id, host_id), stem_mp3)

    audio_name = _act_audio_name(slug, run_id, act.id)
    meta = ActCheckpoint(
        act_id=act.id,
        title=act.title,
        stop_reason=result.stop_reason,
        usage=result.usage,
        usage_by_model=result.usage_by_model,
        turns=result.turns,
        run_id=run_id,
        audio_sha256=hashlib.sha256(mp3).hexdigest(),
        mode="duplex" if result.is_mixed else "turns",
        collision_seconds=result.collision_seconds,
        stems={host_id: name for host_id, (name, _) in stem_files.items()},
        stem_sha256={host_id: hashlib.sha256(data).hexdigest() for host_id, (_, data) in stem_files.items()},
    )
    # A checkpoint is two files, and `_load_checkpoint` requires both. A sibling
    # act failing — the cost ceiling, a stalled turn — cancels this task group at
    # the next await, and landing between the two writes leaves an orphan mp3:
    # audio that was recorded, billed, and then re-recorded on resume anyway.
    # Writing the sidecar first only moves which half survives, so shield the
    # pair (and the bookkeeping that says they are there) instead.
    with anyio.CancelScope(shield=True):
        await checkpoints.write_audio_file(audio_name, mp3, is_bookkeeping=True)
        for name, data in stem_files.values():
            # This run's own bookkeeping, like the mix: the clobber guard is
            # for other tools writing over a checkpoint, not for the run
            # re-recording its own act (`--qc-retry`).
            await checkpoints.write_audio_file(name, data, is_bookkeeping=True)
        await checkpoints.write_audio_file(
            _act_meta_name(slug, run_id, act.id), _signed_json(meta).encode(), is_bookkeeping=True
        )
        budget.mark_act_complete(act.id)

    _note(
        f"act {index + 1}/{len(rundown.acts)} recorded {len(result.audio)} turns, "
        f"{result.seconds:.0f}s audio ({result.stop_reason})"
    )
    return _RecordedAct(brief=act, result=result, mp3=mp3, checkpoint=audio_name, turn_pcm=turn_pcm)


def _restate_completed_acts(exc: BaseException, budget: CostBudget) -> None:
    """Re-read which acts are on disk once the recording tasks have unwound.

    `CostCeilingError` snapshots `completed_acts` where it is raised, but the
    acts it cancels keep going: their checkpoint writes are shielded, so they
    land (and mark themselves complete) *after* the snapshot was taken. Left
    alone, the abort reports "0 act(s) checkpointed and safe" for a run with two
    finished acts on disk — which reads as "your work is gone, start over".
    The budget is final by the time the task group re-raises.
    """
    if isinstance(exc, CostCeilingError):
        exc.completed_acts = budget.completed_acts
    if isinstance(exc, BaseExceptionGroup):
        for inner in exc.exceptions:
            _restate_completed_acts(inner, budget)


async def _record_all(
    rundown: Rundown,
    brief: SimulationBrief,
    settings: SimulationSettings,
    *,
    checkpoints: FileSystemRepository,
    slug: str,
    run_id: str,
    budget: CostBudget,
    only: Sequence[str] | None = None,
    reuse: dict[str, _RecordedAct] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[_RecordedAct]:
    """Record every act that is not already available, in parallel.

    Args:
        only: When set, re-record exactly these act ids (the `--qc-retry` path)
            and reuse everything else.
        reuse: Already-available acts, keyed by act id.
    """
    reuse = dict(reuse or {})
    todo = [
        (index, act)
        for index, act in enumerate(rundown.acts)
        if (act.id in only if only is not None else act.id not in reuse)
    ]

    sessions = _max_sessions(brief)
    hosts = max(1, len(rundown.hosts))
    # An act is indivisible — it opens one session per host — so a cap below
    # that is exceeded rather than honoured. Say so instead of quietly going over.
    if hosts > sessions:
        logger.warning(
            "%d hosts need %d concurrent sessions but the cap is %d; running one act at a time "
            "and exceeding the cap (raise SANZARU_REALTIME_MAX_SESSIONS)",
            hosts,
            hosts,
            sessions,
        )
    parallel_acts = max(1, sessions // hosts)
    if todo:
        logger.info(
            "Recording %d act(s) with up to %d in parallel (%d sessions / %d hosts)",
            len(todo),
            parallel_acts,
            sessions,
            len(rundown.hosts),
        )
    limiter = anyio.CapacityLimiter(parallel_acts)

    async def _one(index: int, act: ActBrief) -> _RecordedAct:
        return await _record_act(
            act,
            index,
            rundown,
            brief,
            settings,
            checkpoints=checkpoints,
            slug=slug,
            run_id=run_id,
            budget=budget,
            limiter=limiter,
            on_progress=on_progress,
        )

    try:
        async with anyio.create_task_group() as tg:
            captures = [ResultCapture.start_soon(tg, _one, index, act) for index, act in todo]
    except BaseException as raised:
        _restate_completed_acts(raised, budget)
        raise
    # Read by index — the limiter delays task entry, it never reorders results.
    for capture in captures:
        recorded = capture.result()
        reuse[recorded.result.act_id] = recorded

    missing = [act.id for act in rundown.acts if act.id not in reuse]
    if missing:  # pragma: no cover - defensive; every act is either reused or recorded
        raise RuntimeError(f"acts never produced audio: {', '.join(missing)}")
    return [reuse[act.id] for act in rundown.acts]


# ---------- assembly ----------


def _build_timeline(
    recorded: Sequence[_RecordedAct],
    act_gap_ms: int,
    *,
    intro_ms: int = 0,
    outro_ms: int = 0,
) -> list[TimelineItem]:
    """Speaker-attributed timeline for the whole episode, for stems.

    Every stretch the master has, this has — including the head and tail silence
    the stitch step adds. `render_stem` promises a track that lines up with the
    master sample-for-sample, and an omitted intro shifts every stem earlier by
    exactly `intro_silence_ms`, which is the kind of drift you only notice once
    the tracks are already on an editor timeline.
    """
    from ..audio.realtime.types import pcm_silence

    gap = pcm_silence(act_gap_ms)
    timeline: list[TimelineItem] = []
    if intro_ms > 0:
        timeline.append((None, pcm_silence(intro_ms)))
    for index, act in enumerate(recorded):
        if act.result.is_mixed:
            # Overlapping hosts: one block, each stem aligned to the mix. A
            # duplex act resumed from a checkpoint written before stems were
            # kept has none, so its block is silence on every stem — the
            # master still lines up, and `_write_stems` refuses to overwrite a
            # previously exported stem with it.
            if act.reused and not act.result.stems:
                logger.warning(
                    "act %s was resumed from a duplex checkpoint without stems: its block is silent on every stem",
                    act.result.act_id,
                )
            timeline.append(MixedBlock(len(act.result.mixed_pcm or b""), dict(act.result.stems)))
        else:
            for turn_audio, pcm in zip(act.result.audio, act.turn_pcm, strict=False):
                timeline.append((turn_audio.turn.speaker_id, pcm))
        if gap and index < len(recorded) - 1:
            timeline.append((None, gap))
    if outro_ms > 0:
        timeline.append((None, pcm_silence(outro_ms)))
    return timeline


def _transcript(recorded: Sequence[_RecordedAct]) -> str:
    blocks: list[str] = []
    for act in recorded:
        blocks.append(f"## {act.brief.title}")
        blocks.extend(f"**{turn.speaker_name}:** {turn.text}" for turn in act.result.turns if turn.text)
    return "\n\n".join(blocks)


def _summaries(recorded: Sequence[_RecordedAct]) -> list[ActSummary]:
    return [
        ActSummary(
            act_id=act.result.act_id,
            title=act.brief.title,
            turns=len(act.result.audio),
            seconds=round(act.result.seconds, 1),
            stop_reason=act.result.stop_reason,
            truncated_turns=sum(1 for t in act.result.turns if t.truncated),
            usage=act.result.usage,
            reused=act.reused,
            mode="duplex" if act.result.is_mixed else "turns",
            collision_seconds=act.result.collision_seconds,
        )
        for act in recorded
    ]


async def _write_stems(
    recorded: Sequence[_RecordedAct],
    rundown: Rundown,
    brief: SimulationBrief,
    *,
    repo: FileSystemRepository,
    slug: str,
    run_id: str,
) -> dict[str, str]:
    """One time-aligned track per host, rendered and written one at a time.

    Sequential on purpose: each stem is a full-length copy of the episode in raw
    PCM, and holding all of them at once is what would actually hurt.
    """
    timeline = _build_timeline(
        recorded,
        brief.act_gap_ms,
        intro_ms=brief.intro_silence_ms,
        outro_ms=brief.outro_silence_ms,
    )
    # Hosts whose track would carry silence where a recorded act should be —
    # a duplex act resumed from a checkpoint that kept no stems. A stem file
    # the first run exported for such a host is left alone: overwriting 40KB
    # of recorded speech with silence is worse than a stale file.
    incomplete = {
        host.id for act in recorded if act.result.is_mixed for host in rundown.hosts if host.id not in act.result.stems
    }
    storage = get_storage()
    stems: dict[str, str] = {}
    for host in rundown.hosts:
        name = f"{slug}_{run_id}_stem_{host.id}.{brief.output_format}"
        if host.id in incomplete and await storage.exists("audio", name):
            logger.warning(
                "stem %r already exists and this run can only render it with silence for a resumed duplex act - "
                "keeping the existing file",
                name,
            )
            stems[host.id] = name
            continue
        data = await anyio.to_thread.run_sync(render_stem, timeline, host.id, brief.output_format, brief.output_bitrate)
        await repo.write_audio_file(name, data)
        stems[host.id] = name
    return stems


# ---------- entry point ----------


async def simulate_podcast(
    brief: SimulationBrief,
    on_progress: Callable[[str], None] | None = None,
) -> SimulatedPodcastResult:
    """Record a podcast by having realtime agents converse, then mix it down.

    Args:
        brief: The episode request — either a full `rundown` or a `premise` to
            plan one from, plus model, budget, and output settings.
        on_progress: Called with one-line status updates as acts and turns land.
            The CLI routes these to stderr; MCP callers can ignore them.

    Returns:
        The finished episode, its per-act summaries, the transcript the models
        reported speaking, and what it cost.

    Raises:
        ValueError: If the brief is unusable (no premise and no rundown).
        CostCeilingError: If `max_cost_usd` is crossed mid-run. Acts that
            finished are already checkpointed and named in the exception.
    """
    started = time.monotonic()
    # Deliverables follow whatever storage this invocation configured (`-o`);
    # bookkeeping does not. See `checkpoint_storage`.
    repo = FileSystemRepository()
    ckpt_storage = checkpoint_storage()
    checkpoints = FileSystemRepository(ckpt_storage)

    run_id = brief.run_id or new_run_id()
    rundown: Rundown | None = None
    effective = brief

    # `resume <run_id>` alone must be enough: the manifest carries the rundown
    # and the settings the run started with.
    if brief.resume:
        manifest_name = _manifest_name(run_id)
        if await ckpt_storage.exists("audio", manifest_name):
            manifest = RunManifest.model_validate_json((await ckpt_storage.read("audio", manifest_name)).decode())
            # Everything below restores this run's *configuration* from a file
            # addressed by name in a shared directory, so establish first that
            # the file is actually this run's.
            #
            # The binding is what stops the cheap version of the attack: mint a
            # perfectly valid manifest by starting a run under your own id (it
            # is written before recording, so an immediate failure costs
            # nothing), then copy it over someone else's `simrun_<id>.json`.
            # Without this check the copy worked verbatim, because `run_id` was
            # simply overwritten with the requested one a few lines down —
            # handing the victim's own invocation an attacker's ceiling, models,
            # filename and rundown (CWE-15).
            if manifest.run_id != run_id:
                raise ValueError(
                    f"run manifest for {run_id!r} was written for a different run "
                    f"({manifest.run_id!r}) — refusing to resume from it"
                )
            if not manifest.verify():
                raise ValueError(
                    f"run manifest for {run_id!r} is not signed by this installation "
                    f"({RUN_SECRET_ENV} is set) — refusing to resume from it"
                )
            rundown = manifest.rundown
            # One rule, both directions: a field the caller actually passed this
            # time wins, everything else is restored from the manifest.
            #
            # Enumerating the caller's fields by hand got both halves wrong.
            # `max_cost_usd` was taken unconditionally, so following the ceiling
            # abort's own resume hint — which carries no flags — re-ran the job
            # uncapped, disabling the exact safety that fired. `output_format`,
            # `output_bitrate` and `act_gap_ms` were dropped unconditionally, so
            # passing them on resume did nothing. `model_fields_set` is the only
            # honest signal of caller intent, which is why the CLI leaves flags
            # the user did not type out of the payload entirely.
            restored = {name: getattr(brief, name) for name in brief.model_fields_set}
            # The manifest owns the rundown; its stored brief keeps `rundown`
            # empty so it stays a valid standalone description of this run.
            restored.update({"resume": True, "run_id": run_id, "rundown": None})
            effective = manifest.brief.model_copy(update=restored)
            # `--format` became effective on resume, but the filename is
            # restored independently — so changing the container would write wav
            # bytes into the manifest's `.mp3` name. Only a *restored* name is
            # corrected; one the caller passed this time is theirs to get wrong.
            if "output_format" in brief.model_fields_set and "filename" not in brief.model_fields_set:
                effective = effective.model_copy(
                    update={"filename": _with_format_suffix(effective.filename, effective.output_format)}
                )
            # Stated, not assumed. These three are the settings a swapped
            # manifest would be worth swapping *for* — what the run may spend,
            # what it records with, and what it overwrites on the way out — and
            # each is being taken from disk rather than from the caller. An
            # operator following a bare `--resume <id>` should be able to see
            # from the log that the ceiling that fired is still the ceiling.
            logger.info(
                # %r on the title: it is planner output (or a hand-edited
                # rundown), so it is remote text reaching the operator's
                # terminal. The CLI's own stderr writer scrubs control
                # characters, but log records do not go through it.
                "Resuming run %s: %r (restored from manifest: max_cost_usd=%s, model=%s, filename=%s)",
                run_id,
                rundown.title,
                "none (uncapped)" if effective.max_cost_usd is None else f"${effective.max_cost_usd:.2f}",
                effective.model,
                effective.filename,
            )
        elif brief.rundown is None:
            raise ValueError(
                f"no run manifest for run_id {run_id!r} — pass the rundown explicitly, or check the audio directory"
            )

    if rundown is None:
        # With only a premise, planning is itself a billed call — refuse a
        # ceiling the episode model cannot honour before paying for it. The
        # per-host models the planner may assign are checked again below.
        check_ceiling_is_enforceable(effective)
        rundown = await resolve_rundown(effective)
    # Idempotent for anything `resolve_rundown` produced; the resume path skips
    # that call entirely and can be replaying a manifest written before voices
    # were assigned at all.
    rundown = assign_rundown_voices(rundown)
    rundown = annotate_upcoming(rundown)

    # Both halves are settled now — the effective brief (caller overrides applied
    # over anything restored from the manifest) and the rundown that carries the
    # per-host model overrides. Still before any session opens.
    check_ceiling_is_enforceable(effective, rundown)
    if effective.stems:
        _refuse_stem_names_that_collide(rundown)

    if effective.filename is not None:
        # The final write runs this same check, but only after every act has
        # been recorded and paid for — a refusal there strands the whole run's
        # spend behind a resume with a different name. `effective.filename` is
        # exactly what that write uses (the resume path already re-suffixed
        # it), and the run-id fallback cannot collide with anything signed.
        await repo.refuse_clobbering_a_checkpoint(effective.filename)

    slug = _safe_title(rundown.title)
    settings = SimulationSettings(
        model=effective.model,
        show_title=rundown.title,
        premise=rundown.premise,
        style=rundown.style,
        max_turn_tokens=effective.turn_tokens,
        turn_seconds=effective.turn_seconds,
        turn_timeout_s=effective.turn_timeout_s,
        live_mode=effective.live_mode,
    )
    resume_command = f"sanzaru podcast simulate --resume {run_id}"

    if effective.dry_run:
        projection = project_run(rundown, effective)
        return SimulatedPodcastResult(
            run_id=run_id,
            title=rundown.title,
            duration_seconds=round(rundown.total_target_seconds(), 1),
            turn_count=rundown.total_turn_ceiling(),
            hosts=[h.name for h in rundown.hosts],
            acts=[
                ActSummary(
                    act_id=act.id,
                    title=act.title,
                    turns=extension_cap(act.max_turns),
                    seconds=act.target_seconds,
                    stop_reason="projected",
                )
                for act in rundown.acts
            ],
            cost=projection,
            rundown=rundown,
            dry_run=True,
            resume_command=resume_command,
        )

    if not effective.resume and brief.run_id and await ckpt_storage.exists("audio", _manifest_name(run_id)):
        # Recording over a run id that already exists would overwrite its
        # manifest and every act checkpoint under it — with no delete op, the
        # first run's audio is then stranded against a manifest that no longer
        # describes it. Naming a run is the recommended workflow (`--run-id`),
        # which makes this the easy mistake rather than an exotic one, so it
        # fails before anything is recorded. Deliberately below the dry-run
        # return: re-planning against a recorded run costs nothing, writes no
        # manifest, and is how you decide whether to resume it.
        raise ValueError(
            f"run {run_id!r} already exists — resume it (resume=true / `--resume {run_id}`) to record "
            "only what is missing, or choose a different run_id; recording over it would overwrite "
            "the checkpoints it already paid for"
        )

    # Written before any recording starts so an interrupted first act is still
    # resumable.
    await checkpoints.write_audio_file(
        _manifest_name(run_id),
        _signed_json(
            RunManifest(
                run_id=run_id,
                slug=slug,
                created=time.time(),
                rundown=rundown,
                # The rundown is stripped so the manifest has one source of truth,
                # and `resume` is set so what remains is still a valid brief on its
                # own — it describes exactly the invocation that picks this run up.
                brief=effective.model_copy(update={"run_id": run_id, "rundown": None, "resume": True}),
            )
        ).encode(),
        is_bookkeeping=True,
    )

    reuse: dict[str, _RecordedAct] = {}
    if effective.resume:
        for act in rundown.acts:
            loaded = await _load_checkpoint(ckpt_storage, slug, run_id, act)
            if loaded is not None:
                reuse[act.id] = loaded
        if reuse and on_progress is not None:
            on_progress(f"resuming run {run_id}: reusing {len(reuse)}/{len(rundown.acts)} acts")

    todo = [act for act in rundown.acts if act.id not in reuse]
    billable = _billable_models(effective, rundown)
    replay_charges = {act_id: _replay_charges(act, billable, effective.model) for act_id, act in reuse.items()}
    replayed = sum(usage_cost(usage, model) or 0.0 for charges in replay_charges.values() for usage, model in charges)
    remaining = usage_cost(_projected_usage(rundown, todo, effective.model), effective.model)
    budget = CostBudget(
        effective.max_cost_usd,
        projected_usd=None if remaining is None else replayed + remaining,
    )
    for existing in reuse.values():
        # Every reused act is marked before any of them is charged: their
        # checkpoints are all on disk already, so they are all safe even when
        # replaying their spend is what trips the ceiling partway through the
        # loop below. Marking and charging together under-reported the count the
        # abort tells the user to decide on.
        budget.mark_act_complete(existing.result.act_id)
    for act_id in reuse:
        for usage, model in replay_charges[act_id]:
            budget.charge(usage, model)
    if effective.resume and todo:
        _refuse_a_resume_that_cannot_finish(budget, run_id, len(todo))

    recorded = await _record_all(
        rundown,
        effective,
        settings,
        checkpoints=checkpoints,
        slug=slug,
        run_id=run_id,
        budget=budget,
        reuse=reuse,
        on_progress=on_progress,
    )

    qc_report: QCReport | None = None
    preserved_takes: list[str] = []
    if effective.qc:
        if on_progress is not None:
            on_progress(f"qc: transcribing {len(recorded)} acts with {effective.transcribe_model}")
        qc_report = await run_qc(
            rundown,
            {a.result.act_id: a.mp3 for a in recorded},
            {a.result.act_id: a.result.turns for a in recorded},
            {a.result.act_id: a.result.stop_reason for a in recorded},
            transcribe_model=effective.transcribe_model,
            judge_model=effective.judge_model,
            limiter=anyio.CapacityLimiter(4),
        )
        # NOT every flagged act. Two flags are mechanical rather than content
        # judgements, and re-recording at the same settings buys the same defect
        # a second time: a tail truncation (the last turn hit the token cap,
        # wants `turn_tokens` raised) and a capped-short act (it already spent
        # every turn `max_turns` allows, wants `max_turns` raised or
        # `target_seconds` lowered). Both stay flagged, so a human still sees them.
        retryable = qc_report.retryable_acts if effective.qc_retry else []
        skipped_retry = [a for a in qc_report.flagged_acts if a not in retryable]
        if effective.qc_retry and skipped_retry and on_progress is not None:
            on_progress(
                f"qc flagged {', '.join(skipped_retry)} mechanically only - NOT re-recording "
                "(raise turn_tokens for a truncation, or max_turns for an act capped short, and "
                "resume instead; the same settings would reproduce it)"
            )
        if retryable:
            if on_progress is not None:
                on_progress(f"qc flagged {', '.join(retryable)} - re-recording once")
            # The retry take is not automatically better — QC verdicts have been
            # observed to disagree run-to-run on the same material — so the take
            # being replaced must survive it. Re-recording writes to the same
            # checkpoint names, which used to make the original unrecoverable;
            # park it under a `_takeN` suffix first (never read by
            # `_load_checkpoint`, so resume still sees exactly one truth).
            for flagged_act_id in retryable:
                names = (_act_audio_name(slug, run_id, flagged_act_id), _act_meta_name(slug, run_id, flagged_act_id))
                # ONE take number for the pair: computing it per name lets a
                # half-written pair drift apart (`…_take2.mp3` beside
                # `…_take1.json`), and with no delete op that mis-pairing is
                # permanent.
                take = await _next_take_number(ckpt_storage, *names)
                if take is None:
                    logger.warning(
                        "qc-retry: %r already has %d preserved takes - re-recording WITHOUT preserving "
                        "this one; move some out of the media directory",
                        flagged_act_id,
                        _MAX_PRESERVED_TAKES,
                    )
                    continue
                payloads = [
                    (_take_name(name, take), await ckpt_storage.read("audio", name))
                    for name in names
                    if await ckpt_storage.exists("audio", name)
                ]
                # Only the WRITES are shielded, and only because an mp3 without
                # its sidecar is paid-for audio nothing can interpret. Reading a
                # whole act's audio inside the shield would make Ctrl-C wait on a
                # download-and-reupload per flagged act on the remote backend.
                with anyio.CancelScope(shield=True):
                    for backup_name, payload in payloads:
                        await checkpoints.write_audio_file(backup_name, payload, is_bookkeeping=True)
                        preserved_takes.append(backup_name)
                        logger.info("qc-retry: previous take preserved as %s", backup_name)
            # Only the log knew these existed, which made choosing between takes
            # undiscoverable. They also ride out on the result, so a programmatic
            # caller can find the takes it is being invited to choose between.
            if preserved_takes and on_progress is not None:
                on_progress(f"previous takes preserved: {', '.join(preserved_takes)}")
            recorded = await _record_all(
                rundown,
                effective,
                settings,
                checkpoints=checkpoints,
                slug=slug,
                run_id=run_id,
                budget=budget,
                only=retryable,
                reuse={a.result.act_id: a for a in recorded},
                on_progress=on_progress,
            )
            qc_report = await run_qc(
                rundown,
                {a.result.act_id: a.mp3 for a in recorded},
                {a.result.act_id: a.result.turns for a in recorded},
                {a.result.act_id: a.result.stop_reason for a in recorded},
                transcribe_model=effective.transcribe_model,
                judge_model=effective.judge_model,
                limiter=anyio.CapacityLimiter(4),
            )

    if on_progress is not None:
        on_progress("stitching episode")
    act_pcm = [a.result.join_pcm() for a in recorded]
    gaps = [effective.act_gap_ms] * (len(act_pcm) - 1) + [0]
    final_audio = await anyio.to_thread.run_sync(
        lambda: _stitch_audio(
            segment_bytes_list=act_pcm,
            pause_ms_list=gaps,
            intro_ms=effective.intro_silence_ms,
            outro_ms=effective.outro_silence_ms,
            normalize_loudness=effective.normalize_loudness,
            output_format=effective.output_format,
            output_bitrate=effective.output_bitrate,
            decode=pcm_to_segment,
        )
    )

    output_filename = effective.filename or f"{slug}_{run_id}.{effective.output_format}"
    await repo.write_audio_file(output_filename, final_audio)
    logger.info("Simulated podcast written: %s (%s bytes)", output_filename, f"{len(final_audio):,}")

    stems: dict[str, str] = {}
    if effective.stems:
        if on_progress is not None:
            on_progress(f"rendering {len(rundown.hosts)} stems")
        stems = await _write_stems(recorded, rundown, effective, repo=repo, slug=slug, run_id=run_id)

    total_usage = RealtimeUsage()
    for recorded_act in recorded:
        total_usage = total_usage + recorded_act.result.usage
    # The budget is the only figure that matches the invoice. It charged each
    # turn at the model that actually produced it (`HostSpec.model` overrides the
    # episode's), and it still holds the spend of a take `--qc-retry` discarded —
    # audio that was billed but no longer appears in `recorded` at all. Re-pricing
    # pooled usage at `effective.model`, as this used to, gets both wrong.
    # `usage` stays as the token breakdown of what shipped, which is a different
    # question and worth reporting on its own.
    spent = None if budget.unpriced_models and budget.spent_usd == 0.0 else budget.spent_usd

    logger.info(
        "Simulation complete: %d acts, %d turns, %.0fs audio in %.0fs wall clock",
        len(recorded),
        sum(len(a.result.audio) for a in recorded),
        sum(a.result.seconds for a in recorded),
        time.monotonic() - started,
    )

    return SimulatedPodcastResult(
        run_id=run_id,
        title=rundown.title,
        output_file=output_filename,
        duration_seconds=round(sum(a.result.seconds for a in recorded), 1),
        turn_count=sum(len(a.result.audio) for a in recorded),
        hosts=[h.name for h in rundown.hosts],
        acts=_summaries(recorded),
        cost=CostReport(
            usd=None if spent is None else round(spent, 4),
            usage=total_usage,
            limit_usd=effective.max_cost_usd,
            unpriced_models=budget.unpriced_models,
        ),
        transcript=_transcript(recorded),
        stems=stems,
        checkpoints=[a.checkpoint for a in recorded if a.checkpoint],
        preserved_takes=preserved_takes,
        qc=qc_report,
        rundown=rundown,
        resume_command=resume_command,
    )


async def summarize_result(result: SimulatedPodcastResult) -> dict[str, object]:
    """A finished run as a tool result: what to act on first, the long texts in files.

    The transcript and rundown are thousands of tokens that land in the model's context
    on a turn that only needs to know whether the episode is good. They are written beside
    the episode instead; `details=true` on the tool returns them inline.
    """
    stem = result.output_file.rpartition(".")[0] or result.output_file
    texts: dict[str, tuple[str, str]] = {"transcript": (f"{stem}.transcript.md", result.transcript)}
    if result.rundown is not None:
        texts["rundown"] = (f"{stem}.rundown.json", result.rundown.model_dump_json(indent=2))
    long_fields: dict[str, object] = {}
    for key, (name, text) in texts.items():
        try:
            await get_storage().write("audio", name, text.encode("utf-8"))
            long_fields[f"{key}_file"] = name
        except Exception:  # noqa: BLE001 - the episode is recorded; do not lose the text with it
            logger.warning("Could not write %s; returning it inline", name, exc_info=True)
            long_fields[key] = text

    summary: dict[str, object] = {
        "run_id": result.run_id,
        "title": result.title,
        "output_file": result.output_file,
        "duration_seconds": result.duration_seconds,
    }
    if result.qc is not None:
        flagged = set(result.qc.flagged_acts)
        summary["qc"] = {
            "verdict": result.qc.verdict,
            "summary": result.qc.summary,
            "flagged_acts": [v.model_dump(mode="json") for v in result.qc.acts if v.act_id in flagged],
        }
        if result.qc.retryable_acts:
            summary["next_step"] = (
                f"To try {', '.join(result.qc.retryable_acts)} again, call simulate_podcast with brief="
                f'{{"run_id": "{result.run_id}", "resume": true, "qc_retry": true}}. It checks the acts again, '
                "re-records those still flagged (billed) and keeps the old takes. The first run's cost counts "
                "toward its max_cost_usd, so raise that if it is tight."
            )
    return {
        **summary,
        **long_fields,
        "cost": result.cost.model_dump(mode="json"),
        "turn_count": result.turn_count,
        "hosts": result.hosts,
        "acts": [act.model_dump(mode="json", exclude={"usage"}) for act in result.acts],
        "stems": result.stems,
        "checkpoints": result.checkpoints,
        "preserved_takes": result.preserved_takes,
        "resume_command": result.resume_command,
    }


__all__ = [
    "ActCheckpoint",
    "CostReport",
    "RunManifest",
    "SimulatedPodcastResult",
    "SimulationBrief",
    "annotate_upcoming",
    "new_run_id",
    "project_run",
    "resolve_rundown",
    "simulate_podcast",
    "summarize_result",
]
