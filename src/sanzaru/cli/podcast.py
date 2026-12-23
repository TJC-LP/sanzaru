# SPDX-License-Identifier: MIT
"""`sanzaru podcast` — three ways to make an episode.

    generate  speak a script (multi-voice TTS) — the recommended path, also
              for a topic: write the script, then render it with ElevenLabs
    rundown   experimental: plan a simulated episode as editable act-by-act JSON
    simulate  experimental: record realtime agents actually talking to each other

`rundown` is split out from `simulate` on purpose: planning is cheap and
recording is not, so the plan should be inspectable and hand-editable before
anyone spends realtime money on it.
"""

from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import click

from ._io import (
    PathSession,
    finalize_output,
    install_overrides,
    plan_output,
    prepare_output_path,
    read_content_arg,
    reconcile_output_name,
    write_output_bytes,
)
from ._output import EXIT_CONFIG, EXIT_PARTIAL, EXIT_USAGE, emit, note, success_envelope
from ._runtime import CLIError, _classify, find_in_group, get_state, run_async
from .audio import (
    _ELEVENLABS_DEFAULT,
    _ELEVENLABS_MODELS,
    _PROVIDERS,
    _TTS_MODELS,
    prepare_timing,
    resolve_tts_model,
    timing_failed,
)

if TYPE_CHECKING:
    # Runtime import would pull openai/pydantic in at `sanzaru.cli` import time.
    from ..tools.podcast import PodcastResult
    from ..tools.simulate_podcast import SimulatedPodcastResult

_AUDIO_DEP_MESSAGE = "podcast generation requires optional dependencies — install with: uv pip install 'sanzaru[audio]'"

# Literal lists rather than imports: importing sanzaru.cli must not pull in
# openai/pydantic (tests/cli/test_root.py guards the startup weight).
_REALTIME_MODELS = [
    "gpt-realtime-2.1",
    "gpt-realtime-2.1-mini",
    "gpt-live-1.2",
    # The previous Live model: no shutdown date, kept for pinned scripts and resumes.
    "gpt-live-1.1",
    # Still served, but OpenAI has scheduled them (#113): gpt-live-1 and
    # gpt-realtime-2 shut down 2027-06-01, gpt-realtime 2027-01-20. Kept so pinned
    # scripts and resumed runs keep working until then.
    "gpt-live-1",
    "gpt-realtime-2",
    "gpt-realtime",
]
_REALTIME_VOICES = ["marin", "cedar", "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse"]


def _parse_host(value: str) -> dict[str, str]:
    """Parse a `--host name[:voice[:persona]]` spec.

    Split at most twice so a persona can contain colons, which it usually does
    the moment anyone writes a real one.
    """
    parts = value.split(":", 2)
    name = parts[0].strip()
    if not name:
        raise CLIError("usage", f"--host {value!r}: name is required (name[:voice[:persona]])", exit_code=EXIT_USAGE)
    voice = parts[1].strip() if len(parts) > 1 else ""
    if voice and voice not in _REALTIME_VOICES:
        raise CLIError(
            "usage",
            f"--host {value!r}: {voice!r} is not a realtime voice; choose one of: {', '.join(_REALTIME_VOICES)}",
            exit_code=EXIT_USAGE,
        )
    persona = parts[2].strip() if len(parts) > 2 else ""
    slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_") or f"host{abs(hash(name)) % 1000}"
    return {"id": slug, "name": name, "voice": voice, "persona": persona}


def _progress_printer(quiet: bool) -> Callable[[str], None]:
    """Greppable, line-based stderr progress, matching the rest of the CLI.

    Every line carries elapsed wall clock: during a blocking multi-minute
    recording that is the only signal the run is alive.
    """
    start = time.monotonic()

    def printer(message: str) -> None:
        if not quiet:
            note(f"{message} t={int(time.monotonic() - start)}s")

    return printer


def _load_json_arg(value: str, arg_name: str) -> dict[str, object]:
    text = read_content_arg(value, arg_name)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CLIError("usage", f"{arg_name} is not valid JSON: {exc}", exit_code=EXIT_USAGE) from exc
    if not isinstance(parsed, dict):
        raise CLIError("usage", f"{arg_name} must be a JSON object", exit_code=EXIT_USAGE)
    return cast("dict[str, object]", parsed)


@click.group()
def podcast() -> None:
    """Podcast generation: speak a script (recommended), or plan and simulate an unscripted one (experimental)."""


@podcast.command("generate")
@click.argument("script")
@click.option("--provider", type=click.Choice(_PROVIDERS), default="openai", show_default=True)
@click.option(
    "--model",
    default=None,
    help=f"openai: {', '.join(_TTS_MODELS)} [default: {_TTS_MODELS[0]}]  |  "
    f"elevenlabs: {', '.join(_ELEVENLABS_MODELS)} [default: {_ELEVENLABS_DEFAULT}]",
)
@click.option(
    "--render-mode",
    type=click.Choice(["segments", "dialogue"]),
    default=None,
    help="segments (default): one request per turn, joined with silence gaps. "
    "dialogue: consecutive ElevenLabs v3/v4 turns go out together so the model paces them. "
    "Overrides config.render_mode.",
)
@click.option(
    "--verify",
    is_flag=True,
    default=False,
    help="Transcribe each rendered unit and check it says what the script said, re-rendering "
    "the ones that do not, once. TTS drops segment tails and whole short segments at random "
    "with no error. Costs one transcription per unit.",
)
@click.option("-o", "--output", default=None, help="Output file or directory (default: media dir).")
@click.option(
    "--timestamps",
    "timestamps_path",
    default=None,
    metavar="FILE",
    help="Write each turn's start and end, and every word's, in the finished episode to this local "
    "JSON file (ElevenLabs forced alignment; needs ELEVENLABS_API_KEY with any provider).",
)
@click.pass_context
@run_async("podcast.generate")
async def podcast_generate(
    ctx: click.Context,
    script: str,
    provider: str,
    model: str | None,
    render_mode: str | None,
    verify: bool,
    output: str | None,
    timestamps_path: str | None,
) -> int:
    """Render a podcast from a PodcastScript JSON (recommended). SCRIPT is inline JSON, @file, or - (stdin).

    \b
    Script shape — only "speakers" and "segments" are required:
      {"speakers": [{name, voice,                              (1-4 speakers)
                     id?, speed?, instructions?,
                     provider?, model?, voice_settings?}],
       "segments": [{speaker, text, pause_after?, speed_override?,
                     instruction_override?}],
       "title"?: str,               (default "podcast"; the output filename
                                    appends its own timestamp)
       "config"?: {"default_pause_ms"?: int,                   (default 600)
                   "normalize_loudness"?: bool,                (default true)
                   "output_format"?: "mp3"|"wav",              (default "mp3")
                   "intro_silence_ms"?, "outro_silence_ms"?, "output_bitrate"?,
                   "provider"?, "max_concurrency"?,
                   "render_mode"?: "segments"|"dialogue", "dialogue_stability"?}}
    \b
    Smallest script that renders:
      {"speakers": [{"name": "Alex", "voice": "ash"}],
       "segments": [{"speaker": "Alex", "text": "Hello."}]}
    A speaker's id defaults to its name, so segments can reference it by name.
    An invalid script reports every problem at once, not one per run.
    \b
    Recommended for a scripted conversation: ElevenLabs speakers (eleven_v4 is
    the default model), "render_mode": "dialogue", and --verify. Use
    eleven_v4_turbo for drafts (half the cost per character, about half the wait).
    \b
    render_mode="dialogue" batches consecutive eleven_v4 / eleven_v4_turbo /
    eleven_v3 turns into one request so the model paces the exchange itself —
    noticeably more natural than fixed gaps.
    Turns that cannot join a run (OpenAI speakers, other models, lone turns,
    stretches in one voice, turns over the 2000-char request budget) still render per segment, so
    mixed episodes keep working. Inside a dialogue run, pause_after and
    per-speaker voice_settings do not apply.
    \b
    The trade: a run is ONE request, so it is all-or-nothing on retry — fixing a
    single bad line re-spends every character in the batch, where segments mode
    retries one turn. ElevenLabs draws quota per character submitted and inline
    audio tags count too, so the expressive mode is the costly one to redo. The
    budget is per request, not per turn: a turn left single-voice after a run
    splits quietly renders as a plain segment, even well under the ceiling. The
    render logs "N/M segments batched into K conversation request(s)" on stderr;
    M-N is how many turns did not batch (exactly your stranded turns in an
    all-ElevenLabs episode, an upper bound in a mixed one). See docs/cli.md
    (Render modes) for the full rules.
    \b
    Provider precedence: speaker.provider > config.provider > --provider. Speakers
    may differ, so one episode can mix OpenAI and ElevenLabs voices. ElevenLabs
    speakers need a voice id, cap speed at 0.7-1.2 (v3/v4 models: ignored, so refused), and
    ignore `instructions` — use inline audio tags like [whispers] in the text.
    \b
    Segments TTS in parallel internally, bounded per provider; the transcript is
    included in the result envelope.
    Example: sanzaru podcast generate - < episode.json -o ep.mp3
    """
    try:
        from ..tools import podcast as podcast_tools
    except ImportError as exc:
        raise CLIError("config", f"{_AUDIO_DEP_MESSAGE} ({exc})", exit_code=EXIT_CONFIG) from exc
    from ..audio.constants import TTSProviderName
    from ..tools.podcast import PodcastScript

    resolved_model = resolve_tts_model(provider, model)

    state = get_state(ctx)
    script_text = read_content_arg(script, "SCRIPT")
    try:
        parsed = json.loads(script_text)
    except json.JSONDecodeError as exc:
        raise CLIError("usage", f"SCRIPT is not valid JSON: {exc}", exit_code=EXIT_USAGE) from exc
    if not isinstance(parsed, dict):
        raise CLIError("usage", "SCRIPT must be a JSON object (PodcastScript)", exit_code=EXIT_USAGE)

    # The flag is an override, so it wins over config.render_mode. It used to be
    # merged only into a config that was already there, because fabricating one
    # would have masked _validate_script's "missing required field: 'config'".
    # `config` is optional now (#36), so that error is gone — and withholding the
    # merge would instead drop the flag silently on a script that omits config.
    if render_mode is not None:
        existing = parsed.get("config")
        if existing is None:
            parsed["config"] = {"render_mode": render_mode}
        elif not isinstance(existing, dict):
            raise CLIError("usage", "SCRIPT 'config' must be a JSON object", exit_code=EXIT_USAGE)
        else:
            existing["render_mode"] = render_mode

    session = PathSession()
    plan = plan_output(session, output, "audio", quiet=state.quiet)
    install_overrides(session)
    timing_target = prepare_timing(timestamps_path) if timestamps_path is not None else None

    started = time.monotonic()
    result = await podcast_tools.generate_podcast(
        cast(PodcastScript, parsed),
        model=resolved_model,
        provider=cast(TTSProviderName, provider),
        # Write under the requested name from the start, the way `simulate`
        # does. Renaming afterwards left `result.output_file` reporting the
        # auto-generated name that no longer existed on disk (#54).
        filename=plan.filename,
        verify=verify,
    )
    audio_bytes: bytes | None = None
    if timing_target is not None:
        from ..storage import get_storage

        audio_bytes = await get_storage().read("audio", result.output_file)
    final_path = await finalize_output(session, plan, result.output_file)
    payload: dict[str, object] = result.model_dump(mode="json")
    payload["file"] = {"path": final_path}
    if timing_target is not None and audio_bytes is not None:
        try:
            payload["timestamps"] = await _episode_timing(parsed, result.output_file, audio_bytes, timing_target)
        except Exception as exc:
            raise timing_failed(exc, final_path) from exc
    reconcile_output_name(payload, final_path)
    _note_verification(result, state.quiet)
    emit(success_envelope("podcast.generate", payload, elapsed_s=time.monotonic() - started))
    return 0


async def _episode_timing(
    script: dict[str, object], episode: str, audio_bytes: bytes, target: pathlib.Path
) -> dict[str, object]:
    """Align the rendered episode to its script's turns and write the timing to `path`.

    Runs on the finished file, so the times include the pauses, the dialogue
    pacing, loudness normalization and any re-render that --verify made.
    """
    from ..audio.timing import align_turns
    from .audio import timing_summary, write_timing

    segments = script.get("segments")
    turns: list[str] = []
    speakers: list[str | None] = []
    if isinstance(segments, list):
        for segment in segments:
            if isinstance(segment, dict):
                text = segment.get("text")
                speaker = segment.get("speaker")
                turns.append(text if isinstance(text, str) else "")
                speakers.append(speaker if isinstance(speaker, str) else None)
    timing, timed_turns = await align_turns(audio_bytes, episode, turns, speakers)
    summary = timing_summary(timing, write_timing(target, timing))
    summary["turns"] = len(timed_turns)
    return summary


@podcast.command("rundown")
@click.argument("premise")
@click.option("--acts", type=int, default=4, show_default=True, help="How many acts to split the episode into.")
@click.option(
    "-m",
    "--target-minutes",
    type=float,
    default=12.0,
    show_default=True,
    help="Total episode length; divided evenly across acts.",
)
@click.option("--title", default=None, help="Episode title (default: the planner picks one).")
@click.option("--style", default=None, help="One line of tone/format direction applied to every act.")
@click.option(
    "--host",
    "hosts",
    multiple=True,
    metavar="NAME[:VOICE[:PERSONA]]",
    help="Fix a host instead of letting the planner invent one. Repeatable.",
)
@click.option(
    "--turn-seconds",
    type=float,
    default=15.0,
    show_default=True,
    help="Target upper bound per turn; sets each act's turn budget.",
)
@click.option("--model", default=None, help="Planner text model [default: gpt-6.2-sol]. Not a realtime model.")
@click.option("-o", "--output", default=None, help="Write the rundown JSON here (also printed in the envelope).")
@click.pass_context
@run_async("podcast.rundown")
async def podcast_rundown(
    ctx: click.Context,
    premise: str,
    acts: int,
    target_minutes: float,
    title: str | None,
    style: str | None,
    hosts: tuple[str, ...],
    turn_seconds: float,
    model: str | None,
    output: str | None,
) -> int:
    """Experimental: plan a simulated episode. PREMISE is inline text, @file, or - (stdin).

    \b
    Pre-production for `podcast simulate` (experimental — for a normal episode,
    write a script and use `podcast generate`). Acts record in parallel, in separate
    sessions that cannot hear each other, so every act carries `prior_context`
    (what earlier acts already covered) and `handoff` (where to leave off).
    That wiring is the whole point of planning first.
    \b
    Costs one text-model call and no audio. Edit the JSON freely — rewrite
    talking points, retune target_seconds/max_turns, swap voices — then feed it
    straight to `podcast simulate`.
    \b
    Example:
      sanzaru podcast rundown "why TTS providers drop sentence tails" \\
        --acts 3 -m 6 --host "Avery::You host and translate jargon." \\
        --host "Rory:cedar:You chased the bug. Dry, specific." -o rundown.json
      sanzaru podcast simulate @rundown.json --dry-run
    """
    try:
        from ..audio.realtime.rundown import RundownRequest, plan_rundown
    except ImportError as exc:
        raise CLIError("config", f"{_AUDIO_DEP_MESSAGE} ({exc})", exit_code=EXIT_CONFIG) from exc
    from ..audio.realtime.types import HostSpec

    state = get_state(ctx)
    premise_text = read_content_arg(premise, "PREMISE")
    host_specs = [HostSpec.model_validate(_parse_host(h)) for h in hosts]

    request = RundownRequest(
        premise=premise_text,
        acts=acts,
        target_minutes=target_minutes,
        title=title,
        style=style,
        hosts=host_specs,
        turn_seconds=turn_seconds,
        **({"model": model} if model else {}),
    )

    # Refuse a symlink at the -o path *before* the planner is billed. Every
    # other -o command decides this at plan time; deciding it after the call
    # threw the paid-for rundown away with the error.
    target = prepare_output_path(output) if output is not None else None

    started = time.monotonic()
    if not state.quiet:
        note(f"planning {acts} acts / {target_minutes:.0f} min with {request.model}")
    rundown = await plan_rundown(request)

    payload: dict[str, object] = rundown.model_dump(mode="json")
    if target is not None:
        # The file is the pure rundown so it can be piped straight back into
        # `simulate` (and hand-edited) — the envelope alone carries `file`.
        # write_output_bytes, not write_text: this is a `-o` destination like
        # any other, and must not be written through a symlink planted there
        # (the pre-flight above is the readable error; this is the backstop).
        write_output_bytes(target, json.dumps(payload, indent=2).encode("utf-8"))
        payload = dict(payload)
        payload["file"] = {"path": str(target.resolve())}

    if not state.quiet:
        # Local import: `sanzaru.cli` must stay free of pydantic at import time
        # (tests/cli/test_root.py guards the startup weight).
        from ..audio.realtime.types import extension_cap

        for act in rundown.acts:
            # Quoted, like `result.title` in the dry run: an act title is the
            # planner's prose, steerable by whatever the premise pulled in, and
            # it should read as a value rather than as our own line. `note`
            # neutralizes control characters; the quotes mark the boundary.
            note(
                f"  {act.id}: {act.title!r} — {act.target_seconds:.0f}s, "
                f"~{act.max_turns} planned turns (up to {extension_cap(act.max_turns)})"
            )
    emit(success_envelope("podcast.rundown", payload, elapsed_s=time.monotonic() - started))
    return 0


@podcast.command("simulate")
@click.argument("brief", required=False)
@click.option("-p", "--premise", default=None, help="Plan a rundown from this premise (inline text, @file, or -).")
@click.option("--acts", type=int, default=None, help="Act count when planning from a premise [default: 4].")
@click.option("-m", "--target-minutes", type=float, default=None, help="Episode length in minutes [default: 12].")
@click.option("--title", default=None, help="Episode title.")
@click.option("--style", default=None, help="Tone/format direction applied to every act.")
@click.option(
    "--host",
    "hosts",
    multiple=True,
    metavar="NAME[:VOICE[:PERSONA]]",
    help=f"A participant. Voices: {', '.join(_REALTIME_VOICES)}. Repeatable.",
)
@click.option(
    "--model",
    type=click.Choice(_REALTIME_MODELS),
    default=None,
    help=(
        "Realtime model [default: gpt-realtime-2.1]. -mini is ~3x cheaper and noticeably faster. "
        "gpt-live-1.2: full-duplex Live API, $0.05/min per host, experimental. "
        "gpt-live-1 and gpt-realtime-2 shut down 2027-06-01, gpt-realtime 2027-01-20."
    ),
)
@click.option(
    "--live-mode",
    type=click.Choice(["duplex", "cued"]),
    default=None,
    help=(
        "gpt-live-* only. duplex [default]: hosts hear each other continuously and take turns themselves, "
        "steered by silent producer notes. cued: one host is cued at a time (the Realtime loop)."
    ),
)
@click.option("--planner-model", default=None, help="Text model for pre-production [default: gpt-6.2-sol].")
@click.option("--turn-seconds", type=float, default=None, help="Target upper bound per turn [default: 15].")
@click.option(
    "--turn-tokens",
    type=int,
    default=None,
    help="Hard per-turn output cap [default: derived from --turn-seconds]. Raise if turns get cut short.",
)
@click.option(
    "--max-cost",
    type=float,
    default=None,
    metavar="USD",
    help="Abort once spend crosses this. Finished acts stay on disk.",
)
@click.option(
    "--max-sessions", type=int, default=None, help="Concurrent realtime sessions across all acts [default: 6]."
)
@click.option(
    "--resume",
    "resume_id",
    default=None,
    metavar="RUN_ID",
    help="Re-use checkpointed acts from an earlier run and record only what is missing.",
)
@click.option(
    "--run-id",
    "run_id_opt",
    default=None,
    metavar="RUN_ID",
    help="Record under this run id instead of a minted one, so --resume is predictable. "
    'A top-level "run_id" in a rundown BRIEF does the same thing.',
)
@click.option(
    "--stems/--no-stems", default=False, show_default=True, help="Also write one time-aligned track per host."
)
@click.option(
    "--qc/--no-qc",
    default=True,
    show_default=True,
    help="Transcribe the rendered audio and judge it against the rundown.",
)
@click.option("--qc-retry", is_flag=True, help="Re-record acts QC flags, once. Only the flagged acts are re-run.")
@click.option("--dry-run", is_flag=True, help="Plan and project turns, duration, tokens and cost. Records nothing.")
@click.option("--act-gap", type=int, default=None, metavar="MS", help="Silence between acts [default: 700].")
# Like every other option here, these default to None rather than to their
# value: on `--resume` the tool restores from the run manifest whatever the
# caller did not pass, and click filling in "mp3" would be indistinguishable
# from the user asking for mp3.
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["mp3", "wav"]),
    default=None,
    help="Container for the episode [default: mp3].",
)
@click.option("--bitrate", default=None, help="MP3 bitrate [default: 192k]. Ignored for WAV.")
@click.option("-o", "--output", default=None, help="Output file or directory (default: media dir).")
@click.pass_context
@run_async("podcast.simulate")
async def podcast_simulate(
    ctx: click.Context,
    brief: str | None,
    premise: str | None,
    acts: int | None,
    target_minutes: float | None,
    title: str | None,
    style: str | None,
    hosts: tuple[str, ...],
    model: str | None,
    live_mode: str | None,
    planner_model: str | None,
    turn_seconds: float | None,
    turn_tokens: int | None,
    max_cost: float | None,
    max_sessions: int | None,
    resume_id: str | None,
    run_id_opt: str | None,
    stems: bool,
    qc: bool,
    qc_retry: bool,
    dry_run: bool,
    act_gap: int | None,
    output_format: str | None,
    bitrate: str | None,
    output: str | None,
) -> int:
    """Experimental: record realtime agents actually talking to each other.

    \b
    For a normal episode use `podcast generate` — write the script (from a topic
    if that is all you have), then render it with --provider elevenlabs
    --render-mode dialogue --verify. Reach for this only when you want the
    conversation itself generated, unscripted; results vary run to run.
    \b
    BRIEF is a rundown (from `podcast rundown`) or a full SimulationBrief, as
    inline JSON, @file, or - (stdin). Or skip it and pass --premise to plan and
    record in one go. Flags override whatever the BRIEF says.
    \b
    Unlike `podcast generate`, nothing here is scripted: each host is a
    gpt-realtime session with a persona, and one host's audio is played into the
    others' ears, so they respond to delivery and timing. The conversation is an
    output, not an input — the transcript comes back in the envelope.
    \b
    Acts record in parallel (a 30-minute episode lands in ~1-2 minutes of wall
    clock) and each is checkpointed to the audio dir the moment it finishes, so
    an interrupt, a timeout, or a --max-cost abort never throws away audio you
    already paid for. The run id is printed on stderr before recording starts:
      sanzaru podcast simulate --resume RUN_ID
    picks up exactly where it stopped and records only the missing acts.
    \b
    Cost is real — this is the most expensive thing sanzaru does. Always
    --dry-run first; it plans, projects tokens and dollars, and spends nothing.
    \b
    Exit codes: 0 ok · 2 usage · 3 config · 6 cost ceiling hit (partial run,
    resumable) · 1 other runtime failure.
    \b
    Examples:
      sanzaru podcast simulate -p "the plumbing under generative media" --dry-run
      sanzaru podcast simulate @rundown.json --model gpt-realtime-2.1-mini \\
        --max-cost 2.00 --stems -o ./out/ep1.mp3
      sanzaru podcast simulate --resume 6f1a9c02
    """
    try:
        from ..tools import simulate_podcast as sim
    except ImportError as exc:
        raise CLIError("config", f"{_AUDIO_DEP_MESSAGE} ({exc})", exit_code=EXIT_CONFIG) from exc
    from ..audio.realtime.budget import UnpricedModelError
    from ..exceptions import CostCeilingError

    state = get_state(ctx)

    payload: dict[str, object] = {}
    if brief is not None:
        parsed = _load_json_arg(brief, "BRIEF")
        # A bare rundown and a full brief are both reasonable things to pipe in,
        # and they overlap: both carry `premise`. `acts` is what separates them —
        # a list of act briefs in a rundown, an integer count in a brief.
        is_rundown = "rundown" not in parsed and isinstance(parsed.get("acts"), list)
        if is_rundown:
            # A top-level "run_id" in a rundown file is caller intent, and losing
            # it strands paid audio under a minted id that only ever appeared on
            # stderr. Lift it out before the rundown is validated (Rundown has no
            # such field) and let it seed the brief below.
            lifted_run_id = parsed.pop("run_id", None)
            payload = {"rundown": parsed}
            # Anything present is passed through, including the wrong type and
            # the empty string: `RunId` rejects those as a usage error, which is
            # the whole point — dropping a malformed run id silently is the
            # defect being fixed, and "" is malformed rather than absent.
            if lifted_run_id is not None:
                payload["run_id"] = lifted_run_id
        else:
            payload = parsed
    if premise is not None:
        payload["premise"] = read_content_arg(premise, "--premise")
    if hosts:
        payload["hosts"] = [_parse_host(h) for h in hosts]

    for key, value in (
        ("acts", acts),
        ("target_minutes", target_minutes),
        ("title", title),
        ("style", style),
        ("model", model),
        ("live_mode", live_mode),
        ("planner_model", planner_model),
        ("turn_seconds", turn_seconds),
        ("turn_tokens", turn_tokens),
        ("max_cost_usd", max_cost),
        ("max_concurrent_sessions", max_sessions),
        ("act_gap_ms", act_gap),
        ("output_format", output_format),
        ("output_bitrate", bitrate),
    ):
        if value is not None:
            payload[key] = value

    # Flags, unlike the options above, always carry a value the user can see in
    # --help, so passing them through unconditionally is honest intent.
    payload["stems"] = stems
    payload["qc"] = qc
    payload["qc_retry"] = qc_retry
    payload["dry_run"] = dry_run
    # `--run-id` beating a BRIEF's own id is a documented override. Disagreeing
    # with the run being RESUMED is not an override, it is two answers to "which
    # run is this?", and silently picking one is how the stranded-audio defect
    # happened. Checked against the resolved payload, so a BRIEF carrying
    # `resume: true` counts the same as the flag.
    resume_target = resume_id or (payload.get("run_id") if payload.get("resume") else None)
    if resume_target:
        conflicting = sorted(
            {i for i in (run_id_opt, payload.get("run_id")) if isinstance(i, str) and i and i != resume_target}
        )
        if conflicting:
            raise CLIError(
                "usage",
                f"{', '.join(repr(i) for i in conflicting)} names a different run than the one being "
                f"resumed ({resume_target!r}); a resume already carries the id of the run to continue",
                exit_code=EXIT_USAGE,
            )
    if run_id_opt:
        # Explicit flag beats a run_id lifted from the BRIEF.
        payload["run_id"] = run_id_opt
    if resume_id:
        payload["resume"] = True
        payload["run_id"] = resume_id

    try:
        simulation = sim.SimulationBrief.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 — pydantic validation is a usage error here
        raise CLIError("usage", f"BRIEF is not a valid simulation request: {exc}", exit_code=EXIT_USAGE) from exc

    if not simulation.premise.strip() and simulation.rundown is None and not simulation.resume:
        raise CLIError(
            "usage",
            "nothing to record: pass a rundown/brief, --premise, or --resume RUN_ID",
            exit_code=EXIT_USAGE,
        )

    started = time.monotonic()
    progress = _progress_printer(state.quiet)

    if dry_run:
        # No output plan and no storage override: a dry run must not create
        # directories or touch the media dir at all.
        result = await sim.simulate_podcast(simulation, on_progress=progress)
        _note_dry_run(result, state.quiet)
        emit(success_envelope("podcast.simulate", result.model_dump(mode="json"), elapsed_s=time.monotonic() - started))
        return 0

    session = PathSession()
    plan = plan_output(session, output, "audio", quiet=state.quiet)
    install_overrides(session)
    if plan.filename is not None:
        simulation = simulation.model_copy(update={"filename": plan.filename})

    # Print the run id before anything is recorded: if this is interrupted, that
    # id is the difference between resuming and paying twice.
    run_id = simulation.run_id or sim.new_run_id()
    simulation = simulation.model_copy(update={"run_id": run_id})
    if not state.quiet:
        note(f"run {run_id} — resume with: sanzaru podcast simulate --resume {run_id}")

    try:
        result = await sim.simulate_podcast(simulation, on_progress=progress)
    except Exception as raised:  # noqa: BLE001 — reclassified below, never swallowed
        # Acts record inside an anyio task group, so the ceiling arrives wrapped
        # in an ExceptionGroup — and if several acts trip it in the same
        # scheduling window, one error per act.
        ceiling = find_in_group(raised, CostCeilingError)
        if ceiling is not None and isinstance(ceiling, UnpricedModelError):
            # Not "ceiling reached" but "ceiling could not count": a raised
            # --max-cost changes nothing, the model still has no price on the
            # next turn. The remedy is the price variable, then a plain resume.
            resume_command = f"sanzaru podcast simulate --resume {run_id}"
            raise CLIError(
                "cost_limit",
                f"{ceiling} — {len(ceiling.completed_acts)} act(s) checkpointed and safe. Raising --max-cost "
                f"cannot help; set {ceiling.price_env} (text_in,cached_text_in,audio_in,cached_audio_in,"
                f"audio_out,text_out per 1M tokens, optionally ,per_minute) and then resume: {resume_command}",
                exit_code=EXIT_PARTIAL,
                resume=resume_command,
                extra={
                    "spent_usd": round(ceiling.spent_usd, 4),
                    "limit_usd": ceiling.limit_usd,
                    "suggested_limit_usd": None,
                    "unpriced_model": ceiling.model,
                    "price_env": ceiling.price_env,
                    "completed_acts": ceiling.completed_acts,
                    "run_id": run_id,
                },
            ) from ceiling
        if ceiling is None:
            # Any other failure — a stalled turn, a dropped session — still
            # leaves the finished acts checkpointed. The run id is the only way
            # back to them, so it goes in the envelope rather than in a stderr
            # line the caller has already scrolled past.
            other = _classify(raised)
            other.resume = f"sanzaru podcast simulate --resume {run_id}"
            other.extra = {**(other.extra or {}), "run_id": run_id}
            raise other from raised
        # A resumed run restores this ceiling from the manifest and replays the
        # spend already on disk against it, so a bare `--resume` would abort at
        # the same total having paid to re-record the same acts. The command we
        # print has to be one that can actually finish.
        resume_command = f"sanzaru podcast simulate --resume {run_id}"
        if ceiling.suggested_limit_usd is not None:
            resume_command += f" --max-cost {ceiling.suggested_limit_usd:g}"
        raise CLIError(
            "cost_limit",
            f"{ceiling} — {len(ceiling.completed_acts)} act(s) checkpointed and safe. The run's ceiling is "
            f"restored on resume, so raise it to finish: {resume_command}",
            exit_code=EXIT_PARTIAL,
            resume=resume_command,
            extra={
                "spent_usd": round(ceiling.spent_usd, 4),
                "limit_usd": ceiling.limit_usd,
                "suggested_limit_usd": ceiling.suggested_limit_usd,
                "completed_acts": ceiling.completed_acts,
                "run_id": run_id,
            },
        ) from ceiling

    final_path = await finalize_output(session, plan, result.output_file)
    envelope_payload: dict[str, object] = result.model_dump(mode="json")
    envelope_payload["file"] = {"path": final_path}
    reconcile_output_name(envelope_payload, final_path)
    _note_result(result, state.quiet)
    emit(success_envelope("podcast.simulate", envelope_payload, elapsed_s=time.monotonic() - started))
    return 0


def _note_verification(result: PodcastResult, quiet: bool) -> None:
    """Say on stderr what verification found; the envelope carries the detail."""
    if quiet or result.verified is None:
        return
    if result.verified:
        note(f"verified: all {result.segment_count} segments present in the audio")
        if result.verify_retries:
            note(f"  ({result.verify_retries} re-rendered to get there)")
        return

    # Two different failures, and collapsing them is what made the old line
    # wrong: a segment nobody could transcribe is unknown, not found-missing.
    # It also keeps `not v.ok` from reporting "0 of N NOT found" on a run whose
    # only problem was that verification could not run.
    unresolved = [v for v in result.segment_verdicts if not v.ok]
    unchecked = [v for v in result.segment_verdicts if not v.checked]
    if unresolved:
        note(f"verified: {len(unresolved)} of {result.segment_count} segments NOT found after a retry")
        for verdict in unresolved:
            note(
                f"  segment {verdict.index + 1} ({verdict.speaker}): {verdict.reason}, similarity {verdict.similarity}"
            )
        note("  a segment that fails twice wants its tail rewritten into a longer sentence, not another render")
    if unchecked:
        note(f"NOT verified: {len(unchecked)} of {result.segment_count} segments could not be checked")
        for verdict in unchecked:
            note(f"  segment {verdict.index + 1} ({verdict.speaker}): {verdict.reason}")
        note("  the episode was written, but nothing confirms these segments are in it")


def _note_dry_run(result: SimulatedPodcastResult, quiet: bool) -> None:
    """Human-readable projection on stderr; the envelope carries the numbers."""
    if quiet:
        return
    # "planned turns" was true when max_turns was a hard stop; an act now extends
    # past it to reach its target, and the dry run is where a caller calibrates
    # --max-cost. Both counts are the extended ceiling (#50) — the planned number
    # is still in `result.rundown`, which the dry run returns in full.
    planned = {act.id: act.max_turns for act in result.rundown.acts} if result.rundown else {}

    note(f"dry run — {result.title!r}: {len(result.acts)} acts, up to {result.turn_count} turns")
    for act in result.acts:
        budget = planned.get(act.act_id)
        shape = f"{budget} planned, up to {act.turns}" if budget is not None else f"up to {act.turns}"
        note(f"  {act.act_id}: {act.title!r} — {act.seconds:.0f}s, {shape} turns")
    usage = result.cost.usage
    if usage.live_seconds:
        # Duration-billed (gpt-live): every host's session runs the whole act.
        note(
            f"projected ~{result.duration_seconds / 60:.0f} min audio, "
            f"~{usage.live_seconds / 60:.0f} billable session-minutes across all hosts"
        )
    else:
        note(
            f"projected ~{result.duration_seconds / 60:.0f} min audio, "
            f"{usage.input_tokens:,} input / {usage.output_tokens:,} output tokens"
        )
    if result.cost.usd is not None:
        # Projected from rates measured in a live spike, not from a price quote.
        note(f"projected cost ~${result.cost.usd:.2f} (estimate, not a quote)")
    else:
        unpriced = ", ".join(result.cost.unpriced_models)
        note(f"no price known for {unpriced or 'this model'} — set SANZARU_REALTIME_PRICE_* to estimate cost")
        if result.cost.limit_usd is not None:
            # The dry run projects regardless; the recording will not. Say so
            # here, where it is free to learn, rather than at exit 2 later.
            note(
                f"--max-cost {result.cost.limit_usd:g} cannot be enforced over an unpriced model: recording "
                "with it will be refused (exit 2) until the price is set, or run without a ceiling"
            )
    note("nothing was recorded; drop --dry-run to record")


def _note_result(result: SimulatedPodcastResult, quiet: bool) -> None:
    """One line per fact on stderr; the envelope carries the detail."""
    if quiet:
        return
    note(
        f"episode {result.run_id}: {len(result.acts)} acts, {result.turn_count} turns, "
        f"{result.duration_seconds / 60:.1f} min"
    )
    truncated = sum(act.truncated_turns for act in result.acts)
    if truncated:
        note(f"{truncated} turn(s) hit the token cap and were cut short — raise --turn-tokens")
    if result.cost.usd is not None:
        note(f"spend ${result.cost.usd:.2f}")
    if result.stems:
        note(f"stems: {', '.join(result.stems.values())}")
    if result.qc is not None:
        if result.qc.flagged_acts:
            note(
                f"qc {result.qc.verdict}: {', '.join(result.qc.flagged_acts)} — "
                "see result.qc for why (--qc-retry re-records just those)"
            )
        else:
            note(f"qc {result.qc.verdict}")
