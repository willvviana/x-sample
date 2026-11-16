"""Command interpreter, first slice of ADR-0015: a deterministic grammar, no language model.

Text becomes typed steps for the tool registry (`tools.py`), or an explanation of why a request
cannot be done. Nothing here executes anything or reads audio. A request that is not understood
is never guessed at: it is reported as not understood, with what is supported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from xsample.project.model import Clip, Project, Track

MAX_DB = 12.0  # the engine's gain limit is 4.0 (about +12.04 dB)
MIN_DB = -60.0  # shown as silence by the mixer; below this use mute
DEFAULT_STEP_DB = 3.0


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    params: dict[str, Any]
    summary: str  # what the step will do, in words, built from resolved names and samples


class Unsupported(BaseModel):
    text: str
    reason: str


class Plan(BaseModel):
    interpreter: str = "deterministic grammar (no language model)"
    steps: list[Step] = []
    unsupported: list[Unsupported] = []
    clarification: str | None = None


@dataclass(frozen=True)
class Context:
    """What the user is pointing at in the editor."""

    playhead: int = 0
    clip_id: str | None = None
    selection: tuple[str, int, int] | None = None  # track id, start, end


class _Clarify(Exception):
    """The request is understood but ambiguous or points at nothing."""


class _Refuse(Exception):
    """The request is understood and cannot be done as asked."""


# --- what is not built, said plainly ----------------------------------------------------------

NOT_BUILT: tuple[tuple[str, str], ...] = (
    (
        r"\b(separate|isolate|extract|split out|remove)\b.*"
        r"\b(vocals?|voice|drums?|bass|guitar|piano|instruments?|stems?)\b",
        "Stem separation is not available: no separation model with cleared rights is "
        "installed (docs/SEPARATION_LICENSES.md). The built-in test double is not a separator.",
    ),
    (
        r"\b(generate|compose|write|create|make)\b.*"
        r"\b(song|music|beat|melody|track from|intro|outro|instrumental)\b|text.to.music",
        "This wording was not understood as a generation request. Use the Create page, or say "
        "for example 'generate a 30 second cinematic piece with piano and strings'.",
    ),
    (
        r"\b(genre|style|r&b|rnb|jazz|rock|hip.?hop|lo.?fi|techno|house|reggae|country)\b",
        "This wording was not understood as a transformation. Say for example 'turn this "
        "recording into R&B', or use Transform in the AI panel.",
    ),
    (
        r"\b(vocals?|singer|voice|lyrics?|sing|rap)\b",
        "This wording was not understood as a vocal request. Say for example 'add a female "
        "singing voice' or 'generate romantic lyrics', or use Vocals in the AI panel. Editing "
        "an existing vocal in place is not available (it needs stem separation).",
    ),
    (
        r"\b(analy[sz]e|detect)\b|\bwhat(?:'s| is| are) the (key|tempo|bpm|chords?)\b",
        "Analysis from a command is not built. Use the Analysis panel.",
    ),
    (
        r"\b(tempo|bpm|faster|slower|speed|stretch|half.?time|double.?time)\b",
        "Changing tempo needs time-stretching, which is not built.",
    ),
    (
        r"\b(key|transpose|pitch|semitones?|octave)\b",
        "Changing key or pitch needs pitch-shifting, which is not built.",
    ),
    (
        r"\b(reverb|delay|echo|eq|equali[sz]e|compress|limiter|effects?|fade|crossfade|master"
        r"|normali[sz]e|pan)\b",
        "Effects, fades, panning and mastering are not built.",
    ),
    (
        r"\b(replace|add|swap)\b.*\b(guitar|piano|violin|strings|synth|drums?|bass|instrument"
        r"|harmony|harmonies|chords?)\b",
        "This wording was not understood as an instrument request. Say for example 'add "
        "piano' or 'add a violin melody', or use Instrument in the AI panel.",
    ),
    (
        r"\b(export|bounce|render|save as|download)\b",
        "Exporting from a command is not built. Select a range and use Export selection.",
    ),
    (
        r"\b(import|record|open|load)\b",
        "Importing and recording from a command are not built. Use Import or the Recorder.",
    ),
)

SUPPORTED = (
    "mute, unmute, solo or unsolo tracks; set or change a track's gain in dB; add, rename or "
    "remove a track; split, trim, move, remove or unlink the selected clip; undo and redo"
)


# --- small parsers ------------------------------------------------------------------------------

_NUM = r"[+\-]?\d+(?:\.\d+)?"


def _number(text: str) -> float:
    return float(text)


def parse_time(text: str, rate: int, ctx: Context) -> int | None:
    """A timeline position in samples: 'playhead', 'start', '1:23.5', '83 s', '250 ms',
    '44100 samples' or a bare number of seconds."""
    t = text.strip().lower().removeprefix("the ").strip()
    if t in {"playhead", "here", "cursor", "current position"}:
        return ctx.playhead
    if t in {"start", "beginning", "zero", "0"}:
        return 0
    m = re.fullmatch(r"(\d+):(\d{1,2}(?:\.\d+)?)", t)
    if m:
        return round((int(m.group(1)) * 60 + float(m.group(2))) * rate)
    return parse_duration(t, rate)


def parse_duration(text: str, rate: int) -> int | None:
    t = text.strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|ms|milliseconds?|samples?)?", t)
    if not m:
        return None
    value, unit = float(m.group(1)), m.group(2) or "s"
    if unit.startswith("sample"):
        return round(value) if value == int(value) else None
    if unit in {"ms", "millisecond", "milliseconds"}:
        return round(value * rate / 1000)
    return round(value * rate)


def _seconds(samples: int, rate: int) -> str:
    return f"{samples / rate:.3f} s (sample {samples})"


def _names(tracks: list[Track]) -> str:
    return ", ".join(f"'{t.name}'" for t in tracks)


def _stem_tracks(p: Project) -> list[Track]:
    derived = {s.id for s in p.sources if s.derived is not None}
    ids = {c.track_id for c in p.clips if c.source_id in derived}
    return [t for t in p.tracks if t.id in ids]


def _context_clip(p: Project, ctx: Context) -> Clip | None:
    if ctx.selection is not None:
        track, start, end = ctx.selection
        for c in p.clips:
            if c.track_id == track and c.timeline_start <= start and end <= c.timeline_end:
                return c
    if ctx.clip_id is not None:
        return next((c for c in p.clips if c.id == ctx.clip_id), None)
    return None


def resolve_tracks(p: Project, phrase: str, ctx: Context) -> list[Track]:
    """The tracks a phrase names. Raises `_Clarify` when it names none or is ambiguous."""
    if not p.tracks:
        raise _Clarify("The project has no tracks yet.")
    text = re.sub(r"\s+", " ", phrase.strip().strip("'\"")).strip()
    low = re.sub(r"^(the|track|tracks) ", "", text.lower())
    low = re.sub(r" (track|tracks)$", "", low).strip()
    if low in {"all", "everything", "every", "all the", "all of them", "them all"}:
        return list(p.tracks)
    if low in {"stems", "all stems", "the stems", "stem"}:
        found = _stem_tracks(p)
        if not found:
            raise _Clarify("There are no stem tracks on the timeline.")
        return found
    if low in {"it", "this", "this one", "selected", "the selected", "that"}:
        clip = _context_clip(p, ctx)
        if clip is None:
            raise _Clarify("Select a clip first, or name the track.")
        return [t for t in p.tracks if t.id == clip.track_id]
    m = re.fullmatch(r"(?:number |#)?(\d+)", low)
    if m:
        index = int(m.group(1))
        if not 1 <= index <= len(p.tracks):
            raise _Clarify(f"There is no track {index}; the project has {len(p.tracks)} tracks.")
        return [p.tracks[index - 1]]
    exact = [t for t in p.tracks if t.name.lower() == text.lower() or t.name.lower() == low]
    if len(exact) == 1:
        return exact
    if len(exact) > 1:
        raise _Clarify(
            f"{len(exact)} tracks are called '{text}'. "
            "Say 'track N' with its position (1 is the top)."
        )
    partial = [t for t in p.tracks if low and low in t.name.lower()]
    if len(partial) == 1:
        return partial
    if len(partial) > 1:
        raise _Clarify(f"Which track do you mean by '{text}': {_names(partial)}?")
    parts = [x for x in re.split(r"\s*(?:,|&|\band\b)\s*", text) if x]
    if len(parts) > 1:
        out: list[Track] = []
        for part in parts:
            for t in resolve_tracks(p, part, ctx):
                if t.id not in {o.id for o in out}:
                    out.append(t)
        return out
    raise _Clarify(f"There is no track called '{text}'. Tracks: {_names(list(p.tracks))}.")


def resolve_clip(p: Project, phrase: str | None, ctx: Context, at: int | None = None) -> Clip:
    """The clip a phrase names: the selected clip, or the only clip (or the clip at `at`) of a
    named track."""
    low = (phrase or "").strip().lower()
    low = re.sub(r"^(the|this|that|selected|current) ", "", low).strip()
    if low in {"", "clip", "it", "this", "selection", "selected clip", "one"}:
        clip = _context_clip(p, ctx)
        if clip is None:
            raise _Clarify("Select a clip first (click it on the timeline), or name its track.")
        return clip
    (track,) = _one(resolve_tracks(p, re.sub(r"^clip (on|of|in) ", "", low), ctx), phrase or "")
    clips = [c for c in p.clips if c.track_id == track.id]
    if at is not None:
        inside = [c for c in clips if c.timeline_start < at < c.timeline_end]
        if len(inside) == 1:
            return inside[0]
    if len(clips) == 1:
        return clips[0]
    if not clips:
        raise _Clarify(f"Track '{track.name}' has no clip.")
    raise _Clarify(
        f"Track '{track.name}' has {len(clips)} clips. Click the one you mean, then repeat."
    )


def _one(tracks: list[Track], phrase: str) -> list[Track]:
    if len(tracks) != 1:
        raise _Clarify(f"'{phrase}' names {len(tracks)} tracks; this needs exactly one.")
    return tracks


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _gain_to_db(gain: float) -> float:
    import math

    return 20.0 * math.log10(gain) if gain > 0 else float("-inf")


# --- clauses ------------------------------------------------------------------------------------


def _clause(p: Project, text: str, ctx: Context) -> list[Step]:
    rate = p.sample_rate
    t = re.sub(r"\s+", " ", text.strip()).rstrip(".!")
    t = re.sub(r"^(please|can you|could you|now|and|then|also)\s+", "", t, flags=re.I)
    low = t.lower()

    if re.fullmatch(r"undo(?: that| it| the last (?:edit|change|step))?", low):
        return [Step(tool="history.undo", params={}, summary="Undo the last edit")]
    if re.fullmatch(r"redo(?: that| it)?", low):
        return [Step(tool="history.redo", params={}, summary="Redo the edit that was undone")]

    m = re.fullmatch(r"(un)?(mute|solo) (.+)", t, flags=re.I)
    if m:
        on = m.group(1) is None
        what = m.group(2).lower()
        tracks = resolve_tracks(p, m.group(3), ctx)
        word = {("mute", True): "Mute", ("mute", False): "Unmute"}.get(
            (what, on), "Solo" if on else "Unsolo"
        )
        return [
            Step(
                tool=f"track.{what}",
                params={"track_ids": [x.id for x in tracks], "on": on},
                summary=f"{word} {_names(tracks)}",
            )
        ]

    m = re.fullmatch(
        r"(?:set|change|put) (?:the )?(?:gain|volume|level) (?:of|for|on) (.+?) (?:to|at) "
        rf"({_NUM}) ?db",
        t,
        flags=re.I,
    ) or re.fullmatch(rf"set (.+?) (?:to|at) ({_NUM}) ?db", t, flags=re.I)
    if m:
        tracks = resolve_tracks(p, m.group(1), ctx)
        db = _number(m.group(2))
        if not MIN_DB <= db <= MAX_DB:
            raise _Refuse(
                f"Gain must be between {MIN_DB:.0f} and +{MAX_DB:.0f} dB; use mute for silence."
            )
        return [
            Step(
                tool="track.gain",
                params={"track_ids": [x.id for x in tracks], "gain": _db_to_gain(db)},
                summary=f"Set the gain of {_names(tracks)} to {db:+.1f} dB",
            )
        ]

    m = (
        re.fullmatch(
            rf"(?:turn|bring|make|raise|lower|boost) (.+?) (up|down|louder|quieter|softer)"
            rf"(?: by ({_NUM}) ?db)?",
            t,
            flags=re.I,
        )
        or re.fullmatch(rf"(?:turn|bring) (up|down) (.+?)(?: by ({_NUM}) ?db)?", t, flags=re.I)
        or re.fullmatch(rf"(raise|lower|boost) (.+?)(?: by ({_NUM}) ?db)?", t, flags=re.I)
    )
    if m:
        a, b, amount = m.group(1), m.group(2), m.group(3)
        if a.lower() in {"up", "down", "raise", "lower", "boost"}:
            direction, phrase = a.lower(), b
        else:
            phrase, direction = a, b.lower()
        sign = 1.0 if direction in {"up", "louder", "raise", "boost"} else -1.0
        delta = sign * abs(_number(amount)) if amount else sign * DEFAULT_STEP_DB
        tracks = resolve_tracks(p, phrase, ctx)
        steps: list[Step] = []
        for track in tracks:
            if track.gain <= 0:
                raise _Refuse(f"'{track.name}' is at zero gain; set its gain in dB instead.")
            target = _gain_to_db(track.gain) + delta
            if target > MAX_DB + 0.05:
                raise _Refuse(
                    f"'{track.name}' would be at {target:+.1f} dB; the limit is +{MAX_DB:.0f} dB."
                )
            target = min(target, MAX_DB)
            steps.append(
                Step(
                    tool="track.gain",
                    params={"track_ids": [track.id], "gain": _db_to_gain(target)},
                    summary=(
                        f"Change the gain of '{track.name}' by {delta:+.1f} dB, to {target:+.1f} dB"
                    ),
                )
            )
        return steps

    m = re.fullmatch(r"rename (?:the )?(?:track )?(.+?) (?:to|as) (.+)", t, flags=re.I)
    if m:
        (track,) = _one(resolve_tracks(p, m.group(1), ctx), m.group(1))
        name = m.group(2).strip().strip("'\"")[:120]
        if not name:
            raise _Clarify("What should the track be called?")
        return [
            Step(
                tool="track.rename",
                params={"track_id": track.id, "name": name},
                summary=f"Rename '{track.name}' to '{name}'",
            )
        ]

    m = re.fullmatch(
        r"(?:add|create|make) (?:a |an )?(?:new )?(?:empty )?track(?: (?:called|named) (.+))?",
        t,
        flags=re.I,
    )
    if m:
        name = (m.group(1) or "").strip().strip("'\"")[:120]
        return [
            Step(
                tool="track.add",
                params={"name": name or None},
                summary=f"Add an empty track called '{name}'" if name else "Add an empty track",
            )
        ]

    m = re.fullmatch(r"(?:remove|delete) (?:the )?track (.+)", t, flags=re.I)
    if m:
        (track,) = _one(resolve_tracks(p, m.group(1), ctx), m.group(1))
        count = sum(1 for c in p.clips if c.track_id == track.id)
        return [
            Step(
                tool="track.remove",
                params={"track_id": track.id},
                summary=(
                    f"Remove track '{track.name}' and its {count} clip(s) from the timeline "
                    "(audio files are kept)"
                ),
            )
        ]

    m = None
    if not re.search(r"\b(out|off)\b", low):
        m = re.fullmatch(r"(?:split|cut) (?:(.+) )?(?:at|@) (.+)", t, flags=re.I) or re.fullmatch(
            r"(?:split|cut)(?: (.+))?()", t, flags=re.I
        )
    if m:
        phrase, where = m.group(1), m.group(2)
        if phrase and phrase.lower() in {"here", "now"}:
            phrase = None
        at = parse_time(where, rate, ctx) if where else ctx.playhead
        if at is None:
            raise _Clarify(f"'{where}' is not a position. Use seconds, m:ss or 'playhead'.")
        clip = resolve_clip(p, phrase, ctx, at)
        if not clip.timeline_start < at < clip.timeline_end:
            raise _Refuse(
                f"{_seconds(at, rate)} is not inside the clip "
                f"({_seconds(clip.timeline_start, rate)} to {_seconds(clip.timeline_end, rate)})."
            )
        return [
            Step(
                tool="clip.split",
                params={"clip_id": clip.id, "at": at},
                summary=f"Split the clip (and clips linked to it) at {_seconds(at, rate)}",
            )
        ]

    m = re.fullmatch(r"(?:trim|crop)(?: (.+?))? to (?:the |my )?selection", t, flags=re.I)
    if m:
        if ctx.selection is None:
            raise _Clarify("Drag on a clip to select the range to keep, then repeat.")
        _track, start, end = ctx.selection
        clip = resolve_clip(p, m.group(1), ctx)
        return [_trim(clip, start, end, rate)]
    m = re.fullmatch(
        r"(?:trim|crop|keep)(?: (.+?))? (?:to|from) (.+?) (?:to|-|until|till) (.+)",
        t,
        flags=re.I,
    )
    if m:
        start_s, end_s = parse_time(m.group(2), rate, ctx), parse_time(m.group(3), rate, ctx)
        if start_s is None or end_s is None or end_s <= start_s:
            raise _Clarify(
                "Give the range to keep as two positions, for example 'from 1.5 s to 4 s'."
            )
        clip = resolve_clip(p, m.group(1), ctx)
        return [_trim(clip, start_s, end_s, rate)]

    m = re.fullmatch(
        r"(?:move|shift|nudge)(?: (.+?))? (later|earlier|forward|forwards|back|backward|backwards"
        r"|right|left) by (.+)",
        t,
        flags=re.I,
    )
    if m:
        amount_s = parse_duration(m.group(3), rate)
        if amount_s is None or amount_s <= 0:
            raise _Clarify(f"'{m.group(3)}' is not a duration. Use seconds, ms or samples.")
        clip = resolve_clip(p, m.group(1), ctx)
        sign_i = 1 if m.group(2).lower() in {"later", "forward", "forwards", "right"} else -1
        target_s = clip.timeline_start + sign_i * amount_s
        if target_s < 0:
            raise _Refuse("The clip would start before time zero.")
        return [_move(clip, target_s, rate)]
    m = re.fullmatch(r"(?:move|shift)(?: (.+?))? to (.+)", t, flags=re.I)
    if m:
        at = parse_time(m.group(2), rate, ctx)
        if at is None:
            raise _Clarify(f"'{m.group(2)}' is not a position. Use seconds, m:ss or 'playhead'.")
        return [_move(resolve_clip(p, m.group(1), ctx), at, rate)]

    if re.fullmatch(r"(?:delete|remove) (?:the |this )?(?:selected )?clip", low):
        clip = resolve_clip(p, None, ctx)
        return [
            Step(
                tool="clip.delete",
                params={"clip_id": clip.id},
                summary="Remove the selected clip from the timeline (its audio is kept)",
            )
        ]

    if re.fullmatch(r"unlink(?: (?:the |this )?(?:clips?|stems?|it))?", low):
        clip = resolve_clip(p, None, ctx)
        if clip.link_id is None:
            raise _Refuse("The selected clip is not linked.")
        return [
            Step(
                tool="clip.unlink",
                params={"clip_id": clip.id},
                summary="Unlink the selected clip and the clips linked to it",
            )
        ]

    for pattern, reason in NOT_BUILT:
        if re.search(pattern, low):
            raise _Refuse(reason)
    raise _Refuse(f"Not understood. Commands that work: {SUPPORTED}.")


def _trim(clip: Clip, start: int, end: int, rate: int) -> Step:
    if not clip.timeline_start <= start < end <= clip.timeline_end:
        raise _Refuse(
            f"The range must lie inside the clip ({_seconds(clip.timeline_start, rate)} to "
            f"{_seconds(clip.timeline_end, rate)})."
        )
    return Step(
        tool="clip.trim",
        params={"clip_id": clip.id, "start": start, "end": end},
        summary=(
            f"Trim the clip (and clips linked to it) to {_seconds(start, rate)} - "
            f"{_seconds(end, rate)}"
        ),
    )


def _move(clip: Clip, at: int, rate: int) -> Step:
    return Step(
        tool="clip.move",
        params={"clip_id": clip.id, "timeline_start": at},
        summary=f"Move the clip (and clips linked to it) to start at {_seconds(at, rate)}",
    )


def interpret(p: Project, text: str, ctx: Context) -> Plan:
    """Turn a request into a plan. Each clause is judged on its own; nothing is executed."""
    plan = Plan()
    clauses = [
        c.strip()
        for c in re.split(r"\s*(?:;|\n|,?\s*\band then\b|,?\s*\bthen\b|\.\s+)\s*", text)
        if c.strip(" .")
    ]
    for clause in clauses:
        try:
            plan.steps.extend(_clause(p, clause, ctx))
        except _Clarify as exc:
            plan.clarification = str(exc)
            plan.steps = []
            break
        except _Refuse as exc:
            plan.unsupported.append(Unsupported(text=clause, reason=str(exc)))
    if any(s.tool.startswith("history.") for s in plan.steps) and len(plan.steps) > 1:
        plan.steps = []
        plan.clarification = "Undo and redo run on their own. Send them as a separate command."
    if plan.unsupported:
        # A request is done as a whole or not at all: the user decides after reading why.
        plan.steps = []
    return plan
