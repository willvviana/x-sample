"""From a request in plain language to a checked plan of X-Sample actions (ADR-0028).

The language model sees the project (tracks, mix, clips, the composition and its sections) and
a fixed list of actions. Its output is constrained to a JSON schema built here for the open
project: action names are constants, track, section and instrument names are enumerations of
what exists, and numbers have the engine's ranges. The model can therefore only *propose*
actions from this list; `resolve` checks every one again against the project, turns names
into ids and units into samples, and produces a plan the user reviews before it runs.

Edits run through the assistant tool registry (`tools.py`: one `ProjectService.edit`, one
undo step). Generation and export are jobs started through the same functions as the
Editor's buttons; generation produces takes the user listens to and accepts.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from xsample.assistant import tools
from xsample.generation import composer, songwriting
from xsample.project import ops
from xsample.project.model import Effects, Project

MAX_ACTIONS = 8
INSTRUMENTS = list(composer.INSTRUMENTS)
CONSEQUENTIAL = {"remove_track", "delete_clip", "replace_instrument", "export"}


@dataclass(frozen=True)
class Composition:
    """A composition in the project, as the generation routes list it."""

    composition_id: str
    title: str
    key: str | None
    bpm: float | None
    sections: list[dict[str, Any]]
    parts: list[dict[str, Any]]  # source_id, slug, name, track_ids
    available: list[str]


@dataclass
class Context:
    playhead: int = 0
    selection: tuple[str, int, int] | None = None
    compositions: list[Composition] = field(default_factory=list)
    history: list[tuple[str, str]] = field(default_factory=list)  # (request, answer JSON)
    request: str = ""  # the user's words, for checks the schema cannot express


# --- what the model may say -----------------------------------------------------------------

_NUM = {"type": "number"}


def _obj(action: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"action": {"const": action}, **props},
        "required": ["action", *required],
        "additionalProperties": False,
    }


def _range(lo: float, hi: float, integer: bool = False) -> dict[str, Any]:
    return {"type": "integer" if integer else "number", "minimum": lo, "maximum": hi}


# Words added to the singer's caption for a delivery (the model follows them loosely; nothing
# guarantees how a take sounds).
DELIVERY = {
    "natural": "",
    "soft": "soft, gentle and intimate delivery, breathy, quiet dynamics",
    "powerful": "powerful, full-voiced delivery, strong dynamics",
}

ACTIONS_HELP: dict[str, str] = {
    "set_gain": "set a track's volume in dB (0 = unchanged level, -6 = half as loud)",
    "change_gain": "make a track louder (+dB) or quieter (-dB) than it is now",
    "set_pan": "pan a track: -100 full left, 0 centre, 100 full right",
    "mute": "mute (on=true) or unmute (on=false) a track",
    "solo": "solo (on=true) or unsolo a track",
    "set_effects": "change a track's effects; give only the settings to change. Percentages "
    "0-100 for reverb, reverb_size, delay and delay_repeats; dB for eq_*; compressor on/off",
    "effects_off": "switch every effect of a track off",
    "fade": "fade_in_s at the start and/or fade_out_s at the end of a track's audio; "
    "track 'all' fades every track (for example a new ending)",
    "clip_gain": "level of a track's clip in dB",
    "master_gain": "volume of the whole mix in dB",
    "rename_track": "rename a track",
    "remove_track": "remove a track and its clips (the audio files are kept)",
    "split": "cut a track's clip at a time in seconds",
    "move_clip": "move a track's clip so it starts at a time in seconds",
    "trim": "keep only start_s..end_s of a track's clip",
    "delete_clip": "remove the clip of a track at a time in seconds",
    "regenerate_part": "write a new version of a composition part (optionally only in the "
    "named sections); the result is a take to listen to and accept",
    "replace_instrument": "play a composition part with another instrument (a take)",
    "add_instrument": "add an instrument part to the composition (a take)",
    "write_lyrics": "write the lyrics of one section of the composition yourself: lines are "
    "short singable lines (4 to 8 lines of 5 to 9 words, rhyming when it fits)",
    "sing": "a voice sings the project's lyrics over the composition (a take). part lead: a "
    "new lead vocal (track 'Lead vocal'; delivery soft, natural or powerful). part harmonies: "
    "a harmony a third above or below the lead, written from the lead itself, only in the "
    "named sections (track 'Harmony'; needs a lead vocal). voice female, male or any",
    "arrange": "arrange the composition around the singer (mode vocal) or as written (mode "
    "instrumental); the notes, key and harmony stay. piano: softer or much_softer under the "
    "voice, as_written. violin: answer (short replies between sung phrases), sustain (soft "
    "held notes under the voice), silent (rests while the voice sings), as_written. "
    "singer_in_front: the instruments step back more while the voice sings. "
    "reduce_melody_sections: sections where the instruments' own melody is reduced. Give only "
    "what the user asked for; the rest keeps its current setting (a take)",
    "export": "export the whole mix as a file; master=true makes it -14 LUFS",
    "save": "save the project",
    "undo": "undo the last edit",
    "redo": "redo the last undone edit",
}


def schema(p: Project, ctx: Context) -> dict[str, Any]:
    """The JSON schema the model's output must follow, for this project."""
    # Tracks that exist, and the tracks a generation step of the plan can create, so a plan
    # can make a part and then edit it.
    future = {composer.INSTRUMENTS[i]["label"] for c in ctx.compositions for i in c.available}
    if ctx.compositions:
        future |= {"Lead vocal", "Harmony"}
    sung = [s["name"] for c in ctx.compositions for s in c.sections if s.get("sung")]
    lyric_sections = sorted(set(sung)) + (["Verse", "Chorus", "Bridge"] if sung else [])
    names = sorted({t.name for t in p.tracks} | {str(n) for n in future}) or ["(no tracks)"]
    track = {"enum": names}
    track_or_all = {"enum": [*names, "all"]}
    sections = sorted({s["name"] for c in ctx.compositions for s in c.sections}) or ["(none)"]
    instrument = {"enum": INSTRUMENTS}
    secs = _range(0, 3600)
    branches = [
        _obj("set_gain", {"track": track, "db": _range(-60, 12)}, ["track", "db"]),
        _obj("change_gain", {"track": track, "by_db": _range(-30, 12)}, ["track", "by_db"]),
        _obj("set_pan", {"track": track, "pan": _range(-100, 100, True)}, ["track", "pan"]),
        _obj("mute", {"track": track, "on": {"type": "boolean"}}, ["track", "on"]),
        _obj("solo", {"track": track, "on": {"type": "boolean"}}, ["track", "on"]),
        _obj(
            "set_effects",
            {
                "track": track,
                "reverb": _range(0, 100, True),
                "reverb_size": _range(0, 100, True),
                "delay": _range(0, 100, True),
                "delay_ms": _range(20, 2000, True),
                "delay_repeats": _range(0, 85, True),
                "eq_low_db": _range(-12, 12),
                "eq_mid_db": _range(-12, 12),
                "eq_high_db": _range(-12, 12),
                "compressor": {"type": "boolean"},
                "comp_threshold_db": _range(-48, 0),
                "comp_ratio": _range(1, 10),
            },
            ["track"],
        ),
        _obj("effects_off", {"track": track}, ["track"]),
        _obj(
            "fade",
            {"track": track_or_all, "fade_in_s": _range(0, 60), "fade_out_s": _range(0, 60)},
            ["track"],
        ),
        _obj("clip_gain", {"track": track, "db": _range(-60, 12)}, ["track", "db"]),
        _obj("master_gain", {"db": _range(-60, 12)}, ["db"]),
        _obj(
            "rename_track",
            {"track": track, "name": {"type": "string", "maxLength": 60}},
            ["track", "name"],
        ),
        _obj("remove_track", {"track": track}, ["track"]),
        _obj("split", {"track": track, "at_s": secs}, ["track", "at_s"]),
        _obj("move_clip", {"track": track, "to_s": secs}, ["track", "to_s"]),
        _obj(
            "trim", {"track": track, "start_s": secs, "end_s": secs}, ["track", "start_s", "end_s"]
        ),
        _obj("delete_clip", {"track": track, "at_s": secs}, ["track"]),
        _obj(
            "regenerate_part",
            {
                "track": track,
                "sections": {"type": "array", "items": {"enum": sections}, "maxItems": 8},
            },
            ["track"],
        ),
        _obj(
            "replace_instrument",
            {"track": track, "instrument": instrument},
            ["track", "instrument"],
        ),
        _obj("add_instrument", {"instrument": instrument}, ["instrument"]),
        _obj(
            "write_lyrics",
            {
                "section": {"enum": lyric_sections or ["(none)"]},
                "lines": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 80},
                    "minItems": 1,
                    "maxItems": 8,
                },
            },
            ["section", "lines"],
        ),
        _obj(
            "sing",
            {
                "part": {"enum": ["lead", "harmonies"]},
                "voice": {"enum": ["female", "male", "any"]},
                "delivery": {"enum": list(DELIVERY)},
                "harmony": {"enum": ["above", "below"]},
                "sections": {
                    "type": "array",
                    "items": {"enum": lyric_sections or ["(none)"]},
                    "maxItems": 8,
                },
            },
            ["part", "voice"],
        ),
        _obj(
            "arrange",
            {
                "mode": {"enum": ["vocal", "instrumental"]},
                "piano": {"enum": ["softer", "much_softer", "as_written"]},
                "violin": {"enum": ["answer", "sustain", "silent", "as_written"]},
                "singer_in_front": {"type": "boolean"},
                "reduce_melody_sections": {
                    "type": "array",
                    "items": {"enum": sections},
                    "maxItems": 8,
                },
            },
            ["mode"],
        ),
        _obj(
            "export",
            {"format": {"enum": ["wav", "flac", "mp3"]}, "master": {"type": "boolean"}},
            ["format", "master"],
        ),
        _obj("save", {}, []),
        _obj("undo", {}, []),
        _obj("redo", {}, []),
    ]
    return {
        "type": "object",
        "properties": {
            "reply": {"type": "string", "maxLength": 400},
            "actions": {"type": "array", "items": {"anyOf": branches}, "maxItems": MAX_ACTIONS},
        },
        "required": ["reply", "actions"],
        "additionalProperties": False,
    }


def _db(gain: float) -> str:
    return "silent" if gain <= 0 else f"{20 * math.log10(gain):+.1f} dB"


def describe_project(p: Project, ctx: Context) -> str:
    """What the model is told about the project: names, levels and times, never audio."""
    rate = p.sample_rate
    lines = [
        f"Project '{p.name}', length {ops.timeline_length(p) / rate:.1f} s, "
        f"master {_db(p.master.gain)}."
    ]
    for c in ctx.compositions:
        parts = ", ".join(f"{x['name']} (track '{_track_name(p, x)}')" for x in c.parts)
        lines.append(
            f"Composition '{c.title}' ({c.key}, {c.bpm:g} bpm): parts {parts}."
            if c.bpm
            else f"Composition '{c.title}': parts {parts}."
        )
        lines.append(
            "Sections: "
            + "; ".join(f"{s['name']} {s['start_s']:.0f}-{s['end_s']:.0f} s" for s in c.sections)
        )
        if c.available:
            lines.append("Instruments that can be added: " + ", ".join(c.available) + ".")
    lines.append("Tracks:")
    for t in p.tracks:
        fx = t.effects
        on = []
        if fx.reverb.mix > 0:
            on.append(f"reverb {round(fx.reverb.mix * 100)}%")
        if fx.delay.mix > 0:
            on.append(f"delay {round(fx.delay.mix * 100)}%")
        if fx.compressor.enabled:
            on.append("compressor")
        if any((fx.eq.low_db, fx.eq.mid_db, fx.eq.high_db)):
            on.append(f"eq {fx.eq.low_db:+g}/{fx.eq.mid_db:+g}/{fx.eq.high_db:+g} dB")
        clips = [c for c in p.clips if c.track_id == t.id]
        spans = ", ".join(
            f"{c.timeline_start / rate:.1f}-{c.timeline_end / rate:.1f} s"
            for c in sorted(clips, key=lambda c: c.timeline_start)[:4]
        )
        pan = (
            "centre"
            if t.pan == 0
            else f"{abs(round(t.pan * 100))}% {'left' if t.pan < 0 else 'right'}"
        )
        lines.append(
            f"- '{t.name}': {_db(t.gain)}, pan {pan}"
            + (", muted" if t.muted else "")
            + (", solo" if t.solo else "")
            + (f", effects: {', '.join(on)}" if on else ", no effects")
            + (f", clips at {spans}" if spans else ", no clips")
        )
    lines.append(f"Playhead at {ctx.playhead / rate:.1f} s.")
    if ctx.selection is not None:
        tid, a, b = ctx.selection
        name = next((t.name for t in p.tracks if t.id == tid), "?")
        lines.append(f"Selection: track '{name}', {a / rate:.1f}-{b / rate:.1f} s.")
    return "\n".join(lines)


def _track_name(p: Project, part: dict[str, Any]) -> str:
    ids = part.get("track_ids") or []
    return next((t.name for t in p.tracks if ids and t.id == ids[0]), part.get("name", "?"))


SYSTEM = """You are the mixing and arranging assistant inside X-Sample, a local music editor.
You change the open project only by returning actions from the list below, as JSON. You cannot
run programs, open files, browse, or do anything that is not in the list.

Rules:
- Use track, section and instrument names exactly as listed.
- Do only what the user asked. If something cannot be done with these actions, say so in
  "reply" and leave it out; never pretend.
- If the request is unclear (for example two tracks could be meant), ask in "reply" and
  return no actions.
- Decibels: "a bit" is about 2 dB, "noticeably" 4 dB, "a lot" 6 dB. Louder = change_gain
  with a positive by_db, quieter = negative.
- Reverb and delay amounts are percentages: subtle 15, moderate 30, a lot 50.
- "Change the ending" or "fade out the end" means fade with track "all" and fade_out_s.
- "Undo", "undo that", "go back" mean the undo action alone; "redo" the redo action.
- Sections have the piece's own names. A section the piece does not have (for example
  "chorus", "verse", "drop") is matched by role: chorus or drop = Climax (or the Main theme
  when there is no Climax), verse = Main theme, bridge = Development. Never use "Final
  chord" unless the user asks for the last chord. Say in "reply" which section you used.
- Generation actions (regenerate_part, replace_instrument, add_instrument) make a take. A
  plan may then edit the new part by its track name (an added flute is the track "Flute"):
  put those actions after the generation action.
- Singing: lyrics are written with write_lyrics (you write the lines), then sung with sing.
  "Harmonies", "backing vocals", "backing singers" or "choir" = sing with part "harmonies",
  never an instrument. "The vocal", "the voice", "the singer" = the track "Lead vocal".
  "Female"/"woman" = voice female, "male"/"man" = voice male. Only sing again what the user
  asks for: harmonies alone do not need a new lead when the track "Lead vocal" exists.
- Instruments and the singer together ("softer while I sing", "answer the singer", "keep
  the singer in front", "less melody in the chorus", "don't compete with the vocal"): one
  arrange action with mode vocal and only the settings asked for. "Back to the instrumental
  version" = arrange with mode instrumental. Never use change_gain for "while I sing": a
  track's gain changes the whole piece.
- To switch one effect off, set its amount to 0 with set_effects; effects_off only when the
  user asks for every effect of a track to be off.
- "Remove the echo from the vocals": set reverb and delay to 0 on the vocal tracks, and mute
  the track "Harmonies" if there is one (those backing vocals double the lead and sound like
  an echo). "Disable the harmonies": mute "Harmonies" and/or "Harmony". "More prominent"
  vocal: change_gain on "Lead vocal" by about +2 dB.
- "Keep the instruments unchanged": no action on an instrument track or part.
- "A softer delivery" or "more emotional" for the lead: sing part lead with delivery soft
  (or powerful). "Natural", "less robotic": you cannot promise how a voice sounds; say so
  in "reply" and offer what exists (sing again with another seed and delivery natural, set
  the vocal's reverb and delay to 0, mute "Harmonies").
- Lyrics inspired by Scripture (a psalm, a book): write original lines that carry the
  passage's meaning; never copy a Bible translation (a few words that every translation
  shares, such as "the Lord is my shepherd", at most). Say in "reply" that the lyrics are
  original and inspired by the passage. Passages and their themes: {passages}.
- "reply" is one or two short sentences saying what you will do (nothing has happened yet:
  the user confirms the plan first). Every change you mention must be in "actions".

Actions:
{actions}

"""

EXAMPLES: list[tuple[str, dict[str, Any]]] = [
    (
        "make the piano a bit quieter and pan the violin slightly left",
        {
            "reply": "Lowering the piano by 2 dB and panning the violin 25% left.",
            "actions": [
                {"action": "change_gain", "track": "Piano", "by_db": -2},
                {"action": "set_pan", "track": "Violin", "pan": -25},
            ],
        },
    ),
    (
        "add some reverb to the drums and export an mp3",
        {
            "reply": "Adding moderate reverb to the drums, then exporting a mastered MP3.",
            "actions": [
                {"action": "set_effects", "track": "Drums", "reverb": 30},
                {"action": "export", "format": "mp3", "master": True},
            ],
        },
    ),
    (
        "write a short verse about the sea and have a man sing it",
        {
            "reply": "Writing a four-line verse about the sea, then a male lead vocal sings it.",
            "actions": [
                {
                    "action": "write_lyrics",
                    "section": "Verse",
                    "lines": [
                        "Salt on the wind and the harbour lights",
                        "Waves keep the time through the summer nights",
                        "Every tide brings a song to shore",
                        "Calling me back to the sea once more",
                    ],
                },
                {"action": "sing", "part": "lead", "voice": "male"},
            ],
        },
    ),
]


def build_prompt(p: Project, ctx: Context, request: str) -> str:
    """A ChatML prompt for Qwen3 (the model's own chat format)."""
    actions = "\n".join(f"- {name}: {text}" for name, text in ACTIONS_HELP.items())
    examples = "\n".join(f"User: {q}\n{json.dumps(r)}" for q, r in EXAMPLES)
    system = (
        SYSTEM.format(
            actions=actions,
            passages="; ".join(f"{k}: {v['theme']}" for k, v in songwriting.PASSAGES.items()),
        )
        + "\nExamples:\n"
        + examples
        + "\n\nThe project now:\n"
        + describe_project(p, ctx)
    )
    turns = [f"<|im_start|>system\n{system}<|im_end|>"]
    for asked, answered in ctx.history[-3:]:
        turns.append(f"<|im_start|>user\n{asked}<|im_end|>")
        # The model's own earlier answer, actions included: replies shown without their actions
        # taught it to answer the next request with a reply and nothing to do.
        turns.append(f"<|im_start|>assistant\n{answered}<|im_end|>")
    turns.append(f"<|im_start|>user\n{request.strip()}<|im_end|>")
    turns.append("<|im_start|>assistant\n")
    return "\n".join(turns)


# --- what the engine will do ----------------------------------------------------------------


class PlannedStep(BaseModel):
    action: str
    summary: str  # what the step will do, in words, with the resolved values
    kind: Literal["edit", "revise", "sing", "arrange", "export", "save", "history"]
    consequential: bool = False
    edit: tools.StepIn | None = None
    request: dict[str, Any] | None = None  # for revise and export: the request body
    # A generation step that later steps depend on: its take is checked and accepted.
    accept: bool = False
    # An edit of a track an earlier step of the plan creates: resolved when the run gets there.
    deferred: dict[str, Any] | None = None
    # The track a generation step creates once its take is accepted.
    creates: str | None = None


class ModelPlan(BaseModel):
    reply: str
    steps: list[PlannedStep]
    problems: list[str]  # proposed actions the engine refused, and why
    interpreter: str


# Song-part words and the composer roles they mean, in order of preference.
SONG_WORDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "chorus": (("peak",), ("theme", "counter")),
    "drop": (("peak",), ("theme", "counter")),
    "hook": (("peak",), ("theme", "counter")),
    "verse": (("theme", "counter"),),
    "bridge": (("development", "bridge"),),
}


class _Refused(Exception):
    pass


def _track(p: Project, name: str) -> Any:
    found = [t for t in p.tracks if t.name == name]
    if not found:
        raise _Refused(f"there is no track called '{name}'")
    if len(found) > 1:
        raise _Refused(f"{len(found)} tracks are called '{name}'; rename one first")
    return found[0]


def _clips(p: Project, track_id: str) -> list[Any]:
    return sorted((c for c in p.clips if c.track_id == track_id), key=lambda c: c.timeline_start)


def _clip_at(p: Project, track: Any, at: int | None) -> Any:
    clips = _clips(p, track.id)
    if not clips:
        raise _Refused(f"track '{track.name}' has no clip")
    if at is None:
        if len(clips) > 1:
            raise _Refused(f"track '{track.name}' has {len(clips)} clips; say which time")
        return clips[0]
    for c in clips:
        if c.timeline_start <= at < c.timeline_end:
            return c
    raise _Refused(f"track '{track.name}' has no clip at {at / p.sample_rate:.1f} s")


def _gain(db: float) -> float:
    return 0.0 if db <= -60 else min(4.0, 10 ** (db / 20))


def _part_of(ctx: Context, track_id: str) -> tuple[Composition, dict[str, Any]]:
    for comp in ctx.compositions:
        for part in comp.parts:
            if track_id in part["track_ids"]:
                return comp, part
    raise _Refused("that track is not a part of a Structured Composition")


def _effects_patch(current: Effects, a: dict[str, Any]) -> Effects:
    fx = current.model_dump()
    pct = {
        "reverb": ("reverb", "mix"),
        "reverb_size": ("reverb", "size"),
        "delay": ("delay", "mix"),
        "delay_repeats": ("delay", "feedback"),
    }
    for key, (group, field_) in pct.items():
        if key in a:
            fx[group][field_] = max(0.0, min(1.0, float(a[key]) / 100))
    if "delay_ms" in a:
        fx["delay"]["time_ms"] = float(a["delay_ms"])
    for key in ("eq_low_db", "eq_mid_db", "eq_high_db"):
        if key in a:
            fx["eq"][key.removeprefix("eq_")] = float(a[key])
    if "compressor" in a:
        fx["compressor"]["enabled"] = bool(a["compressor"])
    if "comp_threshold_db" in a:
        fx["compressor"]["threshold_db"] = float(a["comp_threshold_db"])
        fx["compressor"]["enabled"] = True
    if "comp_ratio" in a:
        fx["compressor"]["ratio"] = float(a["comp_ratio"])
        fx["compressor"]["enabled"] = True
    return Effects.model_validate(fx)


PIANO_UNDER_VOICE = {"as_written": 0.0, "softer": 0.7, "much_softer": 1.0}
SINGER_IN_FRONT = 0.85  # vocal_front when the user asks for the singer in front


def _arrangement(ctx: Context, a: dict[str, Any]) -> list[PlannedStep]:
    """One arrange step: only the settings the user asked for; the route keeps the rest."""
    if not ctx.compositions:
        raise _Refused("there is no Structured Composition to arrange")
    comp = ctx.compositions[0]
    mode = str(a.get("mode") or "vocal")
    body: dict[str, Any] = {"source_id": comp.parts[0]["source_id"], "mode": mode}
    said: list[str] = []
    if mode == "vocal":
        if a.get("piano") is not None:
            body["piano_under_voice"] = PIANO_UNDER_VOICE[str(a["piano"])]
            said.append(f"piano {str(a['piano']).replace('_', ' ')} under the voice")
        violin = a.get("violin")
        if violin == "answer":
            body["violin_answers"] = True
            body["violin_under_voice"] = "sustain"
            said.append("violin answers between phrases where the singer leaves room")
        elif violin in ("sustain", "silent", "as_written"):
            body["violin_under_voice"] = violin
            said.append(f"violin {str(violin).replace('_', ' ')} under the voice")
        if a.get("singer_in_front"):
            body["vocal_front"] = SINGER_IN_FRONT
            said.append("the instruments step back further while the voice sings")
        wanted = [str(x) for x in a.get("reduce_melody_sections") or []]
        index = {str(s["name"]) for s in comp.sections}
        words = [w for w in SONG_WORDS if re.search(rf"\b{w}\b", ctx.request.lower())]
        if len(words) == 1 and wanted:
            for roles in SONG_WORDS[words[0]]:
                found = [str(s["name"]) for s in comp.sections if s.get("role") in roles]
                if found:
                    wanted = found[:1]
                    break
        missing = [x for x in wanted if x not in index]
        if missing:
            raise _Refused(f"the piece has no section called {', '.join(missing)}")
        if wanted:
            body["reduce_melody_sections"] = wanted
            said.append(f"less instrumental melody in {', '.join(wanted)}")
        text = "Arrange the piece around the singer" + (f" ({'; '.join(said)})" if said else "")
    else:
        text = "Arrange the piece as written (the instrumental version)"
    return [PlannedStep(action="arrange", summary=text + " (a take to accept)", kind="arrange",
                        request=body)]  # fmt: skip


def _resolve_one(p: Project, ctx: Context, a: dict[str, Any]) -> list[PlannedStep]:
    rate = p.sample_rate
    kind = str(a.get("action"))

    def samples(seconds: Any) -> int:
        return max(0, round(float(seconds) * rate))

    def edit(tool: str, params: dict[str, Any], summary: str) -> PlannedStep:
        step = tools.StepIn(tool=tool, params=params, summary=summary)
        return PlannedStep(
            action=kind,
            summary=summary,
            kind="edit",
            edit=step,
            consequential=kind in CONSEQUENTIAL,
        )

    if kind in ("undo", "redo"):
        return [
            PlannedStep(
                action=kind,
                summary=f"{kind.capitalize()} the last edit",
                kind="history",
                edit=tools.StepIn(tool=f"history.{kind}", summary=f"{kind} the last edit"),
            )
        ]
    if kind == "save":
        return [PlannedStep(action=kind, summary="Save the project", kind="save")]
    if kind == "master_gain":
        g = _gain(float(a["db"]))
        return [edit("master.gain", {"gain": g}, f"Master volume to {_db(g)}")]
    if kind == "export":
        fmt, master = str(a["format"]), bool(a["master"])
        body: dict[str, Any] = {
            "kind": "selection",
            "start": 0,
            "end": ops.timeline_length(p),
            "name": f"{p.name} {'master' if master else 'mix'}",
            "format": fmt,
            "subtype": "MP3_320" if fmt == "mp3" else "PCM_24",
        }
        if body["end"] <= 0:
            raise _Refused("the timeline is empty; there is nothing to export")
        if master:
            body["master_lufs"] = -14.0
        text = f"Export the whole mix as {fmt.upper()}" + (
            ", mastered to -14 LUFS" if master else ""
        )
        return [
            PlannedStep(action=kind, summary=text, kind="export", request=body, consequential=True)
        ]
    if kind == "add_instrument":
        if not ctx.compositions:
            raise _Refused("there is no Structured Composition in this project to add to")
        comp = ctx.compositions[0]
        inst = str(a["instrument"])
        if inst not in comp.available:
            raise _Refused(f"the composition already has a {inst} part")
        body = {"source_id": comp.parts[0]["source_id"], "action": "add", "instrument": inst}
        return [
            PlannedStep(
                action=kind,
                summary=f"Write a {inst} part for '{comp.title}' (a take to listen to and accept)",
                kind="revise",
                request=body,
                creates=str(composer.INSTRUMENTS[inst]["label"]),
            )
        ]
    if kind == "write_lyrics":
        if not ctx.compositions:
            raise _Refused("there is no Structured Composition to write lyrics for")
        comp = ctx.compositions[0]
        sung = [s for s in comp.sections if s.get("sung")]
        asked = str(a["section"])
        target = next((s for s in sung if s["name"].lower() == asked.lower()), None)
        if target is None:
            song_part = {"verse": "Verse", "chorus": "Chorus", "bridge": "Bridge"}.get(
                asked.lower()
            )
            roles = {"Verse": ("theme", "counter", "variation", "resolution"),
                     "Chorus": ("peak", "build"), "Bridge": ("development", "bridge")}  # fmt: skip
            target = next(
                (s for s in sung if s.get("role") in roles.get(song_part or "", ())), None
            )
            if target is None and song_part == "Chorus" and sung:
                target = sung[-1]  # a short piece without a climax: its last sung section
        if target is None:
            raise _Refused(f"the piece has no section to sing as '{asked}'")
        sung_lines = [str(x) for x in a["lines"]]
        from xsample.generation import vocals

        try:
            sung_lines = vocals.check_lines(sung_lines)
        except vocals.LyricsError as exc:
            raise _Refused(str(exc)) from exc
        sec_name = str(target["name"])
        return [
            PlannedStep(
                action=kind,
                summary=f"Lyrics for {sec_name}: " + " / ".join(sung_lines),
                kind="edit",
                edit=tools.StepIn(
                    tool="lyrics.section",
                    params={"section": sec_name, "lines": sung_lines},
                    summary=f"lyrics for {sec_name}",
                ),
            )
        ]
    if kind == "arrange":
        return _arrangement(ctx, a)
    if kind == "sing":
        if not ctx.compositions:
            raise _Refused("there is no Structured Composition to sing over")
        comp = ctx.compositions[0]
        lead = a["part"] == "lead"
        label = "Lead vocal" if lead else "Harmony"
        voice = str(a["voice"])
        vocal: dict[str, Any] = {
            "source_id": comp.parts[0]["source_id"],
            "vocal_kind": "lead" if lead else "harmony",
            "voice": voice,
        }
        who = "" if voice == "any" else f"{voice} "
        delivery = str(a.get("delivery") or "natural")
        if lead and DELIVERY.get(delivery):
            vocal["prompt"] = DELIVERY[delivery]
        sec_names = {str(s["name"]).lower(): str(s["name"]) for s in comp.sections}
        sec_roles = {str(s.get("role")): str(s["name"]) for s in comp.sections}
        chosen: list[str] = []
        for want in a.get("sections") or []:
            w = str(want)
            by_part = {"chorus": sec_roles.get("peak"), "verse": sec_roles.get("theme"),
                       "bridge": sec_roles.get("development")}  # fmt: skip
            real = sec_names.get(w.lower()) or by_part.get(w.lower())
            if real is None:
                raise _Refused(f"the piece has no section '{w}'")
            chosen.append(real)
        if lead and chosen:
            raise _Refused(
                "a lead vocal is sung over the whole piece; singing only one section again "
                "is not supported yet (sing a new lead and keep the take you prefer)"
            )
        if not lead:
            vocal["harmony"] = str(a.get("harmony") or "above")
            if chosen:
                vocal["sections"] = chosen
        where = f" in {', '.join(chosen)}" if chosen else ""
        return [
            PlannedStep(
                action=kind,
                summary=(
                    f"Sing the lyrics as a {who}lead vocal"
                    + (f" ({delivery} delivery)" if delivery != "natural" else "")
                    if lead
                    else f"Write a harmony a third {vocal['harmony']} the lead{where}"
                )
                + f" over '{comp.title}' (a take to listen to and accept)",
                kind="sing",
                request=vocal,
                consequential=True,
                creates=label,
            )
        ]
    if kind == "fade" and a.get("track") == "all":
        steps = []
        for t in p.tracks:
            if _clips(p, t.id):
                steps += _resolve_one(p, ctx, {**a, "track": t.name})
        if not steps:
            raise _Refused("no track has a clip to fade")
        return steps

    track = _track(p, str(a.get("track", "")))
    name = track.name
    if kind == "set_gain":
        g = _gain(float(a["db"]))
        return [
            edit("track.gain", {"track_ids": [track.id], "gain": g}, f"'{name}' volume to {_db(g)}")
        ]
    if kind == "change_gain":
        now = 20 * math.log10(track.gain) if track.gain > 0 else -60.0
        g = _gain(now + float(a["by_db"]))
        return [
            edit(
                "track.gain",
                {"track_ids": [track.id], "gain": g},
                f"'{name}' {float(a['by_db']):+g} dB (from {_db(track.gain)} to {_db(g)})",
            )
        ]
    if kind == "set_pan":
        pan = max(-100, min(100, int(a["pan"]))) / 100
        where = (
            "centre" if pan == 0 else f"{abs(round(pan * 100))}% {'left' if pan < 0 else 'right'}"
        )
        return [edit("track.pan", {"track_id": track.id, "pan": pan}, f"Pan '{name}' {where}")]
    if kind in ("mute", "solo"):
        on = bool(a["on"])
        word = kind if on else f"un{kind}"
        return [
            edit(
                f"track.{kind}",
                {"track_ids": [track.id], "on": on},
                f"{word.capitalize()} '{name}'",
            )
        ]
    if kind in ("set_effects", "effects_off"):
        fx = Effects() if kind == "effects_off" else _effects_patch(track.effects, a)
        changed = ", ".join(f"{k} {v}" for k, v in a.items() if k not in ("action", "track"))
        text = (
            f"Switch every effect of '{name}' off"
            if kind == "effects_off"
            else (f"Effects of '{name}': {changed}")
        )
        return [edit("track.effects", {"track_id": track.id, "effects": fx.model_dump()}, text)]
    if kind == "fade":
        clips = _clips(p, track.id)
        if not clips:
            raise _Refused(f"track '{name}' has no clip")
        steps = []
        if a.get("fade_in_s") is not None:
            c = clips[0]
            n = min(samples(a["fade_in_s"]), c.duration - min(c.fade_out, c.duration))
            steps.append(
                edit(
                    "clip.mix",
                    {"clip_id": c.id, "fade_in": n},
                    f"Fade '{name}' in over {n / rate:.1f} s",
                )
            )
        if a.get("fade_out_s") is not None:
            c = clips[-1]
            fade_in = c.fade_in
            if steps and clips[0].id == c.id and steps[0].edit is not None:
                fade_in = int(steps[0].edit.params["fade_in"])
            n = min(samples(a["fade_out_s"]), c.duration - fade_in)
            steps.append(
                edit(
                    "clip.mix",
                    {"clip_id": c.id, "fade_out": n},
                    f"Fade '{name}' out over its last {n / rate:.1f} s",
                )
            )
        if not steps:
            raise _Refused("say how long the fade should be")
        return steps
    if kind == "clip_gain":
        c = _clip_at(p, track, None)
        g = _gain(float(a["db"]))
        return [edit("clip.mix", {"clip_id": c.id, "gain": g}, f"Clip on '{name}' to {_db(g)}")]
    if kind == "rename_track":
        new = str(a["name"]).strip()[:60]
        if not new:
            raise _Refused("the new name is empty")
        return [
            edit("track.rename", {"track_id": track.id, "name": new}, f"Rename '{name}' to '{new}'")
        ]
    if kind == "remove_track":
        return [
            edit(
                "track.remove",
                {"track_id": track.id},
                f"Remove track '{name}' and its clips (audio files are kept; undo restores it)",
            )
        ]
    if kind == "split":
        at = samples(a["at_s"])
        c = _clip_at(p, track, at)
        return [
            edit("clip.split", {"clip_id": c.id, "at": at}, f"Cut '{name}' at {at / rate:.1f} s")
        ]
    if kind == "move_clip":
        c = _clip_at(p, track, None)
        to = samples(a["to_s"])
        return [
            edit(
                "clip.move",
                {"clip_id": c.id, "timeline_start": to},
                f"Move the clip on '{name}' to start at {to / rate:.1f} s",
            )
        ]
    if kind == "trim":
        start, end = samples(a["start_s"]), samples(a["end_s"])
        if end <= start:
            raise _Refused("the end of a trim must come after its start")
        c = _clip_at(p, track, start)
        return [
            edit(
                "clip.trim",
                {"clip_id": c.id, "start": start, "end": end},
                f"Trim '{name}' to {start / rate:.1f}-{end / rate:.1f} s",
            )
        ]
    if kind == "delete_clip":
        when = samples(a["at_s"]) if a.get("at_s") is not None else None
        c = _clip_at(p, track, when)
        return [
            edit(
                "clip.delete",
                {"clip_id": c.id},
                f"Remove the clip on '{name}' at {c.timeline_start / rate:.1f} s",
            )
        ]
    if kind in ("regenerate_part", "replace_instrument"):
        comp, part = _part_of(ctx, track.id)
        if kind == "regenerate_part":
            wanted = [str(s) for s in a.get("sections") or []]
            index = {s["name"]: s["index"] for s in comp.sections}
            missing = [s for s in wanted if s not in index]
            if missing:
                raise _Refused(f"the piece has no section called {', '.join(missing)}")
            # The user named a song part ("only in the chorus"): the engine maps it by role
            # itself (the rule in the prompt), whatever sections the model listed.
            said = [w for w in SONG_WORDS if re.search(rf"\b{w}\b", ctx.request.lower())]
            if len(said) == 1:
                for roles_wanted in SONG_WORDS[said[0]]:
                    found = [str(s["name"]) for s in comp.sections if s.get("role") in roles_wanted]
                    if found:
                        wanted = found[:1]
                        break
            section_roles = {s["name"]: s.get("role") for s in comp.sections}
            asked_chord = any(w in ctx.request.lower() for w in ("chord", "last bar", "very end"))
            if wanted and all(section_roles.get(s) == "final" for s in wanted) and not asked_chord:
                # The one-bar final chord is never what "the chorus" or "the end" means.
                body_sections = [s for s in comp.sections if s.get("role") == "peak"] or [
                    s for s in comp.sections if s.get("role") in ("theme", "counter")
                ]
                wanted = [str(s["name"]) for s in body_sections[:1]] or wanted
            body = {
                "source_id": part["source_id"],
                "action": "regenerate",
                "sections": [index[s] for s in wanted],
            }
            where = f" in {', '.join(wanted)}" if wanted else ""
            text = f"Write a new version of the {part['name'].lower()}{where} (a take to accept)"
        else:
            inst = str(a["instrument"])
            if inst == part["slug"]:
                raise _Refused(f"'{name}' is already played by the {inst}")
            if inst not in comp.available:
                raise _Refused(f"the composition already has a {inst} part")
            body = {"source_id": part["source_id"], "action": "replace", "instrument": inst}
            text = f"Play the {part['name'].lower()} part with the {inst} (a take to accept)"
        return [
            PlannedStep(
                action=kind,
                summary=text,
                kind="revise",
                request=body,
                consequential=kind in CONSEQUENTIAL,
            )
        ]
    raise _Refused(f"'{kind}' is not an action X-Sample has")


def _needs(maker: PlannedStep) -> None:
    """A later step depends on what `maker` generates: check its take and accept it."""
    if not maker.accept:
        maker.accept = True
        maker.summary = (
            maker.summary.replace(" (a take to listen to and accept)", "").replace(
                " (a take to accept)", ""
            )
            + ", check it and add it to the project"
        )


def resolve(p: Project, data: dict[str, Any], ctx: Context, interpreter: str) -> ModelPlan:
    """Check every proposed action against the project; refuse what does not fit."""
    reply = str(data.get("reply") or "").strip()[:400]
    proposed = data.get("actions") or []
    steps: list[PlannedStep] = []
    problems: list[str] = []
    if not isinstance(proposed, list):
        proposed = []
    made: dict[str, PlannedStep] = {}  # track name a generation step will create -> that step
    existing = {t.name for t in p.tracks}
    for n, action in enumerate(proposed[:MAX_ACTIONS], start=1):
        if not isinstance(action, dict):
            problems.append(f"Action {n} was not understood")
            continue
        name = action.get("track")
        if isinstance(name, str) and name not in existing and name in made:
            _needs(made[name])
            words = ", ".join(f"{k} {v}" for k, v in action.items() if k not in ("action", "track"))
            steps.append(PlannedStep(
                action=str(action.get("action")), kind="edit", deferred=dict(action),
                summary=f"{action.get('action')} on '{name}' once it is in the project"
                + (f" ({words})" if words else ""),
            ))  # fmt: skip
            continue
        try:
            new = _resolve_one(p, ctx, action)
            steps += new
            for step in new:
                if step.kind == "sing":
                    lyrics_ready = bool(p.lyrics.strip()) or any(
                        s.edit is not None and s.edit.tool == "lyrics.section" for s in steps
                    )
                    if not lyrics_ready:
                        raise _Refused("there are no lyrics yet; write them first")
                    if step.request and step.request["vocal_kind"] in ("backing", "harmony"):
                        lead_made = made.get("Lead vocal")
                        if lead_made is not None:
                            _needs(lead_made)
                        elif not any(t.name == "Lead vocal" for t in p.tracks):
                            raise _Refused(
                                "a harmony is written from a lead vocal; sing the lead first"
                            )
                if step.creates:
                    made[step.creates] = step
        except _Refused as exc:
            problems.append(f"{action.get('action', 'Action')}: {exc}")
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"{action.get('action', 'Action')}: invalid values ({exc})")
    history = [s for s in steps if s.kind == "history"]
    if history and len(steps) > 1:
        problems.append("Undo and redo run on their own; the other actions were left out")
        steps = history[:1]
    return ModelPlan(reply=reply, steps=steps, problems=problems, interpreter=interpreter)
