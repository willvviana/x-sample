"""Tool registry and executor for the command interpreter (ADR-0015, first slice).

Each tool has strict parameters and changes the project only through the existing edit
operations. A plan runs as one `ProjectService.edit`: every step is applied or none is. What a
step reports is read back from the project after it ran, never copied from the request.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from xsample.project import ops
from xsample.project.model import Effects, Project
from xsample.project.service import ProjectService
from xsample.project.store import ProjectError
from xsample.project.view import ProjectView

Id = Field(min_length=1, max_length=64)


class _P(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoParams(_P):
    pass


class TracksOn(_P):
    track_ids: list[str] = Field(min_length=1, max_length=64)
    on: bool


class TracksGain(_P):
    track_ids: list[str] = Field(min_length=1, max_length=64)
    gain: float = Field(ge=0.0, le=4.0)


class TrackRename(_P):
    track_id: str = Id
    name: str = Field(min_length=1, max_length=120)


class TrackAdd(_P):
    name: str | None = Field(default=None, max_length=120)


class TrackRef(_P):
    track_id: str = Id


class ClipRef(_P):
    clip_id: str = Id


class LyricsSection(_P):
    section: str = Field(min_length=1, max_length=60)
    lines: list[str] = Field(min_length=1, max_length=16)


class ClipSplit(_P):
    clip_id: str = Id
    at: int = Field(ge=0)


class ClipTrim(_P):
    clip_id: str = Id
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class ClipMove(_P):
    clip_id: str = Id
    timeline_start: int = Field(ge=0)


class TrackPan(_P):
    track_id: str = Id
    pan: float = Field(ge=-1.0, le=1.0)


class TrackEffects(_P):
    track_id: str = Id
    effects: Effects


class ClipMix(_P):
    clip_id: str = Id
    gain: float | None = Field(default=None, ge=0.0, le=4.0)
    fade_in: int | None = Field(default=None, ge=0)
    fade_out: int | None = Field(default=None, ge=0)


class MasterGain(_P):
    gain: float = Field(ge=0.0, le=4.0)


def _db(gain: float) -> str:
    return f"{20.0 * math.log10(gain):+.1f} dB" if gain > 0 else "silent (zero gain)"


def _tracks(p: Project, ids: list[str]) -> str:
    return ", ".join(
        f"'{t.name}' ({'muted' if t.muted else 'not muted'}, "
        f"{'solo' if t.solo else 'not solo'}, {_db(t.gain)})"
        for t in (ops.track_by_id(p, i) for i in ids)
    )


def _clip(p: Project, clip_id: str) -> str:
    c = ops.clip_by_id(p, clip_id)
    rate = p.sample_rate
    linked = sum(1 for o in p.clips if c.link_id is not None and o.link_id == c.link_id) - 1
    return (
        f"clip now covers {c.timeline_start / rate:.3f} s to {c.timeline_end / rate:.3f} s "
        f"(samples {c.timeline_start} to {c.timeline_end}); {max(linked, 0)} linked clip(s) "
        "changed with it"
    )


def _mute(p: Project, a: TracksOn) -> str:
    for i in a.track_ids:
        ops.update_track(p, i, muted=a.on)
    return _tracks(p, a.track_ids)


def _solo(p: Project, a: TracksOn) -> str:
    for i in a.track_ids:
        ops.update_track(p, i, solo=a.on)
    return _tracks(p, a.track_ids)


def _gain(p: Project, a: TracksGain) -> str:
    for i in a.track_ids:
        ops.update_track(p, i, gain=a.gain)
    return _tracks(p, a.track_ids)


def _pan(p: Project, a: TrackPan) -> str:
    t = ops.update_track(p, a.track_id, pan=a.pan)
    where = (
        "centre" if t.pan == 0 else f"{abs(round(t.pan * 100))}% {'left' if t.pan < 0 else 'right'}"
    )
    return f"'{t.name}' is panned {where}"


def _effects(p: Project, a: TrackEffects) -> str:
    t = ops.update_track(p, a.track_id, effects=a.effects)
    fx = t.effects
    flags = (
        ("reverb", fx.reverb.mix > 0),
        ("delay", fx.delay.mix > 0),
        ("compressor", fx.compressor.enabled),
        ("EQ", any((fx.eq.low_db, fx.eq.mid_db, fx.eq.high_db))),
    )
    on = [n for n, v in flags if v]
    return f"'{t.name}' effects: {', '.join(on) if on else 'none'}"


def _clip_mix(p: Project, a: ClipMix) -> str:
    c = ops.mix_clip(p, a.clip_id, a.gain, a.fade_in, a.fade_out)
    rate = p.sample_rate
    return (
        f"clip at {c.timeline_start / rate:.1f} s: {_db(c.gain)}, fade in "
        f"{c.fade_in / rate:.1f} s, fade out {c.fade_out / rate:.1f} s"
    )


def _master(p: Project, a: MasterGain) -> str:
    ops.set_master(p, a.gain)
    return f"master volume {_db(p.master.gain)}"


def _rename(p: Project, a: TrackRename) -> str:
    return f"track is now called '{ops.update_track(p, a.track_id, name=a.name).name}'"


def _add(p: Project, a: TrackAdd) -> str:
    track = ops.add_track(p, a.name)
    return f"track '{track.name}' added; the project has {len(p.tracks)} tracks"


def _remove(p: Project, a: TrackRef) -> str:
    name = ops.track_by_id(p, a.track_id).name
    ops.remove_track(p, a.track_id)
    return f"track '{name}' removed; the project has {len(p.tracks)} tracks"


def _split(p: Project, a: ClipSplit) -> str:
    pairs = ops.split_clip(p, a.clip_id, a.at)
    return f"{len(pairs)} clip(s) cut at sample {a.at} ({a.at / p.sample_rate:.3f} s)"


def _trim(p: Project, a: ClipTrim) -> str:
    ops.trim_clip(p, a.clip_id, a.start, a.end)
    return _clip(p, a.clip_id)


def _move(p: Project, a: ClipMove) -> str:
    ops.move_clip(p, a.clip_id, a.timeline_start)
    return _clip(p, a.clip_id)


def _delete(p: Project, a: ClipRef) -> str:
    ops.delete_clip(p, a.clip_id)
    return f"clip removed; the timeline has {len(p.clips)} clip(s)"


def _unlink(p: Project, a: ClipRef) -> str:
    return f"{len(ops.unlink_clips(p, a.clip_id))} clip(s) unlinked"


def _lyrics(p: Project, a: LyricsSection) -> str:
    from xsample.generation import vocals

    try:
        p.lyrics = vocals.set_section(p.lyrics, a.section, a.lines)
    except vocals.LyricsError as exc:
        raise ProjectError(str(exc)) from exc
    ops.log(p, "lyrics.edit", characters=len(p.lyrics))
    lines = next(ls for t, ls in vocals.blocks(p.lyrics) if t == a.section)
    return f"[{a.section}] has {len(lines)} line(s): " + " / ".join(lines)[:200]


@dataclass(frozen=True)
class Tool:
    params: type[_P]
    run: Callable[[Project, Any], str] | None  # None: handled by the service (undo, redo)
    changes: str  # what it changes, for the tool list


TOOLS: dict[str, Tool] = {
    "track.mute": Tool(TracksOn, _mute, "track mute"),
    "track.solo": Tool(TracksOn, _solo, "track solo"),
    "track.gain": Tool(TracksGain, _gain, "track gain"),
    "track.pan": Tool(TrackPan, _pan, "track pan"),
    "track.effects": Tool(TrackEffects, _effects, "track effects (EQ, compressor, delay, reverb)"),
    "clip.mix": Tool(ClipMix, _clip_mix, "clip gain and fades"),
    "master.gain": Tool(MasterGain, _master, "master volume"),
    "track.rename": Tool(TrackRename, _rename, "track name"),
    "track.add": Tool(TrackAdd, _add, "adds a track"),
    "track.remove": Tool(TrackRef, _remove, "removes a track and its clips (files are kept)"),
    "clip.split": Tool(ClipSplit, _split, "cuts a clip and its linked clips"),
    "clip.trim": Tool(ClipTrim, _trim, "clip range, with linked clips"),
    "clip.move": Tool(ClipMove, _move, "clip position, with linked clips"),
    "clip.delete": Tool(ClipRef, _delete, "removes one clip (files are kept)"),
    "clip.unlink": Tool(ClipRef, _unlink, "removes a link"),
    "lyrics.section": Tool(LyricsSection, _lyrics, "the lyrics of one section"),
    "history.undo": Tool(NoParams, None, "restores the state before the last edit"),
    "history.redo": Tool(NoParams, None, "applies the undone edit again"),
}


class StepIn(_P):
    tool: str = Field(min_length=1, max_length=40)
    params: dict[str, Any] = Field(default_factory=dict)
    summary: str = Field(default="", max_length=400)


class StepResult(BaseModel):
    tool: str
    summary: str
    status: Literal["done", "failed", "rolled_back", "not_run"]
    detail: str  # read from the project after the step, or the engine's refusal


class Report(BaseModel):
    status: Literal["done", "failed"]
    results: list[StepResult]
    revision_before: int
    revision_after: int
    project: ProjectView


class _StepFailed(ProjectError):
    def __init__(self, index: int, message: str) -> None:
        super().__init__(message)
        self.index = index


def _validated(steps: list[StepIn]) -> list[tuple[StepIn, Tool, _P]]:
    out: list[tuple[StepIn, Tool, _P]] = []
    for n, step in enumerate(steps, start=1):
        tool = TOOLS.get(step.tool)
        if tool is None:
            raise ProjectError(f"Step {n}: unknown tool '{step.tool}'")
        try:
            out.append((step, tool, tool.params.model_validate(step.params)))
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0]
            where = ".".join(str(x) for x in first["loc"]) or "params"
            raise ProjectError(f"Step {n} ({step.tool}): {where}: {first['msg']}") from exc
    history = [s for s, _, _ in out if s.tool.startswith("history.")]
    if history and len(out) > 1:
        raise ProjectError("Undo and redo run on their own, not with other steps")
    return out


def execute(svc: ProjectService, steps: list[StepIn]) -> Report:
    """Run a plan. Invalid steps are refused before anything runs (ProjectError). A step the
    engine refuses fails the whole plan: nothing is changed and the report says which and why."""
    todo = _validated(steps)
    before = svc.view_required().revision

    if todo[0][1].run is None:
        step = todo[0][0]
        try:
            view = svc.undo() if step.tool == "history.undo" else svc.redo()
        except ProjectError as exc:
            return _report(svc, before, [StepResult(
                tool=step.tool, summary=step.summary, status="failed", detail=str(exc)
            )])  # fmt: skip
        word = "undone" if step.tool == "history.undo" else "redone"
        label = view.undo.redo_label if step.tool == "history.undo" else view.undo.undo_label
        return _report(svc, before, [StepResult(
            tool=step.tool, summary=step.summary, status="done", detail=f"{word}: {label}"
        )])  # fmt: skip

    details: list[str] = []

    def change(p: Project) -> None:
        for index, (_step, tool, params) in enumerate(todo):
            assert tool.run is not None
            try:
                details.append(tool.run(p, params))
            except ProjectError as exc:
                raise _StepFailed(index, str(exc)) from exc
        ops.log(p, "assistant.run", tools=[s.tool for s, _, _ in todo])

    try:
        svc.edit(change)
    except _StepFailed as failed:
        results = []
        for index, (step, _tool, _params) in enumerate(todo):
            if index < failed.index:
                status, detail = (
                    "rolled_back",
                    "applied, then rolled back because a later step failed",
                )
            elif index == failed.index:
                status, detail = "failed", str(failed)
            else:
                status, detail = "not_run", "not run"
            results.append(
                StepResult(tool=step.tool, summary=step.summary, status=status, detail=detail)  # type: ignore[arg-type]
            )
        return _report(svc, before, results)
    return _report(
        svc,
        before,
        [
            StepResult(tool=step.tool, summary=step.summary, status="done", detail=detail)
            for (step, _tool, _params), detail in zip(todo, details, strict=True)
        ],
    )


def _report(svc: ProjectService, before: int, results: list[StepResult]) -> Report:
    view = svc.view_required()
    return Report(
        status="done" if all(r.status == "done" for r in results) else "failed",
        results=results,
        revision_before=before,
        revision_after=view.revision,
        project=view,
    )
