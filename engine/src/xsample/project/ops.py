"""Non-destructive edit operations on a Project (no audio is read or written here).

Every operation validates integer sample ranges, mutates the manifest model and appends
a history entry. Callers persist with `store.save_project`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from xsample.audio.render import Bus, RenderPlan, Segment
from xsample.project import integrity, layout
from xsample.project.model import (
    Clip,
    Effects,
    HistoryEntry,
    Master,
    Project,
    Sample,
    Source,
    Track,
    crossfaded,
    source_to_timeline,  # noqa: F401  (re-exported for callers)
    timeline_to_source,
    unity_time_map,
)
from xsample.project.store import (
    ConflictError,
    ProjectError,
    ProjectNotFoundError,
    new_id,
    now_iso,
)

MAX_HISTORY = 5000


def log(p: Project, operation: str, **params: Any) -> None:
    p.history.append(
        HistoryEntry(id=new_id("op"), at=now_iso(), operation=operation, params=params)
    )
    del p.history[:-MAX_HISTORY]


def track_by_id(p: Project, track_id: str) -> Track:
    for t in p.tracks:
        if t.id == track_id:
            return t
    raise ProjectError("Track not found")


def clip_by_id(p: Project, clip_id: str) -> Clip:
    for c in p.clips:
        if c.id == clip_id:
            return c
    raise ProjectError("Clip not found")


def sample_by_id(p: Project, sample_id: str) -> Sample:
    for s in p.samples:
        if s.id == sample_id:
            return s
    raise ProjectError("Sample not found")


def media_frames(p: Project, source_id: str) -> int:
    try:
        source = p.source(source_id)
    except KeyError as exc:
        raise ProjectError("Source not found") from exc
    if source.media is None:
        raise ProjectError("The source has no decoded audio; rebuild it first")
    return source.media.frames


def timeline_length(p: Project) -> int:
    return max((c.timeline_end for c in p.clips), default=0)


def _check_free(p: Project, track_id: str, start: int, end: int, ignore: str | None = None) -> None:
    for other in p.clips:
        if (
            other.track_id == track_id
            and other.id != ignore
            and (start < other.timeline_end and other.timeline_start < end)
        ):
            raise ProjectError("That would overlap another clip on the same track")


def _stem(name: str) -> str:
    return (Path(name).stem or name).strip() or "Audio"


# --- tracks ---------------------------------------------------------------------------


def add_track(p: Project, name: str | None = None) -> Track:
    track = Track(
        id=new_id("trk"), name=(name or f"Track {len(p.tracks) + 1}").strip()[:120] or "Track"
    )
    p.tracks.append(track)
    log(p, "track.add", track=track.id, name=track.name)
    return track


def update_track(
    p: Project,
    track_id: str,
    name: str | None = None,
    muted: bool | None = None,
    solo: bool | None = None,
    gain: float | None = None,
    pan: float | None = None,
    effects: Effects | None = None,
) -> Track:
    t = track_by_id(p, track_id)
    changes: dict[str, Any] = {}
    if pan is not None:
        if not -1.0 <= pan <= 1.0:
            raise ProjectError("Pan must be between -1 (left) and 1 (right)")
        t.pan = pan
        changes["pan"] = pan
    if effects is not None:
        t.effects = effects
        changes["effects"] = effects.model_dump(mode="json")
    if name is not None:
        if not name.strip():
            raise ProjectError("Track name is empty")
        t.name = name.strip()[:120]
        changes["name"] = t.name
    if muted is not None:
        t.muted = muted
        changes["muted"] = muted
    if solo is not None:
        t.solo = solo
        changes["solo"] = solo
    if gain is not None:
        if not 0.0 <= gain <= 4.0:
            raise ProjectError("Track gain must be between 0 and 4")
        t.gain = gain
        changes["gain"] = gain
    log(p, "track.update", track=track_id, **changes)
    return t


def set_master(p: Project, gain: float) -> None:
    if not 0.0 <= gain <= 4.0:
        raise ProjectError("Master gain must be between 0 and 4")
    p.master = Master(gain=gain)
    log(p, "master.update", gain=gain)


def mix_clip(
    p: Project,
    clip_id: str,
    gain: float | None = None,
    fade_in: int | None = None,
    fade_out: int | None = None,
) -> Clip:
    """Level and fades of one clip. Fades may not be longer than the clip together."""
    c = clip_by_id(p, clip_id)
    changes: dict[str, Any] = {}
    if gain is not None:
        if not 0.0 <= gain <= 4.0:
            raise ProjectError("Clip gain must be between 0 and 4")
        c.gain = gain
        changes["gain"] = gain
    new_in = c.fade_in if fade_in is None else fade_in
    new_out = c.fade_out if fade_out is None else fade_out
    if new_in < 0 or new_out < 0:
        raise ProjectError("A fade cannot be negative")
    if new_in + new_out > c.duration:
        raise ProjectError("The fades are longer than the clip")
    if fade_in is not None:
        c.fade_in = changes["fade_in"] = fade_in
    if fade_out is not None:
        c.fade_out = changes["fade_out"] = fade_out
    log(p, "clip.mix", clip=clip_id, **changes)
    return c


def _fit_fades(c: Clip) -> None:
    """After a clip got shorter: keep its fades inside it."""
    c.fade_in = min(c.fade_in, c.duration)
    c.fade_out = min(c.fade_out, c.duration - c.fade_in)


def remove_track(p: Project, track_id: str) -> None:
    track_by_id(p, track_id)
    p.clips = [c for c in p.clips if c.track_id != track_id]
    p.tracks = [t for t in p.tracks if t.id != track_id]
    log(p, "track.remove", track=track_id)


# --- sources and clips ------------------------------------------------------------------


def replace_source_in_clips(
    p: Project, source: Source, old_source_id: str, track_name: str | None = None
) -> list[Clip]:
    """Put a new version of a source (same length, same timing) in place of the old one in
    every clip that uses it. Positions, trims, gains and fades are kept; the old source stays
    in the project, so undo brings it back. A track named like the old part is renamed."""
    existing = next((s for s in p.sources if s.id == source.id), None)
    if existing is None:
        p.sources.append(source)
        existing = source
    if existing.media is None:
        raise ProjectError("The imported source has no decoded audio")
    old = next((s for s in p.sources if s.id == old_source_id), None)
    clips = [c for c in p.clips if c.source_id == old_source_id]
    if old is None or not clips:
        raise ProjectError("The part this version replaces is no longer on the timeline")
    frames = existing.media.frames
    for c in clips:
        if c.source_in >= frames:
            raise ProjectError("The new version is shorter than the part it replaces")
        c.source_id = existing.id
        c.duration = min(c.duration, frames - c.source_in)
        c.fade_in = min(c.fade_in, c.duration)
        c.fade_out = min(c.fade_out, c.duration - c.fade_in)
        c.time_map = unity_time_map(c.source_in, c.timeline_start, c.duration)
    old_name = (old.generation or {}).get("part_name") or Path(old.original_name).stem
    if track_name:  # another instrument: a track still named after the old one follows it
        for t in {c.track_id for c in clips}:
            track = track_by_id(p, t)
            if track.name == old_name:
                track.name = track_name[:120]
    log(p, "source.replace", source=existing.id, replaced=old_source_id,
        clips=[c.id for c in clips])  # fmt: skip
    return clips


def add_imported_source(
    p: Project, source: Source, place_at: int = 0, track_name: str | None = None
) -> tuple[Source, Clip]:
    """Register a source (once per content hash) and put it on a new track at `place_at`."""
    existing = next((s for s in p.sources if s.id == source.id), None)
    if existing is None:
        p.sources.append(source)
        existing = source
    elif source.media is not None:
        existing.media = source.media
    if existing.media is None:
        raise ProjectError("The imported source has no decoded audio")
    if source.generation is not None:
        existing.generation = source.generation
    track = add_track(p, track_name or _stem(existing.original_name))
    clip = Clip(
        id=new_id("clp"),
        track_id=track.id,
        source_id=existing.id,
        source_in=0,
        timeline_start=place_at,
        duration=existing.media.frames,
        time_map=unity_time_map(0, place_at, existing.media.frames),
    )
    p.clips.append(clip)
    log(
        p, "source.import", source=existing.id, clip=clip.id, track=track.id, origin=existing.origin
    )
    return existing, clip


def link_members(p: Project, clip: Clip, linked: bool = True) -> list[Clip]:
    """The clips an edit of `clip` applies to: its whole link, or the clip alone."""
    if not linked or clip.link_id is None:
        return [clip]
    return [c for c in p.clips if c.link_id == clip.link_id]


def _fits_beside(c: Clip, start: int, end: int, other: Clip) -> bool:
    """`c` placed at [start, end) and `other` do not overlap, or overlap as a crossfade."""
    if not (start < other.timeline_end and other.timeline_start < end):
        return True
    moved = c.model_copy(update={"timeline_start": start, "duration": end - start})
    if start < other.timeline_start:
        return crossfaded(moved, other)
    return crossfaded(other, moved)


def _check_free_group(
    p: Project, moved: Sequence[tuple[Clip, int, int]], track_id: str | None = None
) -> None:
    """Every (clip, start, end) must be free of clips outside the group and of each other
    (a crossfade's overlap excepted). `track_id`: the track the clips are moving to."""
    ids = {c.id for c, _, _ in moved}
    for c, start, end in moved:
        target = track_id or c.track_id
        for other in p.clips:
            if (
                other.track_id == target
                and other.id not in ids
                and not _fits_beside(c, start, end, other)
            ):
                raise ProjectError("That would overlap another clip on the same track")
        for d, s2, e2 in moved:
            if d.id != c.id and d.track_id == c.track_id and start < e2 and s2 < end:
                raise ProjectError("That would overlap another clip on the same track")


def trim_clip(p: Project, clip_id: str, start: int, end: int, linked: bool = True) -> Clip:
    """Keep only timeline range [start, end) of the clip and, by default, of every clip linked
    to it (all or nothing). Sources are untouched."""
    c = clip_by_id(p, clip_id)
    members = link_members(p, c, linked)
    for m in members:
        if not (m.timeline_start <= start < end <= m.timeline_end):
            if m.id == c.id:
                raise ProjectError("The trim range must lie inside the clip")
            raise ProjectError(f"The trim range must lie inside linked clip {m.id}")
    for m in members:
        new_in = timeline_to_source(m, start)
        m.source_in, m.timeline_start, m.duration = new_in, start, end - start
        m.time_map = unity_time_map(new_in, start, end - start)
        _fit_fades(m)
    log(p, "clip.trim", clip=clip_id, start=start, end=end, clips=[m.id for m in members])
    return c


def reset_trim(p: Project, clip_id: str, linked: bool = True) -> Clip:
    """Restore the clip (and its link) to the full source, keeping the audible audio where it
    is when possible."""
    c = clip_by_id(p, clip_id)
    members = link_members(p, c, linked)
    plan: list[tuple[Clip, int, int]] = []
    for m in members:
        total = media_frames(p, m.source_id)
        start = max(0, m.timeline_start - m.source_in)
        plan.append((m, start, start + total))
    _check_free_group(p, plan)
    for m, start, end in plan:
        m.source_in, m.timeline_start, m.duration = 0, start, end - start
        m.time_map = unity_time_map(0, start, end - start)
    log(p, "clip.reset_trim", clip=clip_id, clips=[m.id for m in members])
    return c


def move_clip(
    p: Project,
    clip_id: str,
    timeline_start: int,
    linked: bool = True,
    track_id: str | None = None,
) -> Clip:
    """Move the clip to `timeline_start`; every linked clip shifts by the same number of
    samples (all or nothing). `linked=False` nudges this clip alone and keeps the link.
    With `track_id`, the clip alone moves to that track (its link is kept: linked clips
    stay in time with it but stay on their own tracks)."""
    c = clip_by_id(p, clip_id)
    if timeline_start < 0:
        raise ProjectError("A clip cannot start before time zero")
    if track_id is not None and track_id != c.track_id:
        track_by_id(p, track_id)
        _check_free_group(p, [(c, timeline_start, timeline_start + c.duration)], track_id)
        old = c.track_id
        c.track_id, c.timeline_start = track_id, timeline_start
        c.time_map = unity_time_map(c.source_in, timeline_start, c.duration)
        log(p, "clip.move", clip=clip_id, start=timeline_start, track=track_id, from_track=old)
        return c
    delta = timeline_start - c.timeline_start
    members = link_members(p, c, linked)
    plan: list[tuple[Clip, int, int]] = []
    for m in members:
        start = m.timeline_start + delta
        if start < 0:
            raise ProjectError(f"Linked clip {m.id} would start before time zero")
        plan.append((m, start, start + m.duration))
    _check_free_group(p, plan)
    for m, start, _end in plan:
        m.timeline_start = start
        m.time_map = unity_time_map(m.source_in, start, m.duration)
    log(p, "clip.move", clip=clip_id, start=timeline_start, clips=[m.id for m in members])
    return c


def split_clip(p: Project, clip_id: str, at: int, linked: bool = True) -> list[tuple[Clip, Clip]]:
    """Cut the clip at timeline sample `at` into two clips; every linked clip is cut at the
    same sample (all or nothing). The left halves keep their ids and link; the right halves
    get a new shared link, so each side stays in sync. Returns (left, right) pairs."""
    c = clip_by_id(p, clip_id)
    members = link_members(p, c, linked)
    for m in members:
        if not (m.timeline_start < at < m.timeline_end):
            if m.id == c.id:
                raise ProjectError("The split point must lie inside the clip")
            raise ProjectError(f"The split point must lie inside linked clip {m.id}")
    # A clip split alone leaves its link: its halves no longer cover what the others cover.
    whole_link = c.link_id is not None and len(members) == len(link_members(p, c))
    left_link = c.link_id if whole_link else None
    right_link = new_id("lnk") if whole_link and len(members) > 1 else None
    pairs: list[tuple[Clip, Clip]] = []
    for m in members:
        left_dur = at - m.timeline_start
        right_in = timeline_to_source(m, at)
        right = Clip(
            id=new_id("clp"),
            track_id=m.track_id,
            source_id=m.source_id,
            source_in=right_in,
            timeline_start=at,
            duration=m.duration - left_dur,
            time_map=unity_time_map(right_in, at, m.duration - left_dur),
            link_id=right_link,
            gain=m.gain,
            # The cut itself gets no fade: the two halves still play as one.
            fade_out=min(m.fade_out, m.duration - left_dur),
        )
        m.fade_out = 0
        m.fade_in = min(m.fade_in, left_dur)
        m.duration = left_dur
        m.time_map = unity_time_map(m.source_in, m.timeline_start, left_dur)
        m.link_id = left_link
        p.clips.insert(p.clips.index(m) + 1, right)
        pairs.append((m, right))
    log(
        p,
        "clip.split",
        clip=clip_id,
        at=at,
        pairs=[{"left": x.id, "right": y.id} for x, y in pairs],
    )
    return pairs


def duplicate_clip(
    p: Project, clip_id: str, track_id: str | None = None, at: int | None = None
) -> Clip:
    """A copy of the clip (same audio, trim, gain and fades; not linked) at `at` on
    `track_id`; by default on the same track right after the original (paste and duplicate)."""
    c = clip_by_id(p, clip_id)
    track_id = track_id or c.track_id
    track_by_id(p, track_id)
    at = c.timeline_end if at is None else at
    if at < 0:
        raise ProjectError("A clip cannot start before time zero")
    _check_free(p, track_id, at, at + c.duration)
    copy = c.model_copy(
        update={
            "id": new_id("clp"),
            "track_id": track_id,
            "timeline_start": at,
            "time_map": unity_time_map(c.source_in, at, c.duration),
            "link_id": None,
        }
    )
    p.clips.append(copy)
    log(p, "clip.duplicate", clip=clip_id, copy=copy.id, track=track_id, at=at)
    return copy


def crossfade(p: Project, clip_id: str, length: int) -> tuple[Clip, Clip]:
    """Crossfade the clip into the next clip on its track, which must start where it ends.
    Both clips are lengthened into each other with audio from beyond the cut (half each where
    the sources allow), and the overlap is covered by a fade-out and a fade-in of `length`
    samples (raised cosine: the two gains sum to one). Linked clips are refused."""
    left = clip_by_id(p, clip_id)
    if length <= 0:
        raise ProjectError("A crossfade needs a length")
    right = next(
        (
            c
            for c in p.clips
            if c.track_id == left.track_id and c.timeline_start == left.timeline_end
        ),
        None,
    )
    if right is None:
        raise ProjectError("A crossfade needs a clip that starts where this one ends")
    if left.link_id is not None or right.link_id is not None:
        raise ProjectError("Unlink the clips before crossfading them")
    room_left = media_frames(p, left.source_id) - (left.source_in + left.duration)
    room_right = right.source_in
    b = min(room_right, length // 2)
    a = min(room_left, length - b)
    b = min(room_right, length - a)
    if a + b < length:
        raise ProjectError(
            f"There is audio for a crossfade of at most {(a + b) / p.sample_rate:.2f} s here"
        )
    if left.fade_in + length > left.duration + a or right.fade_out + length > right.duration + b:
        raise ProjectError("The crossfade is longer than one of the clips and its fades")
    left.duration += a
    left.fade_out = length
    left.time_map = unity_time_map(left.source_in, left.timeline_start, left.duration)
    right.timeline_start -= b
    right.source_in -= b
    right.duration += b
    right.fade_in = length
    right.time_map = unity_time_map(right.source_in, right.timeline_start, right.duration)
    log(p, "clip.crossfade", left=left.id, right=right.id, length=length)
    return left, right


def move_track(p: Project, track_id: str, index: int) -> None:
    """Put the track at position `index` (0 = top); the others keep their order."""
    t = track_by_id(p, track_id)
    p.tracks.remove(t)
    index = max(0, min(index, len(p.tracks)))
    p.tracks.insert(index, t)
    log(p, "track.move", track=track_id, index=index)


def delete_clip(p: Project, clip_id: str, linked: bool = False) -> None:
    """Delete one clip; with `linked=True`, every clip linked to it as well."""
    c = clip_by_id(p, clip_id)
    gone = {m.id for m in link_members(p, c, linked)}
    p.clips = [x for x in p.clips if x.id not in gone]
    log(p, "clip.delete", clip=clip_id, clips=sorted(gone))


def unlink_clips(p: Project, clip_id: str) -> list[str]:
    """Remove the link from every clip linked to this one. Nothing moves."""
    c = clip_by_id(p, clip_id)
    if c.link_id is None:
        raise ProjectError("The clip is not linked")
    members = link_members(p, c)
    for m in members:
        m.link_id = None
    log(p, "clip.unlink", clips=[m.id for m in members])
    return [m.id for m in members]


def link_clips(p: Project, clip_ids: Sequence[str]) -> str:
    """Link clips so they are edited together. They must be on different tracks and cover the
    same timeline range, so a later trim or split means the same thing for each."""
    if len(set(clip_ids)) < 2 or len(set(clip_ids)) != len(clip_ids):
        raise ProjectError("Linking needs two or more different clips")
    clips = [clip_by_id(p, i) for i in clip_ids]
    if len({c.track_id for c in clips}) != len(clips):
        raise ProjectError("Linked clips must be on different tracks")
    first = clips[0]
    for c in clips[1:]:
        if (c.timeline_start, c.duration) != (first.timeline_start, first.duration):
            raise ProjectError("Linked clips must start and end at the same sample")
    link = new_id("lnk")
    for c in clips:
        c.link_id = link
    log(p, "clip.link", link=link, clips=[c.id for c in clips])
    return link


# --- separated stems (ADR-0020) ---------------------------------------------------------------


def add_separated_sources(p: Project, sources: list[Source], run: dict[str, Any]) -> list[str]:
    """Register stems that are not yet in the project. Returns the ids that were added.

    Idempotent: a stem with the same id (same parent audio, model, parameters and stem name)
    is already there. One history entry names exactly what was added, which is what a future
    undo would remove.
    """
    added: list[str] = []
    for source in sources:
        if source.derived is None:
            raise ProjectError("Only separated stems can be added this way")
        try:
            p.source(source.id)
        except KeyError:
            p.sources.append(source)
            added.append(source.id)
    if added:
        log(p, "separation.add", sources=added, **run)
    return added


def stem_usage(p: Project, source_id: str) -> dict[str, list[str]]:
    """What still refers to a source: clip ids, sample ids, stems made from it, corrections."""
    return {
        "clips": [c.id for c in p.clips if c.source_id == source_id],
        "samples": [s.id for s in p.samples if s.source_id == source_id],
        "derived": [
            o.id
            for o in p.sources
            if o.derived is not None and o.derived.parent_source_id == source_id
        ],
        "corrections": [source_id] if source_id in p.analysis else [],
    }


def remove_separated_source(p: Project, source_id: str) -> Source:
    """Remove a stem from the manifest. Its files stay on disk. Refused while anything uses it."""
    try:
        source = p.source(source_id)
    except KeyError as exc:
        raise ProjectNotFoundError("Source not found") from exc
    if source.derived is None:
        raise ProjectError("Only separated stems can be removed this way")
    usage = stem_usage(p, source_id)
    users: list[str] = []
    users += [f"clip {c}" for c in usage["clips"]]
    users += [f"sample '{s.name}'" for s in p.samples if s.id in usage["samples"]]
    users += [
        f"stem '{o.original_name}' made from it" for o in p.sources if o.id in usage["derived"]
    ]
    if usage["corrections"]:
        users.append("its analysis corrections")
    if users:
        raise ConflictError(
            f"The stem '{source.original_name}' is still used by "
            + ", ".join(users[:5])
            + (" and more" if len(users) > 5 else "")
            + "; remove those first"
        )
    p.sources = [s for s in p.sources if s.id != source_id]
    log(
        p,
        "separation.remove",
        source=source_id,
        stem=source.derived.stem,
        sha256=source.sha256,
        parent=source.derived.parent_source_id,
    )
    return source


# --- samples --------------------------------------------------------------------------------


def slice_clip_to_sample(
    p: Project, clip_id: str, start: int, end: int, name: str | None
) -> Sample:
    c = clip_by_id(p, clip_id)
    if not (c.timeline_start <= start < end <= c.timeline_end):
        raise ProjectError("The selection must lie inside the clip")
    source_in = timeline_to_source(c, start)
    if source_in + (end - start) > media_frames(p, c.source_id):
        raise ProjectError("The selection extends past the end of the source")
    sample = Sample(
        id=new_id("smp"),
        name=(name or f"Sample {len(p.samples) + 1}").strip()[:120] or "Sample",
        source_id=c.source_id,
        source_in=source_in,
        duration=end - start,
        created_at=now_iso(),
    )
    p.samples.append(sample)
    log(
        p, "sample.slice", sample=sample.id, clip=clip_id, source_in=source_in, duration=end - start
    )
    return sample


def rename_sample(p: Project, sample_id: str, name: str) -> Sample:
    s = sample_by_id(p, sample_id)
    if not name.strip():
        raise ProjectError("Sample name is empty")
    s.name = name.strip()[:120]
    log(p, "sample.rename", sample=sample_id, name=s.name)
    return s


def delete_sample(p: Project, sample_id: str) -> None:
    sample_by_id(p, sample_id)
    p.samples = [s for s in p.samples if s.id != sample_id]
    log(p, "sample.delete", sample=sample_id)


def place_sample(p: Project, sample_id: str, track_id: str | None, at: int) -> Clip:
    s = sample_by_id(p, sample_id)
    if at < 0:
        raise ProjectError("A clip cannot start before time zero")
    if track_id is None:
        track_id = add_track(p, s.name).id
    else:
        track_by_id(p, track_id)
        _check_free(p, track_id, at, at + s.duration)
    clip = Clip(
        id=new_id("clp"),
        track_id=track_id,
        source_id=s.source_id,
        source_in=s.source_in,
        timeline_start=at,
        duration=s.duration,
        time_map=unity_time_map(s.source_in, at, s.duration),
    )
    p.clips.append(clip)
    log(p, "sample.place", sample=sample_id, clip=clip.id, track=track_id, at=at)
    return clip


def place_sources(
    p: Project,
    items: Sequence[tuple[str, str | None, str | None]],
    at: int,
    expected_pcm: dict[str, str],
) -> list[tuple[Clip, Source]]:
    """Put whole sources on tracks, all starting at `at` (sample exact, one edit).

    `items` are (source id, track id or None for a new track, track name). A clip covers the
    full decoded length from source sample 0, so stems of one run, which share the parent's
    length, line up to the sample. Nothing is copied or processed: the clip refers to the
    source, so provenance and license snapshots stay where they are. `expected_pcm` pins the
    audio the caller verified; a source that changed in between is refused.
    """
    if at < 0:
        raise ProjectError("A clip cannot start before time zero")
    if not items:
        raise ProjectError("Nothing to place")
    placed: list[tuple[Clip, Source]] = []
    # Two or more sources placed together are edited together until the user unlinks them.
    link = new_id("lnk") if len(items) > 1 else None
    for source_id, track_id, name in items:
        try:
            source = p.source(source_id)
        except KeyError as exc:
            raise ProjectNotFoundError("Source not found") from exc
        if source.media is None:
            raise ProjectError(f"Audio for '{source.original_name}' needs to be rebuilt first")
        if expected_pcm.get(source_id) != source.media.pcm_sha256:
            raise ConflictError(f"'{source.original_name}' changed while it was being placed")
        frames = source.media.frames
        if track_id is None:
            label = name or (
                f"{source.derived.stem} ({_stem(_parent_name(p, source))})"
                if source.derived is not None
                else _stem(source.original_name)
            )
            track_id = add_track(p, label).id
        else:
            try:
                track_by_id(p, track_id)
            except ProjectError as exc:
                raise ProjectNotFoundError("Track not found") from exc
            _check_free(p, track_id, at, at + frames)
        clip = Clip(
            id=new_id("clp"),
            track_id=track_id,
            source_id=source_id,
            source_in=0,
            timeline_start=at,
            duration=frames,
            time_map=unity_time_map(0, at, frames),
            link_id=link,
        )
        p.clips.append(clip)  # appended now so a later item on the same track sees it
        placed.append((clip, source))
    log(
        p,
        "source.place",
        at=at,
        link=link,
        items=[{"source": s.id, "clip": c.id, "track": c.track_id} for c, s in placed],
    )
    return placed


def _parent_name(p: Project, stem: Source) -> str:
    parent = next(
        (o for o in p.sources if stem.derived and o.id == stem.derived.parent_source_id), None
    )
    return parent.original_name if parent is not None else "stem"


# --- render plans -----------------------------------------------------------------------------


def _segment(
    root: Path,
    p: Project,
    source_id: str,
    source_in: int,
    start: int,
    dur: int,
    gain: float,
    cached: bool = False,
    bus: str = "",
    fade_in: int = 0,
    fade_out: int = 0,
) -> Segment:
    source = p.source(source_id)
    if source.media is None:
        raise ProjectError(f"Audio for '{source.original_name}' needs to be rebuilt first")
    path = layout.resolve_inside(root, source.media.path)
    if not path.is_file():
        raise ProjectError(f"Audio for '{source.original_name}' is missing; rebuild it first")
    if source.derived is not None:
        integrity.ensure_intact(root, source, cached=cached)  # never use a damaged stem
    return Segment(
        str(path), source.media.channels, source_in, start, dur, gain, bus, fade_in, fade_out
    )


def source_plan(
    p: Project, root: Path, source_id: str, cached: bool = False
) -> tuple[RenderPlan, int]:
    """One source by itself, as imported (no clips, gain or mute), and its length."""
    frames = media_frames(p, source_id)
    segment = _segment(root, p, source_id, 0, 0, frames, 1.0, cached)
    return RenderPlan(p.sample_rate, (segment,)), frames


def mix_plan(p: Project, root: Path, cached: bool = False) -> RenderPlan:
    """All audible clips: honours mute/solo, track gain, pan and effects, clip gain and fades,
    and the master gain. Track gain is applied before the track's effects.

    `cached` lets previews reuse a recent stem hash; exports leave it off and re-hash."""
    soloing = any(t.solo for t in p.tracks)
    audible = {t.id: t for t in p.tracks if not t.muted and (t.solo or not soloing)}
    segments = tuple(
        _segment(
            root,
            p,
            c.source_id,
            c.source_in,
            c.timeline_start,
            c.duration,
            audible[c.track_id].gain * c.gain,
            cached,
            c.track_id,
            c.fade_in,
            c.fade_out,
        )
        for c in p.clips
        if c.track_id in audible
    )
    buses = {
        t.id: Bus(t.pan, None if t.effects == Effects() else t.effects.model_dump(mode="json"))
        for t in audible.values()
        if t.pan != 0.0 or t.effects != Effects()
    }
    return RenderPlan(p.sample_rate, segments, buses, p.master.gain)


def export_sources(
    p: Project, kind: str, sample_id: str | None, start: int | None, end: int | None
) -> list[Source]:
    """The sources whose audio an export would contain, in project order (no files are read).

    A selection follows `mix_plan`: muted tracks, tracks excluded by a solo, tracks at zero gain
    and clips outside [start, end) contribute nothing. A sample is its one source."""
    if kind == "sample":
        if sample_id is None:
            raise ProjectError("sample_id is required for a sample")
        used = {sample_by_id(p, sample_id).source_id}
    else:
        if start is None or end is None or end <= start:
            raise ProjectError("A non-empty start/end selection is required")
        soloing = any(t.solo for t in p.tracks)
        audible = {
            t.id for t in p.tracks if not t.muted and (t.solo or not soloing) and t.gain > 0.0
        }
        used = {
            c.source_id
            for c in p.clips
            if c.track_id in audible and c.timeline_start < end and start < c.timeline_end
        }
    return [s for s in p.sources if s.id in used]


def sample_plan(p: Project, root: Path, sample_id: str, cached: bool = False) -> RenderPlan:
    s = sample_by_id(p, sample_id)
    return RenderPlan(
        p.sample_rate, (_segment(root, p, s.source_id, s.source_in, 0, s.duration, 1.0, cached),)
    )
