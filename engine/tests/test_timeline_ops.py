"""Timeline operations of v0.3.0 phase 2b: crossfades, duplicate/paste, moving a clip to
another track, track order, and meter levels rendered with the preview."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import numpy as np
import pytest

from tests.test_stems import RATE, project, service  # noqa: F401  (fixtures)
from xsample.audio.render import render_blocks, render_preview
from xsample.project import ops
from xsample.project.service import ProjectService
from xsample.project.store import ProjectError


def mix(svc: ProjectService, start: int, end: int) -> np.ndarray:
    return np.concatenate(list(render_blocks(svc.mix_plan(), start, end)))


def first_clip(svc: ProjectService) -> str:
    return svc.view_required().clips[0].id


def test_a_crossfade_at_a_cut_is_seamless_and_survives_save_and_undo(
    project: tuple[ProjectService, str],
) -> None:
    svc, _source = project
    clip = first_clip(svc)
    whole = mix(svc, 0, 3 * RATE)
    cut = RATE + 123
    svc.edit(lambda p: ops.split_clip(p, clip, cut))
    length = RATE // 10
    svc.edit(lambda p: ops.crossfade(p, clip, length))
    view = svc.view_required()
    left, right = sorted(view.clips, key=lambda c: c.timeline_start)
    assert left.timeline_end - right.timeline_start == length
    assert left.fade_out == right.fade_in == length
    # The same audio on both sides of the cut: the raised-cosine gains sum to one.
    assert float(np.abs(mix(svc, 0, 3 * RATE) - whole).max()) < 1e-5
    # Reopened from disk it is the same; an overlap without fades is still refused.
    svc.close()
    svc.open(view.path)
    assert len(svc.view_required().clips) == 2
    with pytest.raises(ProjectError, match="overlap"):
        svc.edit(lambda p: ops.move_clip(p, right.id, right.timeline_start - 10))
    svc.undo()
    assert len(svc.view_required().clips) == 2 and svc.view_required().clips[0].fade_out == 0


def test_crossfades_are_refused_without_a_neighbour_or_audio(
    project: tuple[ProjectService, str],
) -> None:
    svc, _source = project
    clip = first_clip(svc)
    with pytest.raises(ProjectError, match="starts where this one ends"):
        svc.edit(lambda p: ops.crossfade(p, clip, 1000))
    # Cut at the very start: no audio before the right half's start for its half.
    svc.edit(lambda p: ops.split_clip(p, clip, 10))
    svc.edit(lambda p: ops.trim_clip(p, clip, 0, 10))
    with pytest.raises(ProjectError, match="at most"):
        svc.edit(lambda p: ops.crossfade(p, clip, RATE * 10))


def test_duplicate_paste_and_move_to_another_track(project: tuple[ProjectService, str]) -> None:
    svc, _source = project
    clip = first_clip(svc)
    one = mix(svc, 0, 3 * RATE)
    svc.edit(lambda p: ops.duplicate_clip(p, clip))
    view = svc.view_required()
    copy = next(c for c in view.clips if c.id != clip)
    assert copy.timeline_start == view.clips[0].timeline_end
    assert np.allclose(mix(svc, 3 * RATE, 6 * RATE), one, atol=1e-6)  # the same audio, later
    with pytest.raises(ProjectError, match="overlap"):
        svc.edit(lambda p: ops.duplicate_clip(p, clip, None, RATE))
    svc.edit(lambda p: ops.add_track(p, "Other"))
    other = svc.view_required().tracks[-1].id
    svc.edit(lambda p: ops.duplicate_clip(p, clip, other, RATE))  # paste on another track
    with pytest.raises(ProjectError, match="overlap"):
        svc.edit(lambda p: ops.move_clip(p, copy.id, 0, True, other))
    svc.edit(lambda p: ops.move_clip(p, copy.id, 5 * RATE, True, other))
    moved = next(c for c in svc.view_required().clips if c.id == copy.id)
    assert moved.track_id == other and moved.timeline_start == 5 * RATE
    svc.undo()
    back = next(c for c in svc.view_required().clips if c.id == copy.id)
    assert back.track_id != other


def test_track_order(project: tuple[ProjectService, str]) -> None:
    svc, _source = project
    for name in ("B", "C"):
        svc.edit(lambda p, n=name: ops.add_track(p, n))
    names = [t.name for t in svc.view_required().tracks]
    svc.edit(lambda p: ops.move_track(p, svc.view_required().tracks[2].id, 0))
    assert [t.name for t in svc.view_required().tracks] == [names[2], names[0], names[1]]
    svc.undo()
    assert [t.name for t in svc.view_required().tracks] == names


def test_meter_levels_follow_the_tracks_and_the_master(
    project: tuple[ProjectService, str],
) -> None:
    svc, _source = project
    clip = first_clip(svc)
    track = svc.view_required().tracks[0].id
    svc.edit(lambda p: ops.update_track(p, track, gain=0.5))
    hop = RATE // 20
    preview = render_preview(svc.mix_plan(), 0, 2 * RATE, hop)
    levels = preview.levels
    assert levels is not None and levels["windows"] == 40
    audio = mix(svc, 0, 2 * RATE)
    expected = 20 * np.log10(np.abs(audio[:hop]).max())
    assert levels["master"][0][0] == pytest.approx(expected, abs=0.1)
    assert levels["tracks"][track][0] == pytest.approx(expected, abs=0.1)
    # Silence is the floor.
    svc.edit(lambda p: ops.move_clip(p, clip, RATE))
    levels = render_preview(svc.mix_plan(), 0, 2 * RATE, hop).levels
    assert levels is not None and levels["master"][0][0] == -90.0
    assert levels["tracks"][track][25] > -40
