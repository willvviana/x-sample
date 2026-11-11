"""Synchronized playback of stem groups (S4e): what the engine mixes is what was separated.

Playback is one engine-rendered mix, so stems cannot drift against each other in the browser. These
tests pin what that mix contains: the stems of a run, placed together, sum back to the parent
audio sample for sample (for the mid/side test double, which is not a real separator), a muted or
solo-excluded stem is absent, and a range that starts inside the clips lines up with the parent.
"""

# ruff: noqa: F811  (fixtures imported from the S2 test module are used as arguments)

from __future__ import annotations

import numpy as np
import soundfile as sf

from tests.test_placement import separated
from tests.test_stems import (  # noqa: F401  (fixtures)
    downgrade,
    project,
    separate,
    service,
    stem_sources,
    tree_state,
)
from xsample.audio.render import RenderPlan, render_blocks
from xsample.project import ops
from xsample.project.service import ProjectService

RATE = 44100
TOLERANCE = 1e-6  # float32 mix of two stems against the parent: rounding only


def mix(plan: RenderPlan, start: int, end: int) -> np.ndarray:
    return np.concatenate(list(render_blocks(plan, start, end)))


def parent_audio(service: ProjectService, source_id: str) -> np.ndarray:
    root = service.root()
    media = service.read(lambda _r, p: p.source(source_id).media)
    assert media is not None
    data, rate = sf.read(root / media.path, dtype="float32", always_2d=True)
    assert rate == RATE
    return np.asarray(data)


def stem_only_plan(service: ProjectService, parent_id: str) -> RenderPlan:
    """The engine's own mix, with the original's track muted."""
    view = service.view_required()
    original_track = next(c.track_id for c in view.clips if c.source_id == parent_id)
    service.edit(lambda p: ops.update_track(p, original_track, muted=True))
    return service.mix_plan()


def test_stems_placed_together_sum_to_the_parent_sample_for_sample(
    project: tuple[ProjectService, str],
) -> None:
    service, parent_id, stems = separated(project)
    service.place_sources([(s.id, None, None) for s in stems], 0)
    parent = parent_audio(service, parent_id)

    plan = stem_only_plan(service, parent_id)
    # Every audible segment is a stem, all at the same timeline start and source offset.
    assert len(plan.segments) == len(stems)
    assert {(s.timeline_start, s.source_in) for s in plan.segments} == {(0, 0)}
    assert {s.timeline_end for s in plan.segments} == {len(parent)}

    summed = mix(plan, 0, len(parent))
    assert summed.shape == parent.shape
    assert float(np.max(np.abs(summed - parent))) < TOLERANCE


def test_a_range_inside_the_clips_matches_the_parent_at_the_same_samples(
    project: tuple[ProjectService, str],
) -> None:
    service, parent_id, stems = separated(project)
    at = 1000
    service.place_sources([(s.id, None, None) for s in stems], at)
    parent = parent_audio(service, parent_id)
    plan = stem_only_plan(service, parent_id)

    # Timeline sample t is parent sample t - at; a window that starts mid-clip and stops before
    # the end must agree with the parent over exactly that window, and be silent before `at`.
    start, end = at + 12345, at + 54321
    got = mix(plan, start, end)
    assert float(np.max(np.abs(got - parent[start - at : end - at]))) < TOLERANCE
    assert not np.any(mix(plan, 0, at)), "nothing sounds before the stems start"


def test_a_muted_or_solo_excluded_stem_is_not_in_the_mix(
    project: tuple[ProjectService, str],
) -> None:
    service, parent_id, stems = separated(project)
    placed = service.place_sources([(s.id, None, None) for s in stems], 0)
    clip_of = {source.id: clip for clip, source in placed}
    first, second = stems[0], stems[1]
    service.edit(lambda p: ops.update_track(p, clip_of[first.id].track_id, muted=True))
    service.edit(
        lambda p: ops.update_track(
            p, next(c.track_id for c in p.clips if c.source_id == parent_id), muted=True
        )
    )
    plan = service.mix_plan()
    only = list(plan.segments)
    assert len(only) == 1
    root = service.root()
    second_media = service.read(lambda _r, p: p.source(second.id).media)
    assert second_media is not None
    assert only[0].media_path == str(root / second_media.path)

    # Soloing the muted one's sibling gives the same single segment; soloing the muted stem itself
    # does not bring it back (mute wins), as in the engine's mix rules.
    service.edit(lambda p: ops.update_track(p, clip_of[second.id].track_id, solo=True))
    assert len(service.mix_plan().segments) == 1


def test_the_group_mix_is_the_same_before_and_after_a_reopen(
    project: tuple[ProjectService, str],
) -> None:
    service, parent_id, stems = separated(project)
    service.place_sources([(s.id, None, None) for s in stems], 777)
    plan = stem_only_plan(service, parent_id)
    before = mix(plan, 0, plan.length)
    root = service.root()
    service.close()
    service.open(str(root))
    after = mix(service.mix_plan(), 0, plan.length)
    assert np.array_equal(before, after)
