"""Undo and redo (ADR-0024): every edit kind is reversible, sources and files are never touched,
and the stacks survive save and reopen."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_placement import manifest
from tests.test_stem_sync import mix
from tests.test_stems import (  # noqa: F401  (fixtures)
    project,
    service,
    stem_sources,
)
from xsample.config import EngineSettings
from xsample.project import ops, undo
from xsample.project.model import Project, integrity_problems
from xsample.project.service import ProjectService
from xsample.project.store import ConflictError, ProjectError


def state(svc: ProjectService) -> dict[str, Any]:
    return svc.read(lambda _r, p: undo.editable_state(p))


def audio(svc: ProjectService) -> np.ndarray:
    plan = svc.mix_plan()
    return mix(plan, 0, max(plan.length, 1))


def source_files(svc: ProjectService) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((svc.root() / "sources").iterdir())}


Edit = Callable[[Project, list[str]], Any]


def _slice(p: Project, c: list[str]) -> Any:
    return ops.slice_clip_to_sample(p, c[0], 1500, 9000, "bit")


def _sample_ops(p: Project, c: list[str]) -> Any:
    s = ops.slice_clip_to_sample(p, c[0], 1500, 9000, "bit")
    ops.rename_sample(p, s.id, "renamed")
    ops.place_sample(p, s.id, None, 77)
    return s


EDITS: dict[str, Edit] = {
    "track.add": lambda p, c: ops.add_track(p, "new"),
    "track.rename": lambda p, c: ops.update_track(p, p.tracks[0].id, name="other"),
    "track.mute": lambda p, c: ops.update_track(p, p.tracks[1].id, muted=True),
    "track.solo": lambda p, c: ops.update_track(p, p.tracks[1].id, solo=True),
    "track.gain": lambda p, c: ops.update_track(p, p.tracks[1].id, gain=0.25),
    "track.remove": lambda p, c: ops.remove_track(p, p.tracks[1].id),
    "clip.move": lambda p, c: ops.move_clip(p, c[0], 4321),
    "clip.nudge": lambda p, c: ops.move_clip(p, c[0], 1010, linked=False),
    "clip.trim": lambda p, c: ops.trim_clip(p, c[0], 5000, 30000),
    "clip.split": lambda p, c: ops.split_clip(p, c[0], 20000),
    "clip.delete": lambda p, c: ops.delete_clip(p, c[0]),
    "clip.delete_linked": lambda p, c: ops.delete_clip(p, c[0], linked=True),
    "clip.unlink": lambda p, c: ops.unlink_clips(p, c[0]),
    "sample.slice": _slice,
    "sample.ops": _sample_ops,
    "project.rename": lambda p, c: setattr(p, "name", "Renamed"),
}


@pytest.mark.parametrize("kind", sorted(EDITS))
def test_every_edit_kind_is_undone_and_redone_exactly(linked: Linked, kind: str) -> None:
    svc, _parent, placed = linked
    ids = [c.id for c in placed]
    before, before_audio = state(svc), audio(svc)
    files = source_files(svc)
    sources = [s.model_dump() for s in svc.read(lambda _r, p: p.sources)]

    svc.edit(lambda p: EDITS[kind](p, ids))
    after, after_audio = state(svc), audio(svc)
    assert after != before
    view = svc.view_required()
    assert view.undo.can_undo and not view.undo.can_redo

    view = svc.undo()
    assert state(svc) == before, "the editable state is exactly what it was"
    assert np.array_equal(audio(svc), before_audio), "and so is the mix, bit for bit"
    assert view.undo.can_redo

    view = svc.redo()
    assert state(svc) == after and np.array_equal(audio(svc), after_audio)
    assert view.undo.can_undo and not view.undo.can_redo

    # Sources, their provenance and every file are untouched; undo and redo are logged edits.
    assert source_files(svc) == files
    assert [s.model_dump() for s in svc.read(lambda _r, p: p.sources)] == sources
    log = [h.operation for h in svc.read(lambda _r, p: p.history)][-2:]
    assert log == ["history.undo", "history.redo"]


def test_a_reset_trim_and_a_relink_are_undone(linked: Linked) -> None:
    svc, _parent, placed = linked
    svc.edit(lambda p: ops.trim_clip(p, placed[0].id, 5000, 30000))
    trimmed = state(svc)
    svc.edit(lambda p: ops.reset_trim(p, placed[0].id))
    svc.undo()
    assert state(svc) == trimmed
    svc.edit(lambda p: ops.unlink_clips(p, placed[0].id))
    unlinked = state(svc)
    svc.edit(lambda p: ops.link_clips(p, [c.id for c in placed]))
    svc.undo()
    assert state(svc) == unlinked


def test_steps_unwind_in_order_and_a_new_edit_clears_redo(linked: Linked) -> None:
    svc, _parent, placed = linked
    states = [state(svc)]
    depth = len(svc._undo.undo)
    for start in (2000, 3000, 4000):
        svc.edit(lambda p, start=start: ops.move_clip(p, placed[0].id, start))
        states.append(state(svc))
    for expected in reversed(states[:-1]):
        svc.undo()
        assert state(svc) == expected
    assert len(svc._undo.undo) == depth and len(svc._undo.redo) == 3
    svc.redo()
    assert state(svc) == states[1]
    svc.edit(lambda p: ops.add_track(p, "branch"))
    assert not svc.view_required().undo.can_redo
    before = manifest(svc)
    with pytest.raises(ProjectError, match="Nothing to redo"):
        svc.redo()
    assert manifest(svc) == before


def test_fader_moves_on_one_track_are_one_step(linked: Linked) -> None:
    svc, _parent, _placed = linked
    tracks = svc.read(lambda _r, p: [t.id for t in p.tracks])
    start = state(svc)
    depth = len(svc._undo.undo)
    for gain in (0.9, 0.8, 0.7, 0.6):
        svc.edit(lambda p, gain=gain: ops.update_track(p, tracks[0], gain=gain))
    svc.edit(lambda p: ops.update_track(p, tracks[1], gain=0.5))
    assert len(svc._undo.undo) == depth + 2
    svc.undo()  # the other track's change
    assert svc.read(lambda _r, p: p.tracks[0].gain) == 0.6
    svc.undo()  # all four moves of the first fader
    assert state(svc) == start


def test_the_stack_is_bounded(linked: Linked) -> None:
    svc, _parent, placed = linked
    for i in range(undo.MAX_STEPS + 5):
        svc.edit(lambda p, i=i: ops.move_clip(p, placed[0].id, 1001 + i))
    steps = 0
    while svc.view_required().undo.can_undo:
        svc.undo()
        steps += 1
    assert steps == undo.MAX_STEPS
    before = manifest(svc)
    with pytest.raises(ProjectError, match="Nothing to undo"):
        svc.undo()
    assert manifest(svc) == before


def test_edits_that_change_nothing_editable_are_not_steps(linked: Linked) -> None:
    svc, _parent, _placed = linked
    depth = len(svc._undo.undo)
    svc.save()
    assert len(svc._undo.undo) == depth
    assert svc.view_required().undo.can_undo, "saving keeps the stacks"


def test_stacks_survive_save_and_reopen_and_stale_files_are_ignored(
    linked: Linked,
    settings: EngineSettings,
) -> None:
    svc, _parent, placed = linked
    before = state(svc)
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 2222))
    moved = state(svc)
    svc.save()
    root = svc.root()
    svc.close()

    again = ProjectService(settings)
    view = again.open(str(root))
    assert view.undo.can_undo and view.undo.undo_label == "clip.move"
    again.undo()
    assert state(again) == before
    again.close()

    # Reopened once more: redo is still there.
    again = ProjectService(settings)
    assert again.open(str(root)).undo.can_redo
    again.redo()
    assert state(again) == moved
    again.close()

    path = root / undo.UNDO_FILE
    good = path.read_text("utf-8")
    cases = {
        "missing": None,
        "garbage": "{not json",
        "other revision": json.dumps({**json.loads(good), "revision": 1}),
        "other project": json.dumps({**json.loads(good), "project_id": "x" * 32}),
        "unknown field": json.dumps({**json.loads(good), "extra": 1}),
    }
    for name, content in cases.items():
        if content is None:
            path.unlink()
        else:
            path.write_text(content, "utf-8")
        again = ProjectService(settings)
        view = again.open(str(root))
        assert not view.undo.can_undo and not view.undo.can_redo, name
        assert state(again) == moved, name
        again.close()


def test_a_step_that_needs_a_removed_source_is_refused_and_dropped(linked: Linked) -> None:
    svc, _parent, placed = linked
    stems = stem_sources(svc)
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 3000))
    svc.edit(lambda p: ops.delete_clip(p, placed[0].id, linked=True))
    svc.edit(lambda p: ops.remove_separated_source(p, stems[0].id))  # not a step: a source

    before = manifest(svc)
    with pytest.raises(ConflictError, match="can no longer be undone"):
        svc.undo()
    assert manifest(svc) == before, "nothing changed"
    # The move before it needs the source too and is refused the same way; the step before
    # that (placing the stems) leads to a state without them and still works.
    depth = len(svc._undo.undo)
    with pytest.raises(ConflictError):
        svc.undo()
    assert manifest(svc) == before and len(svc._undo.undo) == depth - 1
    svc.undo()
    assert integrity_problems(svc.read(lambda _r, p: p)) == []
    assert stems[0].id not in {s.id for s in svc.read(lambda _r, p: p.sources)}


def test_api_undo_redo_of_an_import_keeps_the_source(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    r = client.post("/api/projects", headers=auth, json={"name": "Undo", "sample_rate": 44100})
    assert r.status_code == 200, r.text
    assert r.json()["undo"] == {
        "can_undo": False,
        "undo_label": None,
        "can_redo": False,
        "redo_label": None,
    }
    wav = write_wav(tmp_path / "tone.wav", sine_array(1.0, 44100, (440.0,)), 44100)
    r = client.post(
        "/api/project/import", headers=auth, params={"filename": wav.name}, content=wav.read_bytes()
    )
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    view = client.get("/api/project", headers=auth).json()
    assert view["undo"]["can_undo"] and view["undo"]["undo_label"] == "source.import"
    assert len(view["clips"]) == 1

    r = client.post("/api/project/undo", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["clips"] == [] and r.json()["tracks"] == []
    assert len(r.json()["sources"]) == 1, "the imported audio stays in the project"
    assert r.json()["undo"]["redo_label"] == "source.import"
    r = client.post("/api/project/redo", headers=auth)
    assert len(r.json()["clips"]) == 1
    assert client.post("/api/project/redo", headers=auth).status_code == 422
    for route in ("undo", "redo"):
        assert client.post(f"/api/project/{route}").status_code in (401, 403)
