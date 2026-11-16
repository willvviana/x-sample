"""Group-linked editing (S4k, ADR-0023, manifest format 5).

Clips placed together share a `link_id` and are moved, trimmed and split together in one edit,
all or nothing, so stems of one run cannot drift apart. Older projects carry no links and are
not changed by the upgrade.
"""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from tests.maintenance_fixtures import fake_manifest  # noqa: F401  (fixture)
from tests.test_placement import manifest, separated
from tests.test_stem_sync import TOLERANCE, mix, parent_audio, stem_only_plan
from tests.test_stems import (  # noqa: F401  (fixtures)
    downgrade,
    project,
    service,
)
from xsample.config import EngineSettings
from xsample.maintenance import backup
from xsample.project import layout, ops, store
from xsample.project.model import FORMAT_VERSION, Clip, integrity_problems
from xsample.project.service import ProjectService
from xsample.project.store import InvalidProjectError, ProjectError

Linked = tuple[ProjectService, str, list[Clip]]


@pytest.fixture
def linked(project: tuple[ProjectService, str]) -> Linked:
    """Two stems of one run placed together at sample 1000: one link."""
    svc, parent_id, stems = separated(project)
    placed = svc.place_sources([(s.id, None, None) for s in stems], 1000)
    return svc, parent_id, [c for c, _ in placed]


def clips(svc: ProjectService) -> dict[str, Clip]:
    return {c.id: c for c in svc.view_required().clips}


def shape(c: Clip) -> tuple[int, int, int]:
    return (c.timeline_start, c.duration, c.source_in)


# --- linking -----------------------------------------------------------------------------------


def test_sources_placed_together_share_one_link_and_single_placements_have_none(
    linked: Linked,
) -> None:
    svc, parent_id, placed = linked
    now = clips(svc)
    links = {now[c.id].link_id for c in placed}
    assert len(links) == 1 and None not in links
    original = next(c for c in now.values() if c.source_id == parent_id)
    assert original.link_id is None
    alone = svc.place_sources([(parent_id, None, "alone")], 0)[0][0]
    assert clips(svc)[alone.id].link_id is None


# --- linked operations -------------------------------------------------------------------------


def test_moving_one_member_moves_every_member_by_the_same_samples(linked: Linked) -> None:
    svc, _parent, placed = linked
    revision = svc.view_required().revision
    svc.edit(lambda p: ops.move_clip(p, placed[1].id, 4321))
    now = clips(svc)
    assert svc.view_required().revision == revision + 1, "one edit"
    assert {now[c.id].timeline_start for c in placed} == {4321}
    assert {now[c.id].time_map[0].timeline for c in placed} == {4321}


def test_a_linked_move_that_fails_for_one_member_changes_nothing(linked: Linked) -> None:
    svc, parent_id, placed = linked
    # A blocker on the second stem's track only, right where the group would land.
    blocker_at = 200_000
    svc.place_sources([(parent_id, placed[1].track_id, None)], blocker_at)
    before = manifest(svc)
    with pytest.raises(ProjectError, match="overlap"):
        svc.edit(lambda p: ops.move_clip(p, placed[0].id, blocker_at - 10))
    assert manifest(svc) == before, "the manifest is byte-identical after a refusal"
    assert {shape(clips(svc)[c.id]) for c in placed} == {shape(placed[0])}


def test_a_nudge_moves_one_clip_and_keeps_the_link(linked: Linked) -> None:
    svc, _parent, placed = linked
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 1007, linked=False))
    now = clips(svc)
    assert now[placed[0].id].timeline_start == 1007 and now[placed[1].id].timeline_start == 1000
    assert now[placed[0].id].link_id == now[placed[1].id].link_id is not None
    # The next linked move keeps the 7-sample offset.
    svc.edit(lambda p: ops.move_clip(p, placed[1].id, 2000))
    now = clips(svc)
    assert (now[placed[0].id].timeline_start, now[placed[1].id].timeline_start) == (2007, 2000)
    # A linked move that would push the earlier member below zero is refused, naming it.
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 1990, linked=False))
    before = manifest(svc)
    with pytest.raises(ProjectError, match=f"{placed[0].id} would start before time zero"):
        svc.edit(lambda p: ops.move_clip(p, placed[1].id, 5))
    assert manifest(svc) == before


def test_trim_keeps_the_same_range_on_every_member_or_refuses(linked: Linked) -> None:
    svc, _parent, placed = linked
    svc.edit(lambda p: ops.trim_clip(p, placed[0].id, 5000, 30000))
    now = clips(svc)
    assert {shape(now[c.id]) for c in placed} == {(5000, 25000, 4000)}

    # After a nudge the second member no longer covers the range: refused, nothing changes.
    svc.edit(lambda p: ops.move_clip(p, placed[1].id, 5100, linked=False))
    before = manifest(svc)
    with pytest.raises(ProjectError, match=f"linked clip {placed[1].id}"):
        svc.edit(lambda p: ops.trim_clip(p, placed[0].id, 5000, 20000))
    assert manifest(svc) == before
    # The same trim on that one clip alone is allowed.
    svc.edit(lambda p: ops.trim_clip(p, placed[0].id, 5000, 20000, linked=False))
    assert clips(svc)[placed[0].id].duration == 15000

    svc.edit(lambda p: ops.reset_trim(p, placed[0].id))
    now = clips(svc)
    assert now[placed[0].id].source_in == 0 and now[placed[1].id].source_in == 0


def test_split_cuts_every_member_at_one_sample_and_both_sides_stay_linked(linked: Linked) -> None:
    svc, _parent, placed = linked
    at = 1000 + 12345
    pairs = svc.edit(lambda p: ops.split_clip(p, placed[0].id, at))
    assert len(pairs) == 2
    now = clips(svc)
    lefts = [now[left.id] for left, _ in pairs]
    rights = [now[right.id] for _, right in pairs]
    assert {c.id for c in lefts} == {c.id for c in placed}, "left halves keep their ids"
    assert {shape(c) for c in lefts} == {(1000, 12345, 0)}
    assert {shape(c) for c in rights} == {(at, placed[0].duration - 12345, 12345)}
    assert len({c.link_id for c in lefts}) == 1 and len({c.link_id for c in rights}) == 1
    assert lefts[0].link_id != rights[0].link_id and None not in {
        lefts[0].link_id,
        rights[0].link_id,
    }
    # The right side now moves on its own, as a group.
    svc.edit(lambda p: ops.move_clip(p, rights[0].id, at + 500))
    now = clips(svc)
    assert {now[c.id].timeline_start for c in rights} == {at + 500}
    assert {now[c.id].timeline_start for c in lefts} == {1000}

    before = manifest(svc)
    for bad in (1000, 1000 + 12345, 0):
        with pytest.raises(ProjectError, match="split point"):
            svc.edit(lambda p, bad=bad: ops.split_clip(p, lefts[0].id, bad))
    assert manifest(svc) == before


def test_splitting_one_clip_alone_takes_it_out_of_the_link(linked: Linked) -> None:
    svc, _parent, placed = linked
    pairs = svc.edit(lambda p: ops.split_clip(p, placed[0].id, 5000, linked=False))
    now = clips(svc)
    assert now[pairs[0][0].id].link_id is None and now[pairs[0][1].id].link_id is None
    assert now[placed[1].id].link_id is not None


def test_delete_removes_one_clip_unless_linked_is_requested(linked: Linked) -> None:
    svc, _parent, placed = linked
    svc.edit(lambda p: ops.delete_clip(p, placed[0].id))
    assert placed[0].id not in clips(svc) and placed[1].id in clips(svc)


def test_linked_delete_removes_the_group_and_no_file(linked: Linked) -> None:
    svc, _parent, placed = linked
    files = sorted(p.name for p in (svc.root() / "sources").iterdir())
    svc.edit(lambda p: ops.delete_clip(p, placed[0].id, linked=True))
    assert not {c.id for c in placed} & set(clips(svc))
    assert sorted(p.name for p in (svc.root() / "sources").iterdir()) == files


def test_unlink_and_relink(linked: Linked) -> None:
    svc, _parent, placed = linked
    assert set(svc.edit(lambda p: ops.unlink_clips(p, placed[0].id))) == {c.id for c in placed}
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 2000))
    now = clips(svc)
    assert now[placed[0].id].timeline_start == 2000 and now[placed[1].id].timeline_start == 1000
    with pytest.raises(ProjectError, match="not linked"):
        svc.edit(lambda p: ops.unlink_clips(p, placed[0].id))

    ids = [c.id for c in placed]
    with pytest.raises(ProjectError, match="same sample"):
        svc.edit(lambda p: ops.link_clips(p, ids))
    with pytest.raises(ProjectError, match="two or more"):
        svc.edit(lambda p: ops.link_clips(p, [ids[0], ids[0]]))
    svc.edit(lambda p: ops.move_clip(p, placed[0].id, 1000))
    link = svc.edit(lambda p: ops.link_clips(p, ids))
    assert {c.link_id for c in clips(svc).values() if c.id in ids} == {link}


# --- invariants under random linked edits ----------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_linked_edits_keep_the_stems_summing_to_the_parent(
    project: tuple[ProjectService, str], seed: int
) -> None:
    svc, parent_id, stems = separated(project)
    svc.place_sources([(s.id, None, None) for s in stems], 0)
    parent = parent_audio(svc, parent_id)
    stem_ids = {s.id for s in stems}
    rng = random.Random(seed)  # noqa: S311  (a reproducible edit sequence, not security)
    done = {"move": 0, "trim": 0, "split": 0}

    for _ in range(30):
        members = [c for c in clips(svc).values() if c.source_id in stem_ids]
        c = rng.choice(members)
        kind = rng.choice(["move", "trim", "split"])
        before = manifest(svc)
        try:
            if kind == "move":
                target = max(0, c.timeline_start + rng.randint(-20000, 20000))
                svc.edit(lambda p, c=c, target=target: ops.move_clip(p, c.id, target))
            elif kind == "trim" and c.duration > 2000:
                a = c.timeline_start + rng.randint(0, c.duration // 4)
                b = c.timeline_end - rng.randint(0, c.duration // 4)
                svc.edit(lambda p, c=c, a=a, b=b: ops.trim_clip(p, c.id, a, b))
            elif kind == "split" and c.duration > 2000:
                at = c.timeline_start + rng.randint(1, c.duration - 1)
                svc.edit(lambda p, c=c, at=at: ops.split_clip(p, c.id, at))
            else:
                continue
            done[kind] += 1
        except ProjectError:
            assert manifest(svc) == before, "a refused edit leaves the manifest byte-identical"

        project_now = svc.read(lambda _r, p: p)
        assert integrity_problems(project_now) == []
        per_stem = [
            sorted(shape(c) for c in project_now.clips if c.source_id == s.id) for s in stems
        ]
        assert per_stem[0] == per_stem[1], "every stem has the same clips at the same samples"

    assert all(done.values()), done
    # What the engine mixes from the stems is the parent, at the samples the clips say.
    plan = stem_only_plan(svc, parent_id)
    layout_now = sorted(shape(c) for c in svc.view_required().clips if c.source_id == stems[0].id)
    length = max(start + dur for start, dur, _ in layout_now)
    expected = np.zeros((length, 2), dtype=np.float32)
    for start, dur, source_in in layout_now:
        expected[start : start + dur] = parent[source_in : source_in + dur]
    assert float(np.max(np.abs(mix(plan, 0, length) - expected))) < TOLERANCE


# --- format 5 compatibility ------------------------------------------------------------------


def test_a_format_4_project_opens_unlinked_and_is_only_rewritten_on_an_edit(
    linked: Linked, settings: EngineSettings
) -> None:
    svc, _parent, placed = linked
    root = svc.root()
    svc.close()
    downgrade(root, 4)
    path = root / layout.MANIFEST
    old_bytes = path.read_bytes()
    assert b"link_id" not in old_bytes
    sources_before = {p.name: p.read_bytes() for p in (root / "sources").iterdir()}

    reopened = ProjectService(settings)
    view = reopened.open(str(root))
    assert view.format_version == 4 and path.read_bytes() == old_bytes, "opening writes nothing"
    assert all(c.link_id is None for c in view.clips), "the upgrade links nothing"
    assert [shape(c) for c in view.clips if c.id in {x.id for x in placed}] == [
        shape(c) for c in placed
    ]

    # Editing one clip of the old project moves that clip only, exactly as before the upgrade.
    reopened.edit(lambda p: ops.move_clip(p, placed[0].id, 2000))
    now = clips(reopened)
    assert now[placed[0].id].timeline_start == 2000 and now[placed[1].id].timeline_start == 1000
    written = json.loads(path.read_text("utf-8"))
    assert written["format_version"] == FORMAT_VERSION == 7
    assert (root / (layout.MANIFEST + ".bak")).read_bytes() == old_bytes, "format 4 kept as .bak"
    assert {p.name: p.read_bytes() for p in (root / "sources").iterdir()} == sources_before
    reopened.close()


def test_a_reader_that_only_knows_format_4_refuses_a_format_5_project(
    linked: Linked, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, _parent, _placed = linked
    root = svc.root()
    svc.close()
    monkeypatch.setattr(store, "FORMAT_VERSION", 4)  # what the previous release enforces
    with pytest.raises(InvalidProjectError, match="newer X-Sample"):
        store.load_project(root)


def test_a_malformed_link_is_refused_on_load_not_silently_dropped(linked: Linked) -> None:
    svc, _parent, _placed = linked
    root = svc.root()
    svc.close()
    path = root / layout.MANIFEST
    raw = json.loads(path.read_text("utf-8"))
    raw["clips"][-1]["link_id"] = "../not-a-link"
    path.write_text(json.dumps(raw), "utf-8")
    before = path.read_bytes()
    # The damaged manifest is never used: the engine falls back to the .bak and says so.
    loaded = store.load_project(root)
    assert loaded.recovered_from_backup
    assert all(c.link_id is None or c.link_id.startswith("lnk_") for c in loaded.project.clips)
    assert path.read_bytes() == before
    (root / layout.BACKUP).unlink()
    with pytest.raises(InvalidProjectError, match="link_id"):
        store.load_project(root)
    assert path.read_bytes() == before


# --- API and backup ----------------------------------------------------------------------------


def _api_project(client: TestClient, auth: dict[str, str], tmp_path: Path) -> dict[str, Any]:
    r = client.post("/api/projects", headers=auth, json={"name": "Links", "sample_rate": 44100})
    assert r.status_code == 200, r.text
    wav = write_wav(tmp_path / "tone.wav", sine_array(2.0, 44100, (440.0,)), 44100)
    r = client.post(
        "/api/project/import", headers=auth, params={"filename": wav.name}, content=wav.read_bytes()
    )
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    view = client.get("/api/project", headers=auth).json()
    src = view["sources"][0]["id"]
    r = client.post(
        "/api/project/placements",
        headers=auth,
        json={"at": 100, "items": [{"source_id": src}, {"source_id": src}]},
    )
    assert r.status_code == 200, r.text
    view = client.get("/api/project", headers=auth).json()
    return view


def _linked_ids(view: dict[str, Any]) -> list[str]:
    return [c["id"] for c in view["clips"] if c["link_id"] is not None]


def test_api_linked_move_trim_split_unlink_and_link(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    view = _api_project(client, auth, tmp_path)
    a, b = _linked_ids(view)

    def post(path: str, body: dict[str, Any] | None = None) -> Any:
        return client.post(f"/api/project/{path}", headers=auth, json=body)

    def starts(v: dict[str, Any]) -> dict[str, int]:
        return {c["id"]: c["timeline_start"] for c in v["clips"]}

    r = post(f"clips/{a}/move", {"timeline_start": 500})
    assert r.status_code == 200 and (starts(r.json())[a], starts(r.json())[b]) == (500, 500)
    r = post(f"clips/{a}/move", {"timeline_start": 510, "linked": False})
    assert (starts(r.json())[a], starts(r.json())[b]) == (510, 500)
    r = post(f"clips/{a}/move", {"timeline_start": 500, "linked": False})
    r = post(f"clips/{b}/trim", {"start": 1000, "end": 9000})
    assert {
        (c["timeline_start"], c["duration"]) for c in r.json()["clips"] if c["id"] in (a, b)
    } == {(1000, 8000)}
    r = post(f"clips/{a}/split", {"at": 4000})
    assert r.status_code == 200 and len(_linked_ids(r.json())) == 4
    assert (
        post(f"clips/{a}/split", {"at": 4000}).json()["detail"]
        == "The split point must lie inside the clip"
    )
    assert post(f"clips/{a}/split", {"at": 2000, "extra": 1}).status_code == 422

    r = post(f"clips/{a}/unlink")
    assert r.status_code == 200 and len(_linked_ids(r.json())) == 2
    assert post(f"clips/{a}/unlink").json()["detail"] == "The clip is not linked"
    r = post("links", {"clip_ids": [a, b]})
    assert r.status_code == 200 and len(_linked_ids(r.json())) == 4
    assert post("links", {"clip_ids": [a]}).status_code == 422
    assert post("links", {"clip_ids": [a, "clp_missing"]}).json()["detail"] == "Clip not found"

    r = client.delete(f"/api/project/clips/{a}", headers=auth, params={"linked": "true"})
    assert r.status_code == 200 and {a, b}.isdisjoint(c["id"] for c in r.json()["clips"])
    for route in ("clips/x/split", "clips/x/unlink", "links"):
        assert client.post(f"/api/project/{route}", json={}).status_code in (401, 403)


def test_links_survive_save_reopen_and_backup_restore(
    client: TestClient, auth: dict[str, str], tmp_path: Path, settings: EngineSettings,
    fake_manifest: Any,
) -> None:  # fmt: skip
    view = _api_project(client, auth, tmp_path)
    want = sorted((c["id"], c["link_id"], c["timeline_start"]) for c in view["clips"])
    assert client.post("/api/project/save", headers=auth).status_code == 200
    assert client.post("/api/project/close", headers=auth).status_code in (200, 204)
    (root,) = [d for d in settings.projects_dir.iterdir() if d.is_dir()]

    archive = tmp_path / "p.xsbackup"
    backup.create(archive, backup.Roots(settings.data_dir, settings.projects_dir), ("projects",))
    dest = backup.Roots(settings.data_dir, tmp_path / "restored")
    assert backup.restore(archive, dest).ok
    for path in (root, dest.projects_dir / root.name):
        r = client.post("/api/projects/open", headers=auth, json={"path": str(path)})
        assert r.status_code == 200, r.text
        got = sorted((c["id"], c["link_id"], c["timeline_start"]) for c in r.json()["clips"])
        assert got == want
        assert client.post("/api/project/close", headers=auth).status_code in (200, 204)
