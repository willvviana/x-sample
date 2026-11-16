"""Placing existing sources (stems included) on tracks: one atomic, sample-exact edit."""

# ruff: noqa: F811  (fixtures imported from the S2/S3 test modules are used as arguments)

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.test_api_separation import (  # noqa: F401  (fixtures)
    import_source,
    new_project,
    noise,
    project_root,
    ready,
    sep_client,
    separate_ok,
    stems_of,
)
from tests.test_stems import (  # noqa: F401  (fixtures)
    downgrade,
    project,
    separate,
    service,
    stem_sources,
    tree_state,
)
from xsample.project import layout, ops
from xsample.project.model import FORMAT_VERSION, integrity_problems
from xsample.project.service import ProjectService
from xsample.project.store import ConflictError, ProjectError, ProjectNotFoundError

RATE = 44100


def manifest(service: ProjectService) -> bytes:
    return (service.root() / layout.MANIFEST).read_bytes()


def separated(project: tuple[ProjectService, str]) -> tuple[ProjectService, str, list[Any]]:
    service, src_id = project
    service.apply_separation(*separate(service, src_id))
    return service, src_id, stem_sources(service)


# --- engine level --------------------------------------------------------------------------


def test_stems_are_placed_as_synchronized_tracks_in_one_edit(
    project: tuple[ProjectService, str],
) -> None:
    service, _src_id, stems = separated(project)
    root = service.root()
    files_before = {
        k: v for k, v in tree_state(root).items() if not Path(k).name.startswith("project.json")
    }
    revision = service.view_required().revision

    placed = service.place_sources([(s.id, None, None) for s in stems], 1000)

    view = service.view_required()
    assert view.revision == revision + 1, "one edit for all stems"
    assert len(placed) == 2
    clips = {c.id: c for c in view.clips}
    frames = stems[0].media.frames
    for (clip, source), stem in zip(placed, stems, strict=True):
        got = clips[clip.id]
        assert got.source_id == stem.id == source.id
        assert (got.source_in, got.timeline_start, got.duration) == (0, 1000, frames)
        assert [(a.source, a.timeline) for a in got.time_map] == [
            (0, 1000),
            (frames, 1000 + frames),
        ]
    assert len({c.track_id for c, _ in placed}) == 2, "each stem gets its own track"
    names = [t.name for t in view.tracks if t.id in {c.track_id for c, _ in placed}]
    assert names == ["center (mix)", "sides (mix)"]
    history = service.read(lambda _r, p: p.history[-1])
    assert history.operation == "source.place" and history.params["at"] == 1000
    assert [i["source"] for i in history.params["items"]] == [s.id for s in stems]

    # No audio was copied or rewritten, and the sources keep their provenance untouched.
    after = {
        k: v for k, v in tree_state(root).items() if not Path(k).name.startswith("project.json")
    }
    assert {k for k in after if k not in files_before} <= set()
    assert {k: after[k] for k in files_before} == files_before
    assert [s.model_dump() for s in stem_sources(service)] == [s.model_dump() for s in stems]
    assert integrity_problems(service.read(lambda _r, p: p)) == []


def test_ordinary_audio_can_be_placed_again_on_an_existing_track(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id = project
    track = service.read(lambda _r, p: p.tracks[0].id)
    frames = service.read(lambda _r, p: p.source(src_id).media.frames)  # type: ignore[union-attr]
    placed = service.place_sources([(src_id, track, None)], frames)
    assert placed[0][0].timeline_start == frames and placed[0][0].track_id == track
    # The same range again overlaps the clip just placed.
    before = manifest(service)
    with pytest.raises(ProjectError, match="overlap"):
        service.place_sources([(src_id, track, None)], frames + 10)
    assert manifest(service) == before


def test_a_bad_item_places_nothing(project: tuple[ProjectService, str]) -> None:
    service, _src_id, stems = separated(project)
    before = manifest(service)
    tracks = service.view_required().tracks
    with pytest.raises(ProjectNotFoundError, match="Track not found"):
        service.place_sources([(stems[0].id, None, None), (stems[1].id, "trk_nope", None)], 0)
    assert manifest(service) == before
    assert service.view_required().tracks == tracks
    with pytest.raises(ProjectNotFoundError, match="Source not found"):
        service.place_sources([(stems[0].id, None, None), ("src_0123456789ab", None, None)], 0)
    assert manifest(service) == before
    with pytest.raises(ProjectError, match="before time zero"):
        service.place_sources([(stems[0].id, None, None)], -1)
    with pytest.raises(ProjectError, match="Nothing to place"):
        service.place_sources([], 0)
    assert manifest(service) == before


def test_two_items_on_one_track_that_overlap_are_refused_whole(
    project: tuple[ProjectService, str],
) -> None:
    service, _src_id, stems = separated(project)
    track = service.read(lambda _r, p: p.tracks[0].id)
    before = manifest(service)
    with pytest.raises(ProjectError, match="overlap"):
        service.place_sources([(stems[0].id, track, None), (stems[1].id, track, None)], 10**6)
    assert manifest(service) == before


def test_missing_damaged_and_unbuilt_sources_are_refused(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id, stems = separated(project)
    root = service.root()
    a, b = stems
    before = manifest(service)

    # Same size and mtime, one flipped byte: only the full hash sees it.
    pa = root / a.stored_path
    st = pa.stat()
    pa.chmod(stat.S_IWRITE)
    data = bytearray(pa.read_bytes())
    data[1000] ^= 0x55
    pa.write_bytes(bytes(data))
    os.utime(pa, ns=(st.st_atime_ns, st.st_mtime_ns))
    with pytest.raises(ConflictError, match="checksum"):
        service.place_sources([(a.id, None, None)], 0)

    pb = root / b.stored_path
    pb.chmod(stat.S_IWRITE)
    pb.write_bytes(pb.read_bytes()[:5000])
    with pytest.raises(ConflictError, match="damaged"):
        service.place_sources([(b.id, None, None)], 0)
    pb.unlink()
    with pytest.raises(ConflictError, match="missing"):
        service.place_sources([(b.id, None, None)], 0)

    # An original whose working copy was removed has to be rebuilt first.
    media = service.read(lambda _r, p: p.source(src_id).media)
    assert media is not None
    (root / media.path).unlink()
    with pytest.raises(ConflictError, match="rebuilt"):
        service.place_sources([(src_id, None, None)], 0)
    assert manifest(service) == before, "nothing was placed"


def test_a_source_that_changed_after_checking_is_refused(
    project: tuple[ProjectService, str],
) -> None:
    service, _src_id, stems = separated(project)
    before = manifest(service)
    wrong = {stems[0].id: "0" * 64}
    with pytest.raises(ConflictError, match="changed while"):
        service.edit(lambda p: ops.place_sources(p, [(stems[0].id, None, None)], 0, wrong))
    assert manifest(service) == before


def test_the_project_switching_during_placement_is_refused(
    project: tuple[ProjectService, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service, _src_id, stems = separated(project)
    from xsample.project import service as service_module

    real = service_module._placement_problem

    def switch(root: Path, source: Any) -> str | None:
        # After the files were checked, another project gets opened (between check and edit).
        out = real(root, source)
        service.close()
        service.create("Other", RATE)
        return out

    monkeypatch.setattr(service_module, "_placement_problem", switch)
    with pytest.raises(ConflictError, match="project changed"):
        service.place_sources([(stems[0].id, None, None)], 0)
    assert service.view_required().name == "Other" and service.view_required().clips == []


@pytest.mark.parametrize("version", [1, 2, 3])
def test_placement_works_in_projects_that_were_older_formats(
    project: tuple[ProjectService, str], version: int
) -> None:
    service, src_id = project
    root = service.root()
    service.close()
    downgrade(root, version)
    service.open(str(root))
    placed = service.place_sources([(src_id, None, "again")], 5)
    assert placed[0][0].timeline_start == 5
    assert (
        json.loads((root / layout.MANIFEST).read_text(encoding="utf-8"))["format_version"]
        == FORMAT_VERSION
    )


def test_concurrent_placements_all_land_and_the_project_stays_consistent(
    project: tuple[ProjectService, str],
) -> None:
    service, src_id, stems = separated(project)
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def go(at: int) -> None:
        barrier.wait()
        try:
            service.place_sources([(s.id, None, None) for s in stems], at)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=go, args=(i * 100,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    view = service.view_required()
    assert len(view.clips) == 1 + 12 and len({c.id for c in view.clips}) == 13
    assert integrity_problems(service.read(lambda _r, p: p)) == []
    for start in range(0, 600, 100):
        pair = [c for c in view.clips if c.timeline_start == start and c.source_id != src_id]
        assert len(pair) == 2 and len({c.duration for c in pair}) == 1


def test_placing_races_with_removing_the_same_stem_safely(
    project: tuple[ProjectService, str],
) -> None:
    service, _src_id, stems = separated(project)
    a = stems[0]
    results: list[str] = []
    barrier = threading.Barrier(2)

    def place() -> None:
        barrier.wait()
        try:
            service.place_sources([(a.id, None, None)], 0)
            results.append("placed")
        except ProjectError:
            results.append("place-refused")

    def remove() -> None:
        barrier.wait()
        try:
            service.remove_stem(a.id)
            results.append("removed")
        except ProjectError:
            results.append("remove-refused")

    ts = [threading.Thread(target=place), threading.Thread(target=remove)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    project_now = service.read(lambda _r, p: p)
    assert integrity_problems(project_now) == [], results
    assert not (
        any(c.source_id == a.id for c in project_now.clips)
        and a.id not in {s.id for s in project_now.sources}
    ), "a clip never points at a removed stem"


# --- API -----------------------------------------------------------------------------------


def place(client: TestClient, auth: dict[str, str], body: dict[str, Any]) -> Any:
    return client.post("/api/project/placements", headers=auth, json=body)


def test_the_placement_route_requires_the_token(client: TestClient) -> None:
    assert client.post("/api/project/placements", json={}).status_code == 401
    r = client.post(
        "/api/project/placements",
        headers={"Origin": "https://evil.example", "Authorization": "Bearer x"},
        json={},
    )
    assert r.status_code == 403


def test_placing_stems_through_the_api_returns_clips_and_licensing(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    stems = stems_of(client, auth)
    r = place(client, auth, {"at": 44100, "items": [{"source_id": s["id"]} for s in stems]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [p["stem"] for p in body["placed"]] == ["center", "sides"]
    for p, s in zip(body["placed"], stems, strict=True):
        assert p["source_id"] == s["id"] and p["timeline_start"] == 44100
        assert p["duration"] == s["frames"]
        assert p["publishable"] is False and any(
            "test double" in b for b in p["publishing_blockers"]
        )
    assert {c["id"] for c in body["project"]["clips"]} >= {p["clip_id"] for p in body["placed"]}
    # The clips are playable: the engine renders them (no UI mixing involved).
    wav = client.get("/api/project/render", headers=auth, params={"start": 44100, "end": 88200})
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"
    # Stems are untouched and still removable only after their clips are gone.
    refused = client.delete(f"/api/project/stems/{stems[0]['id']}", headers=auth)
    assert refused.status_code == 409 and body["placed"][0]["clip_id"] in refused.json()["detail"]


def test_placing_original_audio_reports_no_publishing_verdict(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    r = place(client, auth, {"items": [{"source_id": src, "name": "Again"}]})
    assert r.status_code == 200
    only = r.json()["placed"][0]
    assert (
        only["stem"] is None and only["publishable"] is None and only["publishing_blockers"] == []
    )
    assert "Again" in [t["name"] for t in r.json()["project"]["tracks"]]


@pytest.mark.parametrize(
    "body,status",
    [
        ({}, 422),
        ({"items": []}, 422),
        ({"items": [{"source_id": "nope"}]}, 422),
        ({"items": [{"source_id": "src_0123456789ab"}]}, 404),
        ({"items": [{"source_id": "src_0123456789ab"}] * 17}, 422),
        ({"at": -1, "items": [{"source_id": "src_0123456789ab"}]}, 422),
        ({"at": 1.5, "items": [{"source_id": "src_0123456789ab"}]}, 422),
        ({"at": 1.0, "items": [{"source_id": "src_0123456789ab"}]}, 422),
        ({"items": [{"source_id": "src_0123456789ab", "path": "C:/x.wav"}]}, 422),
        ({"items": [{"source_id": "src_0123456789ab", "track_id": ""}]}, 422),
        ({"items": [{"source_id": "src_0123456789ab"}], "extra": 1}, 422),
    ],
)
def test_invalid_placement_requests_change_nothing(
    ready: tuple[TestClient, dict[str, str], str], body: dict[str, Any], status: int
) -> None:
    client, auth, _src = ready
    before = (project_root(client) / "project.json").read_bytes()
    assert place(client, auth, body).status_code == status
    assert (project_root(client) / "project.json").read_bytes() == before


def test_placement_without_a_project_is_a_clear_conflict(
    sep_client: TestClient, auth: dict[str, str]
) -> None:
    r = place(sep_client, auth, {"items": [{"source_id": "src_0123456789ab"}]})
    assert r.status_code == 409 and "No project is open" in r.json()["detail"]


def test_a_missing_stem_file_is_refused_with_a_conflict(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    stem = stems_of(client, auth)[0]
    from tests.test_api_separation import engine

    stored = engine(client).project.read(lambda _r, p: p.source(stem["id"]).stored_path)
    path = project_root(client) / stored
    path.chmod(stat.S_IWRITE)
    path.unlink()
    before = (project_root(client) / "project.json").read_bytes()
    r = place(client, auth, {"items": [{"source_id": stem["id"]}]})
    assert r.status_code == 409 and "missing" in r.json()["detail"]
    assert (project_root(client) / "project.json").read_bytes() == before
    assert str(project_root(client)) not in r.text


# --- review round: item limit, ids from other projects ---------------------------------------


def test_the_item_limit_is_enforced_at_the_boundary(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    sixteen = place(client, auth, {"items": [{"source_id": src}] * 16})
    assert sixteen.status_code == 200 and len(sixteen.json()["placed"]) == 16
    clips = len(sixteen.json()["project"]["clips"])
    before = (project_root(client) / "project.json").read_bytes()
    seventeen = place(client, auth, {"items": [{"source_id": src}] * 17})
    assert seventeen.status_code == 422
    assert (project_root(client) / "project.json").read_bytes() == before
    assert clips == 1 + 16


def test_ids_from_another_project_reach_nothing(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src_a = import_source(sep_client, auth, noise(tmp_path / "a.wav"))
    track_a = sep_client.get("/api/project", headers=auth).json()["tracks"][0]["id"]
    assert sep_client.post("/api/project/close", headers=auth).status_code == 204

    other = sep_client.post("/api/projects", headers=auth, json={"name": "B", "sample_rate": RATE})
    assert other.status_code == 200
    src_b = import_source(sep_client, auth, noise(tmp_path / "b.wav", seed=9))
    before = (project_root(sep_client) / "project.json").read_bytes()

    assert place(sep_client, auth, {"items": [{"source_id": src_a}]}).status_code == 404
    r = place(sep_client, auth, {"items": [{"source_id": src_b, "track_id": track_a}]})
    assert r.status_code == 404 and "Track not found" in r.json()["detail"]
    assert (project_root(sep_client) / "project.json").read_bytes() == before
