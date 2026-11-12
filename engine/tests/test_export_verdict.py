"""Export verdict (S4i): what an export contains and whether model licenses block publishing.

The verdict is read-only and never restricts a local export. Only the mid/side test double
exists, so the blocked case here is the test double; nothing is a real separation.
"""

# ruff: noqa: F811  (fixtures imported from the S3 test module are used as arguments)

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from tests.conftest import wait_for_job
from tests.test_api_separation import (  # noqa: F401  (fixtures)
    project_root,
    ready,
    sep_client,
    separate_ok,
    stems_of,
)
from xsample.project import layout

Ready = tuple[TestClient, dict[str, str], str]


def verdict(client: TestClient, auth: dict[str, str], **q: Any) -> dict[str, Any]:
    r = client.get("/api/project/export-verdict", headers=auth, params=q)
    assert r.status_code == 200, r.text
    out: dict[str, Any] = r.json()
    return out


def view(client: TestClient, auth: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = client.get("/api/project", headers=auth).json()
    return out


def place_stems(client: TestClient, auth: dict[str, str], src: str) -> list[dict[str, Any]]:
    separate_ok(client, auth, src)
    stems = stems_of(client, auth)
    r = client.post(
        "/api/project/placements",
        headers=auth,
        json={"at": 0, "items": [{"source_id": s["id"]} for s in stems]},
    )
    assert r.status_code == 200, r.text
    return stems


def track_of(v: dict[str, Any], source_id: str) -> str:
    return next(str(c["track_id"]) for c in v["clips"] if c["source_id"] == source_id)


def test_ordinary_audio_is_not_blocked_and_not_declared_cleared(ready: Ready) -> None:
    client, auth, src = ready
    v = verdict(client, auth, kind="selection", start=0, end=1000)
    assert v["local"]["allowed"] is True and v["empty"] is False
    assert [s["source_id"] for s in v["sources"]] == [src]
    only = v["sources"][0]
    assert only["kind"] == "audio" and only["publishable"] is None and only["clearance"] is None
    assert v["publishing"]["blocked"] is False and v["publishing"]["reasons"] == []
    assert "does not check your rights" in v["publishing"]["unchecked"][0]


def test_a_test_double_stem_blocks_publishing_but_never_local_export(ready: Ready) -> None:
    client, auth, src = ready
    stems = place_stems(client, auth, src)
    length = view(client, auth)["length_samples"]
    v = verdict(client, auth, kind="selection", start=0, end=length)
    assert {s["source_id"] for s in v["sources"]} == {src, *(s["id"] for s in stems)}
    stem_rows = [s for s in v["sources"] if s["kind"] == "stem"]
    assert len(stem_rows) == 2
    for row in stem_rows:
        listed = next(s for s in stems if s["id"] == row["source_id"])
        assert row["test_double"] is True and row["publishable"] is False
        assert row["blockers"] == listed["publishing_blockers"] != []
        assert row["clearance"] == listed["license"]["clearance"]
        assert row["model_id"] == listed["provenance"]["model_id"]
    assert v["publishing"]["blocked"] is True
    assert len(v["publishing"]["reasons"]) == sum(len(r["blockers"]) for r in stem_rows)
    assert all(": " in reason for reason in v["publishing"]["reasons"])
    assert v["local"]["allowed"] is True

    # Local export of that same content succeeds.
    r = client.post(
        "/api/project/exports",
        headers=auth,
        json={"kind": "selection", "start": 0, "end": 4410, "subtype": "PCM_16"},
    )
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    out = job["result"]["processing"]["output"]
    assert out["clipped_samples"] == job["result"]["clipped_samples"] and out["peak"] > 0.0


def test_only_audible_tracks_and_clips_in_range_count(ready: Ready) -> None:
    client, auth, src = ready
    stems = place_stems(client, auth, src)
    v0 = view(client, auth)
    length = v0["length_samples"]

    def patch(track: str, **body: Any) -> None:
        r = client.patch(f"/api/project/tracks/{track}", headers=auth, json=body)
        assert r.status_code == 200, r.text

    def ids(**q: Any) -> set[str]:
        return {s["source_id"] for s in verdict(client, auth, kind="selection", **q)["sources"]}

    # Muted stems are not in the export: only the original remains and nothing is blocked.
    for s in stems:
        patch(track_of(v0, s["id"]), muted=True)
    v = verdict(client, auth, kind="selection", start=0, end=length)
    assert {s["source_id"] for s in v["sources"]} == {src} and not v["publishing"]["blocked"]

    # Solo one stem: only it counts. Zero gain on it: nothing audible at all.
    first = track_of(v0, stems[0]["id"])
    patch(first, muted=False, solo=True)
    assert ids(start=0, end=length) == {stems[0]["id"]}
    patch(first, gain=0.0)
    v = verdict(client, auth, kind="selection", start=0, end=length)
    assert v["empty"] is True and v["sources"] == [] and v["publishing"]["blocked"] is False
    assert v["publishing"]["unchecked"] == []
    patch(first, gain=1.0, solo=False)

    # A range that no clip of a track covers leaves that track out.
    original_clip = next(c for c in v0["clips"] if c["source_id"] == src)
    r = client.post(
        f"/api/project/clips/{original_clip['id']}/trim",
        headers=auth,
        json={"start": 0, "end": 1000},
    )
    assert r.status_code == 200, r.text
    assert ids(start=2000, end=3000) == {stems[0]["id"]}
    assert ids(start=999, end=1001) == {src, stems[0]["id"]}
    assert ids(start=1000, end=1001) == {stems[0]["id"]}


def test_a_sample_is_judged_by_its_own_source(ready: Ready) -> None:
    client, auth, src = ready
    stems = place_stems(client, auth, src)
    v0 = view(client, auth)
    clip = next(c for c in v0["clips"] if c["source_id"] == stems[0]["id"])
    r = client.post(
        f"/api/project/clips/{clip['id']}/slice",
        headers=auth,
        json={"start": 100, "end": 2000, "name": "bit"},
    )
    assert r.status_code == 200, r.text
    sample = r.json()["samples"][0]["id"]
    v = verdict(client, auth, kind="sample", sample_id=sample)
    assert [s["source_id"] for s in v["sources"]] == [stems[0]["id"]]
    assert v["publishing"]["blocked"] is True and v["kind"] == "sample"


def test_the_verdict_changes_nothing_and_validates_its_input(ready: Ready) -> None:
    client, auth, src = ready
    place_stems(client, auth, src)
    manifest = project_root(client) / layout.MANIFEST
    before = manifest.read_bytes()
    revision = view(client, auth)["revision"]
    for _ in range(3):
        verdict(client, auth, kind="selection", start=0, end=100)
    assert manifest.read_bytes() == before and view(client, auth)["revision"] == revision

    def status(**q: Any) -> int:
        return client.get("/api/project/export-verdict", headers=auth, params=q).status_code

    assert status(kind="selection") == 422
    assert status(kind="selection", start=5, end=5) == 422
    assert status(kind="selection", start=-1, end=5) == 422
    assert status(kind="sample") == 422
    assert status(kind="sample", sample_id="smp_missing") == 422
    assert status(kind="other", start=0, end=5) == 422
    assert client.get(
        "/api/project/export-verdict", params={"kind": "selection", "start": 0, "end": 5}
    ).status_code in (401, 403)
