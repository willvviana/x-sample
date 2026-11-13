"""Release sheets (requirement 14, first slice): metadata and provenance for an exported file.

A sheet records facts and never declares a release cleared. Only the mid/side test double
exists, so the blocked case is the test double.
"""

# ruff: noqa: F811  (fixtures imported from the S3 test module are used as arguments)

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.conftest import wait_for_job
from tests.test_api_separation import (  # noqa: F401  (fixtures)
    engine,
    project_root,
    ready,
    sep_client,
)
from tests.test_export_verdict import place_stems, track_of, view
from xsample.project import layout, release

Ready = tuple[TestClient, dict[str, str], str]
META = {"title": "First light", "artist": "W"}


def export(client: TestClient, auth: dict[str, str], **body: Any) -> str:
    r = client.post(
        "/api/project/exports",
        headers=auth,
        json={"kind": "selection", "start": 0, "end": 4410, **body},
    )
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    name = str(job["result"]["filename"])
    # The job is finished a moment before its record is in the project.
    for _ in range(200):
        if any(e["filename"] == name for e in view(client, auth)["exports"]):
            return name
        import time

        time.sleep(0.05)
    raise AssertionError("export record did not appear")


def sheet(client: TestClient, auth: dict[str, str], name: str, **meta: Any) -> dict[str, Any]:
    r = client.post(f"/api/project/exports/{name}/release", headers=auth, json={**META, **meta})
    assert r.status_code == 200, r.text
    out: dict[str, Any] = r.json()
    return out


def test_a_sheet_records_the_file_its_sources_and_the_metadata(ready: Ready) -> None:
    client, auth, src = ready
    name = export(client, auth, subtype="PCM_16")
    path = project_root(client) / layout.EXPORTS / name
    audio_before = path.read_bytes()

    s = sheet(client, auth, name, year=2026, genre="ambient", notes="demo")
    assert s["schema"] == release.SCHEMA and s["project"]["name"] == "Sep"
    assert s["metadata"]["title"] == "First light" and s["metadata"]["release_type"] == "single"
    f = s["file"]
    assert f["filename"] == name and f["sha256"] == hashlib.sha256(audio_before).hexdigest()
    assert f["size_bytes"] == len(audio_before) and f["frames"] == 4410
    assert f["duration_s"] == 0.1 and f["subtype"] == "PCM_16"
    assert f["clipped_samples"] == 0 and 0 < f["peak"] <= 1.0
    assert s["contents_recorded"] is True
    assert [(x["source_id"], x["origin"], x["stem"]) for x in s["sources"]] == [
        (src, "import", None)
    ]
    assert s["sources"][0]["sha256"] == view(client, auth)["sources"][0]["sha256"]

    # Never a clearance: not blocked by a model license, rights not confirmed, and said so.
    pub = s["publishing"]
    assert pub["status"] == "no_model_license_blocker" and pub["reasons"] == []
    assert pub["rights_confirmed_by_user"] is False and "not confirmed" in pub["notes"][0]
    assert "not a legal clearance" in s["disclaimer"]
    assert "cleared" not in json.dumps(s["publishing"]).lower()

    # The sheet is a file next to the export; the audio is untouched; GET returns the same.
    on_disk = json.loads((path.parent / (name + release.SUFFIX)).read_text("utf-8"))
    assert on_disk == s and path.read_bytes() == audio_before
    r = client.get(f"/api/project/exports/{name}/release", headers=auth)
    assert r.status_code == 200 and r.json() == s

    confirmed = sheet(client, auth, name, rights_confirmed=True)
    assert confirmed["publishing"]["rights_confirmed_by_user"] is True
    assert "did not verify" in confirmed["publishing"]["notes"][0]
    assert confirmed["publishing"]["status"] == "no_model_license_blocker"


def test_a_file_made_from_test_double_stems_is_blocked_whatever_the_user_confirms(
    ready: Ready,
) -> None:
    client, auth, src = ready
    stems = place_stems(client, auth, src)
    v = view(client, auth)
    r = client.patch(f"/api/project/tracks/{track_of(v, src)}", headers=auth, json={"muted": True})
    assert r.status_code == 200
    name = export(client, auth)
    s = sheet(client, auth, name, rights_confirmed=True)
    assert {x["source_id"] for x in s["sources"]} == {x["id"] for x in stems}, "muted: left out"
    for row in s["sources"]:
        listed = next(x for x in stems if x["id"] == row["source_id"])
        assert row["stem"]["test_double"] is True
        assert row["stem"]["blockers"] == listed["publishing_blockers"] != []
        assert row["stem"]["model_id"] == listed["provenance"]["model_id"]
    assert s["publishing"]["status"] == "blocked"
    assert len(s["publishing"]["reasons"]) >= 2


def test_unknown_contents_are_reported_as_unknown_not_as_unblocked(ready: Ready) -> None:
    client, auth, src = ready
    stems = place_stems(client, auth, src)
    name = export(client, auth)
    svc = engine(client).project

    # A stem that was in the file is removed from the project afterwards.
    v = view(client, auth)
    for clip in [c for c in v["clips"] if c["source_id"] == stems[0]["id"]]:
        assert client.delete(f"/api/project/clips/{clip['id']}", headers=auth).status_code == 200
    assert client.delete(f"/api/project/stems/{stems[0]['id']}", headers=auth).status_code == 200
    s = sheet(client, auth, name)
    gone = next(x for x in s["sources"] if x["source_id"] == stems[0]["id"])
    assert gone["in_project"] is False and gone["name"] is None
    assert s["publishing"]["status"] == "blocked", "the remaining stem still blocks"
    assert any("no longer in the project" in r for r in s["publishing"]["reasons"])

    # An export made before contents were recorded: unknown, with the way to fix it.
    def forget(p: Any) -> None:
        for e in p.exports:
            e.processing.params.pop("sources", None)

    svc.edit(forget)
    s = sheet(client, auth, name)
    assert s["contents_recorded"] is False and s["sources"] == []
    assert s["publishing"]["status"] == "unknown"
    assert "export it again" in s["publishing"]["reasons"][0]


def test_metadata_is_validated_and_files_cannot_be_reached_outside_exports(ready: Ready) -> None:
    client, auth, _src = ready
    name = export(client, auth)

    def post(target: str, **meta: Any) -> int:
        return client.post(
            f"/api/project/exports/{target}/release", headers=auth, json={**META, **meta}
        ).status_code

    assert post(name, release_type="album") == 422, "an album needs its name and track number"
    assert post(name, release_type="album", album="LP", track_number=3, track_total=2) == 422
    assert post(name, release_type="album", album="LP", track_number=2, track_total=9) == 200
    assert post(name, isrc="not-an-isrc") == 422
    assert post(name, isrc="BRABC2600001") == 200
    assert post(name, title="") == 422
    assert post(name, upload=True) == 422, "unknown fields are refused"
    assert post("missing.wav") == 404
    assert post("project.json") == 404
    assert post("..%2Fproject.json") in (404, 422)
    assert client.get("/api/project/exports/missing.wav/release", headers=auth).status_code == 404
    other = export(client, auth)
    assert client.get(f"/api/project/exports/{other}/release", headers=auth).status_code == 404
    for method in ("get", "post"):
        assert getattr(client, method)(f"/api/project/exports/{name}/release").status_code in (
            401,
            403,
        )
    files = sorted(p.name for p in (project_root(client) / layout.EXPORTS).iterdir())
    assert files == sorted([name, name + release.SUFFIX, other]), "nothing else was written"
    assert Path(name).suffix == ".wav"
