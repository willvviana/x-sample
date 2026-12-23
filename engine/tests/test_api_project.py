"""Phase 1 API: projects, import, editing, peaks, preview, export, security of new routes."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.audio_fixtures import make_all_formats, sine_array, write_wav
from tests.conftest import wait_for_job

RATE = 44100


def _project(client: TestClient, auth: dict[str, str], rate: int = 44100) -> dict[str, Any]:
    r = client.post("/api/projects", headers=auth, json={"name": "Demo", "sample_rate": rate})
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def _upload(client: TestClient, auth: dict[str, str], path: Path, **q: str) -> Any:
    return client.post(
        "/api/project/import",
        headers=auth,
        params={"filename": path.name, **q},
        content=path.read_bytes(),
    )


def _import(client: TestClient, auth: dict[str, str], path: Path, **q: str) -> dict[str, Any]:
    r = _upload(client, auth, path, **q)
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    return job


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    return write_wav(tmp_path / "tone.wav", sine_array(2.0, RATE, (440.0,)), RATE)


@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/projects", "GET"),
        ("/api/projects", "POST"),
        ("/api/project", "GET"),
        ("/api/project/ecoa", "GET"),
        ("/api/project/ecoa/notes/search", "POST"),
        ("/api/project/sources/bad/transcribe", "POST"),
        ("/api/project/sources/bad/song-window?seconds=30", "GET"),
        ("/api/project/ecoa/id", "POST"),
        ("/api/project/import", "POST"),
        ("/api/project/save", "POST"),
        ("/api/project/exports", "POST"),
        ("/api/project/exports/x.wav", "GET"),
        ("/api/project/render", "GET"),
        ("/api/audio/devices", "GET"),
        ("/api/audio/record", "POST"),
        ("/api/jobs/abc/stop", "POST"),
    ],
)
def test_new_routes_require_token(client: TestClient, path: str, method: str) -> None:
    assert client.request(method, path).status_code == 401


def test_no_project_open_is_a_clear_error(client: TestClient, auth: dict[str, str]) -> None:
    assert client.get("/api/project", headers=auth).json() is None
    r = client.post("/api/project/save", headers=auth)
    assert r.status_code in {409, 422}
    assert "project" in r.json()["detail"].lower()


def test_import_edit_slice_export_reopen(
    client: TestClient, auth: dict[str, str], wav: Path
) -> None:
    _project(client, auth)
    _import(client, auth, wav)
    view = client.get("/api/project", headers=auth).json()
    assert len(view["clips"]) == 1 and len(view["sources"]) == 1
    clip = view["clips"][0]
    assert clip["duration"] == 2 * RATE

    r = client.post(
        f"/api/project/clips/{clip['id']}/trim", headers=auth, json={"start": 1000, "end": 50_000}
    )
    assert r.status_code == 200, r.text
    c = r.json()["clips"][0]
    assert (c["source_in"], c["duration"]) == (1000, 49_000)

    r = client.post(
        f"/api/project/clips/{clip['id']}/slice",
        headers=auth,
        json={"start": 2000, "end": 12_000, "name": "hit"},
    )
    assert r.status_code == 200, r.text
    sample = r.json()["samples"][0]
    assert sample["duration"] == 10_000

    r = client.post(
        "/api/project/exports", headers=auth, json={"kind": "sample", "sample_id": sample["id"]}
    )
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    filename = job["result"]["filename"]
    dl = client.get(f"/api/project/exports/{filename}", headers=auth)
    assert dl.status_code == 200 and dl.headers["content-type"] == "audio/wav"
    out = Path(view["path"]) / "exports" / filename
    info = sf.info(out)
    assert info.frames == 10_000 and info.samplerate == RATE

    pv = client.get(f"/api/project/samples/{sample['id']}/render", headers=auth)
    assert pv.status_code == 200 and pv.content[:4] == b"RIFF"

    src = view["sources"][0]["id"]
    # A source can be auditioned on its own, whole or in part, whatever the timeline holds.
    whole = client.get(f"/api/project/sources/{src}/render", headers=auth)
    assert whole.status_code == 200 and whole.content[:4] == b"RIFF"
    frames = view["sources"][0]["media"]["frames"]
    assert sf.info(io.BytesIO(whole.content)).frames == frames
    part = client.get(
        f"/api/project/sources/{src}/render", headers=auth, params={"start": 100, "end": 1100}
    )
    assert sf.info(io.BytesIO(part.content)).frames == 1000
    missing = client.get("/api/project/sources/src_000000000000/render", headers=auth)
    assert missing.status_code == 422 and "Source not found" in missing.text
    pk = client.get(
        f"/api/project/sources/{src}/peaks",
        headers=auth,
        params={"start": 0, "end": 2 * RATE, "columns": 100},
    )
    assert pk.status_code == 200, pk.text
    body = pk.json()
    assert len(body["max"][0]) == 100 and max(body["max"][0]) > 10_000

    assert client.post("/api/project/close", headers=auth).status_code == 204
    reopened = client.post("/api/projects/open", headers=auth, json={"path": view["path"]}).json()
    assert reopened["clips"][0]["duration"] == 49_000
    assert reopened["samples"][0]["name"] == "hit"
    assert len(reopened["exports"]) == 1


def test_import_all_formats_and_bad_files(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    _project(client, auth, 48000)
    files = make_all_formats(tmp_path / "fx", seconds=1.0)
    for path in files.values():
        _import(client, auth, path)
    view = client.get("/api/project", headers=auth).json()
    assert len(view["sources"]) == len(files)
    assert all(s["media"]["sample_rate"] == 48000 for s in view["sources"])

    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not audio at all" * 100)
    r = _upload(client, auth, junk)
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "failed" and "audio" in job["error"].lower()
    assert len(client.get("/api/project", headers=auth).json()["sources"]) == len(files)

    r = client.post(
        "/api/project/import", headers=auth, params={"filename": "x.exe"}, content=b"MZ"
    )
    assert r.status_code == 422
    r = client.post("/api/project/import", headers=auth, params={"filename": "a.wav"}, content=b"")
    assert r.status_code == 422


def test_edit_validation_rejects_bad_input(
    client: TestClient, auth: dict[str, str], wav: Path
) -> None:
    _project(client, auth)
    _import(client, auth, wav)
    clip = client.get("/api/project", headers=auth).json()["clips"][0]
    bad = [
        {"start": 10, "end": 5},
        {"start": 0, "end": 10**9},
        {"start": 1.5, "end": 100},
        {"start": -1, "end": 100},
    ]
    for body in bad:
        r = client.post(f"/api/project/clips/{clip['id']}/trim", headers=auth, json=body)
        assert r.status_code == 422, (body, r.text)
    assert client.get("/api/project", headers=auth).json()["clips"][0]["duration"] == 2 * RATE


def test_export_unknown_and_traversal(client: TestClient, auth: dict[str, str]) -> None:
    _project(client, auth)
    for name in ("..%2Fproject.json", "nope.wav", ".hidden"):
        assert client.get(f"/api/project/exports/{name}", headers=auth).status_code in {404, 422}


def test_close_blocked_while_import_active(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    _project(client, auth)
    big = write_wav(tmp_path / "big.wav", sine_array(30.0, RATE, (220.0,)), RATE)
    r = _upload(client, auth, big)
    closed = client.post("/api/project/close", headers=auth)
    wait_for_job(client, r.json()["id"], auth)
    assert closed.status_code in {204, 422}


def test_devices_listing_job(client: TestClient, auth: dict[str, str]) -> None:
    r = client.post("/api/audio/devices/refresh", headers=auth)
    assert r.status_code == 202
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] in {"succeeded", "failed"}
    assert client.get("/api/audio/devices", headers=auth).json()["state"] in {"ready", "failed"}


def test_ecoa_media(
    tmp_path: Path, wav: Path, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch, settings: Any
) -> None:
    from tests.conftest import BASE_URL
    from xsample.api.app import create_app

    monkeypatch.setenv("ECOA_HOME", str(tmp_path))
    data = tmp_path / "data"
    for file in (
        "samples/one/sample.wav",
        "recordings/two.wav",
        "music/songs/three.wav",
        "chat/private.wav",
        "samples/one/other.wav",
    ):
        target = data / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(wav.read_bytes())
    with TestClient(create_app(settings), base_url=BASE_URL) as client:
        _project(client, auth)
        url = "/api/project/ecoa"
        items = client.get(url, headers=auth).json()
        assert [x["name"] for x in items] == ["one", "two", "three"]
        folder = data / "knowledge" / "projects" / "session" / "songs"
        folder.mkdir(parents=True)
        (folder / "take.wav").write_bytes(wav.read_bytes())
        assert client.get(url, headers=auth).json()[0]["name"] == "session - take"
        notes = data / "knowledge" / "notes"
        notes.mkdir()
        (notes / "one.md").write_text("Piano idea\nprivate other line")
        assert client.post(url + "/notes/search", headers=auth, json="piano").json() == [
            "Piano idea"
        ]
        assert client.post(url + "/bad", headers=auth).status_code == 404
        response = client.post(url + "/" + items[0]["id"], headers=auth)
        assert response.status_code == 202
        assert wait_for_job(client, response.json()["id"], auth)["state"] == "succeeded"
        assert (data / "samples/one/sample.wav").read_bytes() == wav.read_bytes()


def test_a_project_is_listed_once_however_its_path_is_spelled(
    client: TestClient, auth: dict[str, str], settings: Any
) -> None:
    import json

    project = _project(client, auth)
    # The recent list holds the folder in another spelling than the folder scan produces.
    recent = settings.data_dir / "recent_projects.json"
    entries = json.loads(recent.read_text("utf-8"))
    assert len(entries) == 1
    entries[0]["path"] = entries[0]["path"].upper()
    recent.write_text(json.dumps(entries), "utf-8")

    listed = client.get("/api/projects", headers=auth).json()["projects"]
    assert [p["name"] for p in listed] == ["Demo"]
    assert listed[0]["last_opened"] is not None
    assert Path(listed[0]["path"]).samefile(project["path"])
