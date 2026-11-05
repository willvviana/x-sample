"""S3: separation API (models, start, job view, stems, removal) and its guarantees."""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import write_wav
from tests.conftest import BASE_URL, TOKEN, wait_for_job
from tests.test_stems import put_on_timeline
from xsample.api.app import EngineState, create_app
from xsample.audio.errors import AudioError
from xsample.config import EngineSettings
from xsample.separation import job as sep_job
from xsample.separation.builtin import MID_SIDE_ID, NAN_ID, SLOW_ID, default_registry
from xsample.separation.registry import LicenseBlocked, purpose_blockers

RATE = 44100


@pytest.fixture
def sep_client(settings: EngineSettings) -> Iterator[TestClient]:
    """An engine with the development switch for test separators turned on."""
    with TestClient(
        create_app(replace(settings, enable_test_separators=True)), base_url=BASE_URL
    ) as c:
        yield c


def engine(client: TestClient) -> EngineState:
    state: EngineState = client.app.state.engine  # type: ignore[attr-defined]
    return state


def noise(path: Path, seconds: float = 3.0, rate: int = RATE, seed: int = 4) -> Path:
    rng = np.random.default_rng(seed)
    data = (rng.standard_normal((int(seconds * rate), 2)) * 0.1).astype(np.float32)
    return write_wav(path, data, rate, "FLOAT")


def new_project(client: TestClient, auth: dict[str, str], rate: int = RATE) -> None:
    r = client.post("/api/projects", headers=auth, json={"name": "Sep", "sample_rate": rate})
    assert r.status_code == 200, r.text


def import_source(client: TestClient, auth: dict[str, str], path: Path) -> str:
    r = client.post(
        "/api/project/import",
        headers=auth,
        params={"filename": path.name},
        content=path.read_bytes(),
    )
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    source_id = str(job["result"]["source"]["id"])
    # The job is "succeeded" a moment before the engine has applied it to the project.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        view = client.get("/api/project", headers=auth).json()
        if view and any(s["id"] == source_id for s in view["sources"]) and view["clips"]:
            return source_id
        time.sleep(0.02)
    raise AssertionError("the imported source never reached the project")


@pytest.fixture
def ready(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> tuple[TestClient, dict[str, str], str]:
    new_project(sep_client, auth)
    return sep_client, auth, import_source(sep_client, auth, noise(tmp_path / "mix.wav"))


def start(
    client: TestClient,
    auth: dict[str, str],
    source_id: str,
    model: str = MID_SIDE_ID,
    purpose: str = "local_edit",
    **extra: Any,
) -> Any:
    return client.post(
        f"/api/project/sources/{source_id}/separate",
        headers=auth,
        json={"model_id": model, "purpose": purpose, **extra},
    )


def wait_complete(
    client: TestClient, auth: dict[str, str], job_id: str, timeout: float = 60.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"/api/separation/jobs/{job_id}", headers=auth).json()
        if job["complete"]:
            return job
        time.sleep(0.05)
    raise AssertionError(f"separation {job_id} did not complete")


def separate_ok(
    client: TestClient, auth: dict[str, str], source_id: str, model: str = MID_SIDE_ID
) -> dict[str, Any]:
    r = start(client, auth, source_id, model)
    assert r.status_code == 202, r.text
    return wait_complete(client, auth, r.json()["id"])


def stems_of(client: TestClient, auth: dict[str, str], **q: Any) -> list[dict[str, Any]]:
    r = client.get("/api/project/stems", headers=auth, params=q)
    assert r.status_code == 200, r.text
    out: list[dict[str, Any]] = r.json()["stems"]
    return out


def project_root(client: TestClient) -> Path:
    return engine(client).project.root()


def staging(client: TestClient) -> list[str]:
    base = project_root(client) / sep_job.STAGING
    return sorted(c.name for c in base.iterdir()) if base.exists() else []


# --- authentication and request guards ------------------------------------------------------


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/separation/models"),
        ("POST", "/api/project/sources/src_0123456789ab/separate"),
        ("GET", "/api/separation/jobs/0123456789ab"),
        ("GET", "/api/project/stems"),
        ("DELETE", "/api/project/stems/src_0123456789ab"),
    ],
)
def test_every_separation_route_requires_the_token(
    client: TestClient, auth: dict[str, str], method: str, path: str
) -> None:
    assert client.request(method, path).status_code == 401
    assert client.request(method, path, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert (
        client.request(method, path, headers={**auth, "Origin": "https://evil.example"}).status_code
        == 403
    )
    assert client.request(method, path, headers={**auth, "Host": "evil.example"}).status_code == 403


def test_a_foreign_origin_cannot_start_a_separation(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    r = client.post(
        f"/api/project/sources/{src}/separate",
        headers={**auth, "Origin": "https://evil.example"},
        json={"model_id": MID_SIDE_ID, "purpose": "local_edit"},
    )
    assert r.status_code == 403
    assert not [
        j for j in client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]


# --- models --------------------------------------------------------------------------------


def test_test_models_are_hidden_unless_the_development_switch_is_on(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    body = client.get("/api/separation/models", headers=auth).json()
    assert body == {"test_models_enabled": False, "models": []}

    new_project(client, auth)
    src = import_source(client, auth, noise(tmp_path / "m.wav"))
    hidden = start(client, auth, src, MID_SIDE_ID)
    unknown = start(client, auth, src, "no-such-model")
    assert hidden.status_code == unknown.status_code == 404
    assert "Unknown or unavailable" in hidden.json()["detail"]
    assert hidden.json()["detail"].replace(MID_SIDE_ID, "X") == unknown.json()["detail"].replace(
        "no-such-model", "X"
    ), "a hidden test double answers like an unknown id"
    assert not [
        j for j in client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]


def test_the_default_settings_keep_test_separators_off() -> None:
    assert EngineSettings(token=TOKEN).enable_test_separators is False


def test_listing_with_the_switch_on_never_claims_real_separation(
    sep_client: TestClient, auth: dict[str, str]
) -> None:
    body = sep_client.get("/api/separation/models", headers=auth).json()
    assert body["test_models_enabled"] is True
    by_id = {m["id"]: m for m in body["models"]}
    assert MID_SIDE_ID in by_id
    for m in body["models"]:
        assert m["test_double"] is True and m["genuine_separation"] is False
        assert "does not separate vocals or instruments" in m["note"]
        assert set(m["stems"]) == {"center", "sides"}
        assert m["license"]["purposes"]["local_edit"]["allowed"] is True
        pub = m["license"]["purposes"]["publishing"]
        assert pub["allowed"] is False and any("test double" in r for r in pub["reasons"])
        cpu, dml = m["backends"]
        assert cpu["id"] == "cpu" and cpu["verified_for_model"] is True
        assert dml["id"] == "directml" and dml["supported_by_model"] is False
        assert dml["verified_for_model"] is False
    names = {s for m in body["models"] for s in m["stems"]}
    assert names.isdisjoint({"vocals", "drums", "bass", "other", "piano", "guitar"})


# --- starting a separation: validation ---------------------------------------------------------


@pytest.mark.parametrize(
    "source,body,status",
    [
        ("src_zzzzzzzzzzzz", {"model_id": MID_SIDE_ID, "purpose": "local_edit"}, 422),
        (
            "..%2F..%2Fx",
            {"model_id": MID_SIDE_ID, "purpose": "local_edit"},
            404,
        ),  # no route matches
        ("SRC_0123456789AB", {"model_id": MID_SIDE_ID, "purpose": "local_edit"}, 422),
        ("OK", {"model_id": "../../etc", "purpose": "local_edit"}, 422),
        ("OK", {"model_id": "Has Space", "purpose": "local_edit"}, 422),
        ("OK", {"model_id": MID_SIDE_ID}, 422),  # purpose is required
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "research_eval"}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "anything"}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "backend": "cuda"}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "backend": "directml"}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "overlap": 0.9}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "overlap": -0.1}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "project_dir": "C:/x"}, 422),
        ("OK", {"model_id": MID_SIDE_ID, "purpose": "local_edit", "allow_test_double": True}, 422),
        ("src_0123456789ab", {"model_id": MID_SIDE_ID, "purpose": "local_edit"}, 404),
    ],
)
def test_invalid_start_requests_are_rejected_before_any_job(
    ready: tuple[TestClient, dict[str, str], str], source: str, body: dict[str, Any], status: int
) -> None:
    client, auth, src = ready
    r = client.post(
        f"/api/project/sources/{src if source == 'OK' else source}/separate",
        headers=auth,
        json=body,
    )
    assert r.status_code == status, r.text
    assert not [
        j for j in client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]
    assert staging(client) == []


def test_starting_without_an_open_project_is_a_clear_error(
    sep_client: TestClient, auth: dict[str, str]
) -> None:
    r = start(sep_client, auth, "src_0123456789ab")
    assert r.status_code == 409 and "No project is open" in r.json()["detail"]


def test_publishing_is_refused_for_a_test_double_by_the_engine(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    r = start(client, auth, src, purpose="publishing")
    assert r.status_code == 403
    assert "test double" in r.json()["detail"] and "publishing" in r.json()["detail"]
    assert not [
        j for j in client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]
    assert stems_of(client, auth) == []


def test_publishing_with_unresolved_rights_is_refused_and_confirmed_rights_pass() -> None:
    from dataclasses import replace as dc_replace

    from xsample.separation.rights import Rights

    info = default_registry().info(MID_SIDE_ID)
    real = dc_replace(info, test_double=False)
    assert purpose_blockers(real, "publishing") == []
    for aspect in ("weights_license", "commercial_use", "training_data"):
        for value in (Rights.UNRESOLVED, Rights.RESTRICTED):
            weak = dc_replace(real, license=dc_replace(real.license, **{aspect: value}))
            assert purpose_blockers(weak, "publishing"), (aspect, value)
    assert purpose_blockers(info, "publishing")  # the double itself


def test_the_worker_also_refuses_publishing_a_test_double(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, _auth, src = ready
    state = engine(client)
    media = state.project.read(lambda _r, p: p.source(src).media)
    assert media is not None
    with pytest.raises(AudioError, match="test double"):
        sep_job.run_separation(
            project_dir=str(project_root(client)),
            run_id="a" * 32,
            source_id=src,
            media_path=media.path,
            media_sha256=media.pcm_sha256,
            sample_rate=RATE,
            frames=media.frames,
            model_id=MID_SIDE_ID,
            purpose="publishing",
            backend="cpu",
            overlap=None,
            allow_test_double=True,
            progress=lambda *_: None,
            cancelled=lambda: False,
        )
    registry = default_registry()
    with pytest.raises(LicenseBlocked):
        registry.open(MID_SIDE_ID, "publishing")


def test_a_stem_cannot_be_separated_again_yet(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    stem = stems_of(client, auth)[0]["id"]
    r = start(client, auth, stem)
    assert r.status_code == 422 and "stem" in r.json()["detail"]


def test_audio_with_another_sample_rate_than_the_model_is_refused(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth, rate=48000)
    src = import_source(sep_client, auth, noise(tmp_path / "m48.wav", rate=48000))
    r = start(sep_client, auth, src)
    assert r.status_code == 422 and "48000 Hz" in r.json()["detail"]


def test_a_missing_original_is_refused_with_a_clear_conflict(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    stored = project_root(client) / engine(client).project.read(
        lambda _r, p: p.source(src).stored_path
    )
    stored.chmod(stat.S_IWRITE)
    stored.unlink()
    r = start(client, auth, src)
    assert r.status_code == 409 and "missing" in r.json()["detail"]


def test_not_enough_disk_space_is_507_and_starts_nothing(
    ready: tuple[TestClient, dict[str, str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, auth, src = ready
    monkeypatch.setattr("xsample.separation.disk.free_bytes", lambda _p: 1024)
    r = start(client, auth, src)
    assert r.status_code == 507 and "Not enough disk space" in r.json()["detail"]
    assert not [
        j for j in client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]
    assert staging(client) == []


# --- the job lifecycle and promotion result ---------------------------------------------------


def test_a_separation_runs_through_the_job_lifecycle_and_reports_promotion(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    r = start(client, auth, src)
    assert r.status_code == 202
    first = r.json()
    assert first["source_id"] == src and first["model_id"] == MID_SIDE_ID
    assert first["purpose"] == "local_edit" and first["backend"] == "cpu"
    done = wait_complete(client, auth, first["id"])

    assert done["state"] == "succeeded" and done["progress"] == 1.0
    assert done["stems"] == ["center", "sides"]
    promo = done["promotion"]
    assert promo["status"] == "done" and len(promo["added"]) == 2 and promo["error"] is None
    stems = stems_of(client, auth)
    assert sorted(s["id"] for s in stems) == sorted(promo["added"])
    assert staging(client) == []

    # The generic job routes show the same outcome and leak no path.
    generic = client.get(f"/api/jobs/{first['id']}", headers=auth).json()
    text = json.dumps(generic)
    assert str(project_root(client)) not in text and "cache" not in text
    assert "run_id" not in generic["params"] and "project_dir" not in generic["params"]
    assert generic["result"]["promotion"]["status"] == "done"
    listed = [j for j in client.get("/api/jobs", headers=auth).json() if j["id"] == first["id"]]
    assert "project_dir" not in json.dumps(listed)


def test_the_separation_job_view_exposes_no_paths(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    done = separate_ok(client, auth, src)
    text = json.dumps(done)
    for forbidden in (str(project_root(client)), "cache", "sources/", "separation.json", "\\\\"):
        assert forbidden not in text
    assert set(done) == {
        "id", "state", "progress", "message", "error", "source_id", "model_id", "purpose",
        "backend", "stems", "phase", "promotion", "complete", "created_at", "started_at",
        "finished_at",
    }  # fmt: skip


def test_the_job_view_of_other_kinds_or_ids_is_not_found(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, _src = ready
    other = client.post(
        "/api/jobs", headers=auth, json={"kind": "smoke_inference", "params": {}}
    )  # any non-separation job
    if other.status_code == 202:
        assert (
            client.get(f"/api/separation/jobs/{other.json()['id']}", headers=auth).status_code
            == 404
        )
    assert client.get("/api/separation/jobs/0123456789ab", headers=auth).status_code == 404
    assert client.get("/api/separation/jobs/not-an-id", headers=auth).status_code == 422


def test_repeating_a_finished_separation_adds_nothing(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    first = separate_ok(client, auth, src)
    again = separate_ok(client, auth, src)
    assert again["promotion"]["status"] == "done"
    assert sorted(again["promotion"]["existing"]) == sorted(first["promotion"]["added"])
    assert again["promotion"]["added"] == []
    assert len(stems_of(client, auth)) == 2


def test_progress_and_failures_are_reported_and_leave_the_project_unchanged(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    done = separate_ok(client, auth, src, NAN_ID)
    assert done["state"] == "failed" and done["error"]
    assert done["promotion"]["status"] == "not_applicable" and done["stems"] == []
    assert stems_of(client, auth) == [] and staging(client) == []


def test_cancelling_a_running_separation_keeps_the_project_unchanged(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "long.wav", seconds=20))
    r = start(sep_client, auth, src, SLOW_ID)
    assert r.status_code == 202
    job_id = r.json()["id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if sep_client.get(f"/api/separation/jobs/{job_id}", headers=auth).json()["progress"] > 0:
            break
        time.sleep(0.05)
    cancelled = sep_client.post(f"/api/jobs/{job_id}/cancel", headers=auth)
    assert cancelled.status_code == 200
    assert "project_dir" not in json.dumps(cancelled.json())
    done = wait_complete(sep_client, auth, job_id)
    assert done["state"] == "cancelled" and done["promotion"]["status"] == "not_applicable"
    assert stems_of(sep_client, auth) == []
    assert staging(sep_client) == []


def test_an_identical_request_joins_the_running_job_and_another_one_conflicts(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "long.wav", seconds=15))
    first = start(sep_client, auth, src, SLOW_ID)
    assert first.status_code == 202
    same = start(sep_client, auth, src, SLOW_ID)
    assert same.status_code == 202 and same.json()["id"] == first.json()["id"]
    other = start(sep_client, auth, src, MID_SIDE_ID)
    assert other.status_code == 409 and "already running" in other.json()["detail"]
    sep_client.post(f"/api/jobs/{first.json()['id']}/cancel", headers=auth)
    wait_complete(sep_client, auth, first.json()["id"])


def test_concurrent_start_requests_create_one_job(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "long.wav", seconds=15))
    results: list[tuple[int, dict[str, Any]]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def go(model: str) -> None:
        barrier.wait()
        r = start(sep_client, auth, src, model)
        with lock:
            results.append((r.status_code, r.json()))

    threads = [threading.Thread(target=go, args=(SLOW_ID,)) for _ in range(4)] + [
        threading.Thread(target=go, args=(MID_SIDE_ID,)) for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    jobs = [
        j for j in sep_client.get("/api/jobs", headers=auth).json() if j["kind"] == "separate_audio"
    ]
    assert len(jobs) == 1, "exactly one job was created"
    ok = [b for s, b in results if s == 202]
    assert ok and {b["id"] for b in ok} == {jobs[0]["id"]}
    assert all(s in {202, 409} for s, _ in results)
    sep_client.post(f"/api/jobs/{jobs[0]['id']}/cancel", headers=auth)
    wait_complete(sep_client, auth, jobs[0]["id"])


def test_a_project_closed_during_the_job_is_never_modified(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "mid.wav", seconds=8))
    root = project_root(sep_client)
    r = start(sep_client, auth, src, SLOW_ID)
    assert r.status_code == 202
    job_id = r.json()["id"]
    assert sep_client.post("/api/project/close", headers=auth).status_code == 204
    manifest = (root / "project.json").read_bytes()
    sources_before = sorted(p.name for p in (root / "sources").iterdir())

    done = wait_complete(sep_client, auth, job_id, timeout=120)

    assert done["state"] == "succeeded"
    assert done["promotion"]["status"] == "discarded"
    assert done["promotion"]["added"] == [] and "closed" in done["promotion"]["error"]
    assert (root / "project.json").read_bytes() == manifest
    assert sorted(p.name for p in (root / "sources").iterdir()) == sources_before
    assert not (root / sep_job.STAGING).exists() or not any((root / sep_job.STAGING).iterdir())
    reopened = sep_client.post("/api/projects/open", headers=auth, json={"path": str(root)})
    assert reopened.status_code == 200
    assert stems_of(sep_client, auth) == []


# --- listing stems -------------------------------------------------------------------------


def test_stems_list_relationships_provenance_license_and_integrity(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    stems = stems_of(client, auth)
    assert [s["stem"] for s in stems] == ["center", "sides"]
    for s in stems:
        assert s["parent_source_id"] == src and s["parent_name"] == "mix.wav"
        assert s["provenance"]["model_id"] == MID_SIDE_ID and s["provenance"]["backend"] == "cpu"
        assert len(s["sha256"]) == 64 and len(s["pcm_sha256"]) == 64
        assert s["test_double"] is True and s["genuine_separation"] is False
        assert "does not separate vocals" in s["note"]
        assert s["publishable"] is False and any(
            "test double" in b for b in s["publishing_blockers"]
        )
        assert s["license"]["purposes"]["publishing"]["allowed"] is False
        assert s["integrity"] == {"status": "ok", "detail": None, "content_verified": False}
        assert s["usage"] == {"clips": [], "samples": [], "derived": [], "corrections": False}
        assert s["removable"] is True
        assert s["sample_rate"] == RATE and s["channels"] == 2
    text = json.dumps(stems)
    assert str(project_root(client)) not in text and "sources/" not in text
    assert [s["id"] for s in stems_of(client, auth, source_id=src)] == [s["id"] for s in stems]
    assert stems_of(client, auth, source_id="src_0123456789ab") == []
    assert (
        client.get("/api/project/stems", headers=auth, params={"source_id": "x"}).status_code == 422
    )


def test_listing_reports_missing_truncated_and_silently_modified_stems(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    a, b = stems_of(client, auth)
    root = project_root(client)
    stored = {s.id: s.stored_path for s in engine(client).project.read(lambda _r, p: p.sources)}

    # Same size, same mtime, one flipped byte: only a verifying listing can see it.
    pa = root / stored[a["id"]]
    st = pa.stat()
    pa.chmod(stat.S_IWRITE)
    data = bytearray(pa.read_bytes())
    data[1000] ^= 0x55
    pa.write_bytes(bytes(data))
    os.utime(pa, ns=(st.st_atime_ns, st.st_mtime_ns))
    quick = {s["id"]: s for s in stems_of(client, auth)}
    assert quick[a["id"]]["integrity"]["status"] == "ok"  # documented limit of the cheap check
    checked = {s["id"]: s for s in stems_of(client, auth, verify="true")}
    assert checked[a["id"]]["integrity"]["status"] == "damaged"
    assert checked[a["id"]]["integrity"]["content_verified"] is True
    assert "checksum" in checked[a["id"]]["integrity"]["detail"]
    assert checked[b["id"]]["integrity"]["status"] == "ok"

    pb = root / stored[b["id"]]
    pb.chmod(stat.S_IWRITE)
    pb.write_bytes(pb.read_bytes()[:5000])
    assert {s["id"]: s for s in stems_of(client, auth)}[b["id"]]["integrity"]["status"] == "damaged"

    pb.unlink()
    got = {s["id"]: s for s in stems_of(client, auth)}[b["id"]]["integrity"]
    assert got["status"] == "missing"


# --- removal -------------------------------------------------------------------------------


def test_removal_validates_ids_and_only_removes_stems(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    assert client.delete("/api/project/stems/src_0123456789ab", headers=auth).status_code == 404
    assert client.delete("/api/project/stems/not-an-id", headers=auth).status_code == 422
    assert client.delete("/api/project/stems/..%2Fx", headers=auth).status_code in {404, 405, 422}
    r = client.delete(f"/api/project/stems/{src}", headers=auth)  # an original, not a stem
    assert r.status_code == 422 and "Only separated stems" in r.json()["detail"]
    assert engine(client).project.read(lambda _r, p: p.source(src)) is not None


def test_a_referenced_stem_cannot_be_removed_and_an_unused_one_can(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    a, b = stems_of(client, auth)
    clip = put_on_timeline(engine(client).project, a["id"])

    listed = {s["id"]: s for s in stems_of(client, auth)}
    assert listed[a["id"]]["usage"]["clips"] == [clip] and listed[a["id"]]["removable"] is False

    manifest = (project_root(client) / "project.json").read_bytes()
    refused = client.delete(f"/api/project/stems/{a['id']}", headers=auth)
    assert refused.status_code == 409 and clip in refused.json()["detail"]
    assert (project_root(client) / "project.json").read_bytes() == manifest, "nothing changed"

    sample = client.post(
        f"/api/project/clips/{clip}/slice", headers=auth, json={"start": 0, "end": 1000}
    )
    assert sample.status_code == 200
    assert client.delete(f"/api/project/clips/{clip}", headers=auth).status_code == 200
    still = client.delete(f"/api/project/stems/{a['id']}", headers=auth)
    assert still.status_code == 409 and "sample" in still.json()["detail"], "a sample still uses it"

    files_before = sorted(p.name for p in (project_root(client) / "sources").iterdir())
    ok = client.delete(f"/api/project/stems/{b['id']}", headers=auth)
    assert ok.status_code == 200
    assert b["id"] not in {s["id"] for s in ok.json()["sources"]}
    assert [s["id"] for s in stems_of(client, auth)] == [a["id"]]
    assert sorted(p.name for p in (project_root(client) / "sources").iterdir()) == files_before, (
        "files stay on disk; garbage collection is a later, explicit step"
    )


def test_a_stem_with_a_child_or_corrections_cannot_be_removed(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    from xsample.project.model import AnalysisCorrections

    client, auth, src = ready
    separate_ok(client, auth, src)
    a, _b = stems_of(client, auth)
    svc = engine(client).project

    svc.edit(lambda p: p.analysis.__setitem__(a["id"], AnalysisCorrections()))
    r = client.delete(f"/api/project/stems/{a['id']}", headers=auth)
    assert r.status_code == 409 and "corrections" in r.json()["detail"]
    svc.edit(lambda p: p.analysis.pop(a["id"]))

    def add_child(p: Any) -> None:
        child = p.source(_b["id"]).model_copy(deep=True)
        assert child.derived is not None
        child.id = "src_" + "c" * 12
        child.derived = child.derived.model_copy(
            update={"parent_source_id": a["id"], "provenance_key": "c" * 32}
        )
        p.sources.append(child)

    svc.edit(add_child)
    r = client.delete(f"/api/project/stems/{a['id']}", headers=auth)
    assert r.status_code == 409 and "made from it" in r.json()["detail"]


def test_removal_races_with_a_new_clip_safely(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, auth, src = ready
    separate_ok(client, auth, src)
    a, _b = stems_of(client, auth)
    svc = engine(client).project
    outcomes: list[int] = []
    barrier = threading.Barrier(2)

    def remove() -> None:
        barrier.wait()
        outcomes.append(client.delete(f"/api/project/stems/{a['id']}", headers=auth).status_code)

    def place() -> None:
        barrier.wait()
        try:
            put_on_timeline(svc, a["id"])
            outcomes.append(-1)
        except Exception:
            outcomes.append(-2)

    ts = [threading.Thread(target=remove), threading.Thread(target=place)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    from xsample.project.model import integrity_problems

    assert integrity_problems(svc.read(lambda _r, p: p)) == [], "no clip points at a removed stem"


# --- schema ---------------------------------------------------------------------------------


def test_the_openapi_schema_describes_the_new_contract() -> None:
    from xsample.api.app import openapi_schema

    schema = openapi_schema(EngineSettings(token=TOKEN))
    paths = schema["paths"]
    assert "get" in paths["/api/separation/models"]
    assert "post" in paths["/api/project/sources/{source_id}/separate"]
    assert "get" in paths["/api/separation/jobs/{job_id}"]
    assert "get" in paths["/api/project/stems"]
    assert "delete" in paths["/api/project/stems/{stem_id}"]
    request = schema["components"]["schemas"]["SeparateRequest"]
    assert request["additionalProperties"] is False
    assert set(request["required"]) == {"model_id", "purpose"}
    assert request["properties"]["purpose"]["enum"] == ["local_edit", "publishing"]


# --- review round: workflow phases, ownership, engine-level rights ------------------------------


def phase_of(client: TestClient, auth: dict[str, str], job_id: str) -> dict[str, Any]:
    view: dict[str, Any] = client.get(f"/api/separation/jobs/{job_id}", headers=auth).json()
    return view


def test_the_job_view_distinguishes_every_stage_of_the_workflow(
    sep_client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "mix.wav", seconds=6))
    project = engine(sep_client).project
    real = project.apply_separation
    gate = threading.Event()
    entered = threading.Event()

    def held(result: dict[str, Any], params: dict[str, Any]) -> Any:
        entered.set()
        assert gate.wait(60)
        return real(result, params)

    monkeypatch.setattr(project, "apply_separation", held)

    # 1. processing
    r = start(sep_client, auth, src, SLOW_ID)
    job_id = r.json()["id"]
    assert r.json()["phase"] == "processing" and r.json()["complete"] is False
    assert entered.wait(60), "the job reached promotion"

    # 2. the job succeeded but the stems are not in the project yet: NOT complete
    pending = phase_of(sep_client, auth, job_id)
    assert pending["state"] == "succeeded" and pending["phase"] == "promotion_pending"
    assert pending["promotion"]["status"] == "pending" and pending["complete"] is False
    assert stems_of(sep_client, auth) == []
    generic = sep_client.get(f"/api/jobs/{job_id}", headers=auth).json()
    assert generic["result"]["phase"] == "promotion_pending"

    # 3. promoted
    gate.set()
    done = wait_complete(sep_client, auth, job_id)
    assert done["phase"] == "promoted" and done["complete"] is True
    assert len(stems_of(sep_client, auth)) == 2


def test_failed_cancelled_discarded_and_promotion_failed_phases(
    sep_client: TestClient,
    auth: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "mix.wav", seconds=6))
    root = project_root(sep_client)

    failed = separate_ok(sep_client, auth, src, NAN_ID)
    assert failed["phase"] == "failed" and failed["complete"] is True

    slow = start(sep_client, auth, src, SLOW_ID).json()["id"]
    sep_client.post(f"/api/jobs/{slow}/cancel", headers=auth)
    cancelled = wait_complete(sep_client, auth, slow)
    assert (
        cancelled["phase"] == "cancelled" and cancelled["promotion"]["status"] == "not_applicable"
    )

    # promotion failure: the job ran, adding the stems did not work
    from xsample.project.store import ProjectError

    project = engine(sep_client).project

    def broken(_result: dict[str, Any], _params: dict[str, Any]) -> Any:
        raise ProjectError("The audio changed while it was being separated")

    monkeypatch.setattr(project, "apply_separation", broken)
    bad = separate_ok(sep_client, auth, src)
    assert bad["state"] == "succeeded" and bad["phase"] == "promotion_failed"
    assert bad["promotion"]["status"] == "failed" and "changed while" in bad["promotion"]["error"]
    assert bad["complete"] is True and bad["promotion"]["added"] == []
    monkeypatch.undo()

    # discarded: the project was closed before the job ended
    r = start(sep_client, auth, src, SLOW_ID)
    assert sep_client.post("/api/project/close", headers=auth).status_code == 204
    discarded = wait_complete(sep_client, auth, r.json()["id"], timeout=120)
    assert discarded["phase"] == "discarded" and discarded["promotion"]["status"] == "discarded"
    assert (
        sep_client.post("/api/projects/open", headers=auth, json={"path": str(root)}).status_code
        == 200
    )


def test_a_job_id_gives_no_access_to_another_project(
    sep_client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    new_project(sep_client, auth)
    src = import_source(sep_client, auth, noise(tmp_path / "a.wav"))
    job = separate_ok(sep_client, auth, src)
    assert phase_of(sep_client, auth, job["id"])["phase"] == "promoted"

    assert sep_client.post("/api/project/close", headers=auth).status_code == 204
    other = sep_client.post(
        "/api/projects", headers=auth, json={"name": "Other", "sample_rate": RATE}
    )
    assert other.status_code == 200
    # Project B is open: project A's job answers like an unknown id.
    assert sep_client.get(f"/api/separation/jobs/{job['id']}", headers=auth).status_code == 404
    assert stems_of(sep_client, auth) == [], "and A's stems are not listed in B"
    # Nor can B's request name A's source or stem.
    assert start(sep_client, auth, src).status_code == 404
    assert sep_client.delete(f"/api/project/stems/{src}", headers=auth).status_code == 404
    generic = json.dumps(sep_client.get(f"/api/jobs/{job['id']}", headers=auth).json())
    assert str(tmp_path) not in generic and "project_dir" not in generic


def test_the_engine_refuses_publishing_a_test_double_even_if_the_api_is_bypassed(
    ready: tuple[TestClient, dict[str, str], str],
) -> None:
    client, _auth, src = ready
    state = engine(client)
    root = project_root(client)
    media = state.project.read(lambda _r, p: p.source(src).media)
    assert media is not None
    job = state.jobs.submit(
        "separate_audio",
        {
            "project_dir": str(root),
            "run_id": "b" * 32,
            "source_id": src,
            "media_path": media.path,
            "media_sha256": media.pcm_sha256,
            "sample_rate": RATE,
            "frames": media.frames,
            "model_id": MID_SIDE_ID,
            "purpose": "publishing",
            "allow_test_double": True,
        },
    )
    done = state.jobs.wait(job.id, timeout=60)
    assert done["state"] == "failed" and "test double" in (done["error"] or "")
    assert state.project.read(lambda _r, p: [s for s in p.sources if s.derived]) == []
