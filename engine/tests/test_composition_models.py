"""A real structured composition through the engine (`pytest -m generation`).

Needs FluidSynth and the SoundFont under `%LOCALAPPDATA%\\X-Sample`. The piece is written,
rendered one instrument at a time by a real worker, accepted into the project as separate
tracks, and the project's export is compared with the take's mix.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.conftest import BASE_URL, PORT, TOKEN, wait_for_job
from xsample.api.app import create_app
from xsample.config import EngineSettings
from xsample.generation import runtime

pytestmark = pytest.mark.generation

RATE = 48000
DATA = Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[tuple[TestClient, Path]]:
    problem = runtime.arranger_problem(runtime.Paths(DATA))
    if problem:
        pytest.skip(f"composition runtime not installed: {problem}")
    settings = EngineSettings(token=TOKEN, port=PORT, data_dir=DATA,
                              projects_dir=tmp_path / "projects")  # fmt: skip
    with TestClient(create_app(settings), base_url=BASE_URL) as client:
        r = client.post("/api/projects", headers=AUTH, json={"name": "Comp", "sample_rate": RATE})
        assert r.status_code == 200, r.text
        yield client, Path(r.json()["path"])


def finished(client: TestClient, job_id: str, timeout: float = 600.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job = client.get(f"/api/generation/jobs/{job_id}", headers=AUTH).json()
        if job["state"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.3)
    raise AssertionError(f"job did not finish: {job}")


def read(path: Path) -> np.ndarray[Any, Any]:
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    assert rate == RATE
    return np.asarray(data)


def test_a_piece_is_composed_rendered_per_instrument_accepted_and_exported(
    studio: tuple[TestClient, Path],
) -> None:
    client, root = studio
    caps = client.get("/api/generation/capabilities", headers=AUTH).json()
    assert next(c for c in caps["capabilities"] if c["id"] == "composition")["available"]
    request = {
        "description": "a short emotional R&B instrumental", "title": "Render test",
        "bpm": 76, "key": "D minor", "duration_s": 30, "seed": 11,
        "instruments": ["piano", "violin", "bass", "drums"],
    }  # fmt: skip
    r = client.post("/api/project/compositions", headers=AUTH, json=request)
    assert r.status_code == 202, r.text
    job = finished(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    take = job["take"]
    assert take["task"] == "composition" and take["engine"] == "composer"
    assert "not a neural model" in take["model"]["kind"]
    assert [p["slug"] for p in take["parts"]] == ["piano", "violin", "bass", "drums"]
    folder = root / "generated" / take["id"]
    mix = read(folder / "take.wav")
    assert abs(len(mix) / RATE - 30) < 6 and take["measurements"]["clipped_samples"] == 0
    peak = float(np.abs(mix).max())
    assert 0.5 < peak <= 10 ** (-3.0 / 20) + 1e-3  # the mix keeps 3 dB of headroom
    stems = [read(folder / p["file"]) for p in take["parts"]]
    assert all(s.shape == mix.shape for s in stems)
    assert all(np.sqrt(np.mean(s**2)) > 1e-3 for s in stems), "a part is silent"
    assert float(np.abs(sum(stems) - mix).max()) < 2e-6  # the mix is the sum of its parts
    assert np.abs(mix[-10:]).max() < 1e-4  # ends in silence, not cut off
    score = json.loads((folder / "score.json").read_text("utf-8"))
    assert score["key"] == "D minor" and score["bpm"] == 76
    assert all(p["notes"] for p in score["parts"])
    assert all((folder / p["midi"]).read_bytes()[:4] == b"MThd" for p in take["parts"])

    # The same request with the same seed renders the same audio.
    again = finished(
        client, client.post("/api/project/compositions", headers=AUTH, json=request).json()["id"]
    )
    assert (
        float(np.abs(read(root / "generated" / again["take"]["id"] / "take.wav") - mix).max())
        < 1e-6
    )

    r = client.post(f"/api/project/generations/{take['id']}/accept", headers=AUTH, json={})
    assert r.status_code == 202, r.text
    deadline = time.monotonic() + 120
    view: dict[str, Any] = {}
    while time.monotonic() < deadline:
        view = client.get("/api/project", headers=AUTH).json()
        if len(view["tracks"]) == 4:
            break
        time.sleep(0.3)
    assert [t["name"] for t in view["tracks"]] == ["Piano", "Violin", "Bass", "Drums"]
    r = client.post("/api/project/exports", headers=AUTH,
                    json={"kind": "selection", "start": 0, "end": view["length_samples"],
                          "name": "check"})  # fmt: skip
    assert wait_for_job(client, r.json()["id"], AUTH)["state"] == "succeeded"
    exported = read(sorted((root / "exports").glob("check*.wav"))[-1])
    assert exported.shape == mix.shape and float(np.abs(exported - mix).max()) < 1e-4

    # Muting one instrument removes exactly that instrument from the export.
    violin = next(t for t in view["tracks"] if t["name"] == "Violin")
    client.patch(f"/api/project/tracks/{violin['id']}", headers=AUTH, json={"muted": True})
    r = client.post("/api/project/exports", headers=AUTH,
                    json={"kind": "selection", "start": 0, "end": view["length_samples"],
                          "name": "muted"})  # fmt: skip
    assert wait_for_job(client, r.json()["id"], AUTH)["state"] == "succeeded"
    without = read(sorted((root / "exports").glob("muted*.wav"))[-1])
    assert float(np.abs(without - (mix - stems[1])).max()) < 1e-4


def test_a_running_composition_is_cancelled_and_leaves_nothing(
    studio: tuple[TestClient, Path],
) -> None:
    client, root = studio
    r = client.post("/api/project/compositions", headers=AUTH,
                    json={"description": "ten minutes of ambient", "duration_s": 600,
                          "instruments": ["piano", "strings", "synth", "cello"]})  # fmt: skip
    job_id = r.json()["id"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = client.get(f"/api/generation/jobs/{job_id}", headers=AUTH).json()
        if job["state"] == "running" and job["progress"] > 0.04:
            break
        time.sleep(0.1)
    client.post(f"/api/generation/jobs/{job_id}/cancel", headers=AUTH)
    assert finished(client, job_id, 60)["state"] == "cancelled"
    time.sleep(0.5)
    assert not [p for p in (root / "generated").glob("*") if p.is_dir()]
