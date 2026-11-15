"""Real generation with the locally installed runtimes and models (`pytest -m generation`).

Opt-in: needs acestep.cpp, the ACE-Step GGUF files, FluidSynth and the SoundFont under
`%LOCALAPPDATA%\\X-Sample` (docs/GENERATION.md). Everything runs through the engine's routes
and real worker processes; projects are created in a temporary folder.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import write_wav
from tests.conftest import BASE_URL, PORT, TOKEN, wait_for_job
from xsample.api.app import create_app
from xsample.config import EngineSettings
from xsample.generation import acestep, runtime

pytestmark = pytest.mark.generation

RATE = 48000
DATA = Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
DONE = {"succeeded", "failed", "cancelled"}


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[TestClient]:
    paths = runtime.Paths(DATA)
    problem = runtime.acestep_problem(paths, need_base=True, need_lm=True)
    problem = problem or runtime.arranger_problem(paths)
    if problem:
        pytest.skip(f"generation runtime not installed: {problem}")
    settings = EngineSettings(
        token=TOKEN,
        port=PORT,
        data_dir=DATA,
        projects_dir=tmp_path / "projects",
        job_timeout_s=1800.0,
    )
    with TestClient(create_app(settings), base_url=BASE_URL) as client:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = client.get("/api/system", headers=AUTH).json()["detection"]["state"]
            if state in {"ready", "failed"}:
                break
            time.sleep(0.3)
        r = client.post("/api/projects", headers=AUTH, json={"name": "Gen", "sample_rate": RATE})
        assert r.status_code == 200, r.text
        yield client


def chord_song(path: Path, bars: int = 8, bpm: float = 120.0) -> Path:
    """A minor - F - C - G in block triads with a click on every beat."""
    beat = int(RATE * 60 / bpm)
    triads = [
        (220.0, 261.63, 329.63),
        (174.61, 220.0, 261.63),
        (130.81, 164.81, 196.0),
        (196.0, 246.94, 293.66),
    ]
    out = np.zeros(bars * 4 * beat, np.float32)
    t = np.arange(4 * beat) / RATE
    click = np.exp(-np.arange(beat) / (0.01 * RATE)) * np.sin(
        2 * np.pi * 1500 * np.arange(beat) / RATE
    )
    for bar in range(bars):
        chord = sum(
            np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) for f in triads[bar % 4]
        )
        out[bar * 4 * beat : (bar + 1) * 4 * beat] += (0.1 * chord).astype(np.float32)
        for b in range(4):
            start = (bar * 4 + b) * beat
            out[start : start + beat] += (0.3 * click).astype(np.float32)
    return write_wav(path, np.stack([out, out], axis=1), RATE, "PCM_16")


def imported_and_analyzed(client: TestClient, path: Path) -> str:
    r = client.post(
        "/api/project/import",
        headers=AUTH,
        params={"filename": path.name},
        content=path.read_bytes(),
    )
    assert wait_for_job(client, r.json()["id"], AUTH)["state"] == "succeeded"
    sid: str = client.get("/api/project", headers=AUTH).json()["sources"][0]["id"]
    analysis = client.post(f"/api/project/sources/{sid}/analysis", headers=AUTH, json={}).json()
    deadline = time.monotonic() + 300
    while analysis["status"] in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.5)
        analysis = client.get(f"/api/project/sources/{sid}/analysis", headers=AUTH).json()
    assert analysis["status"] == "ready", analysis
    return sid


def generation(client: TestClient, timeout: float = 1500.0, **request: Any) -> dict[str, Any]:
    r = client.post("/api/project/generations", headers=AUTH, json=request)
    assert r.status_code == 202, r.text
    return finished(client, r.json()["id"], timeout)


def finished(client: TestClient, job_id: str, timeout: float = 1500.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    seen: list[float] = []
    while time.monotonic() < deadline:
        job: dict[str, Any] = client.get(f"/api/generation/jobs/{job_id}", headers=AUTH).json()
        seen.append(job["progress"])
        if job["state"] in DONE:
            assert seen == sorted(seen), "progress went backwards"
            return job
        time.sleep(0.3)
    raise AssertionError("generation did not finish")


def test_arranger_part_is_rendered_by_a_worker_and_fits_the_recording(
    studio: TestClient, tmp_path: Path
) -> None:
    sid = imported_and_analyzed(studio, chord_song(tmp_path / "song.wav"))
    job = generation(
        studio,
        task="instrument",
        engine="arranger",
        instrument="piano",
        source_id=sid,
        fidelity=0.8,
        seed=4,
    )
    assert job["state"] == "succeeded", job["error"]
    take = job["take"]
    assert take["device"] == "cpu" and take["model"]["name"] == "X-Sample arranger + FluidSynth"
    m = take["measurements"]
    assert m["frames"] == 16 * RATE and m["sample_rate"] == RATE
    assert m["clipped_samples"] == 0 and m["non_finite_blocks"] == 0 and m["rms"] > 0.001
    assert take["arrangement"]["note_count"] > 8
    listed = studio.get("/api/project/generations", headers=AUTH).json()["takes"]
    assert [t["id"] for t in listed] == [take["id"]]


def test_text_to_music_makes_audible_audio_of_the_requested_length(studio: TestClient) -> None:
    job = generation(
        studio, task="music", prompt="gentle solo piano, slow, warm", duration_s=10, seed=7
    )
    assert job["state"] == "succeeded", job["error"]
    take = job["take"]
    m = take["measurements"]
    assert m["frames"] == 10 * RATE and m["channels"] == 2
    assert m["clipped_samples"] == 0 and m["non_finite_blocks"] == 0
    assert m["rms_dbfs"] > -45 and m["silent_fraction"] < 0.5
    assert take["model"]["name"] == "ACE-Step 1.5" and take["device"] in {"vulkan", "cpu"}
    print("text-to-music:", take["device"], take["timings"], take["notes"])


def test_cancelling_a_generation_stops_it_and_leaves_nothing_behind(studio: TestClient) -> None:
    root = Path(studio.get("/api/project", headers=AUTH).json()["path"])
    r = studio.post(
        "/api/project/generations",
        headers=AUTH,
        json={"task": "music", "prompt": "ambient pad", "duration_s": 60, "seed": 1},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = studio.get(f"/api/generation/jobs/{job_id}", headers=AUTH).json()
        if job["state"] == "running" and job["progress"] > 0.05:
            break
        time.sleep(0.2)
    started = time.monotonic()
    assert studio.post(f"/api/generation/jobs/{job_id}/cancel", headers=AUTH).status_code in (
        200,
        202,
    )
    job = finished(studio, job_id, timeout=60)
    assert job["state"] == "cancelled", job
    print(f"cancelled after {time.monotonic() - started:.1f} s")
    generated = root / "generated"
    assert not generated.exists() or not any(generated.iterdir())
    assert studio.get("/api/project/generations", headers=AUTH).json()["takes"] == []


def test_lyrics_are_text_with_sections(studio: TestClient) -> None:
    r = studio.post(
        "/api/generation/lyrics",
        headers=AUTH,
        json={"prompt": "a romantic song about a storm passing, natural rhymes"},
    )
    assert r.status_code == 202, r.text
    job = finished(studio, r.json()["id"], timeout=600)
    assert job["state"] == "succeeded", job["error"]
    result = job["lyrics"]
    print("lyrics:", result["device"], result["notes"])
    assert acestep.looks_like_text(result["lyrics"])
    assert "[" in result["lyrics"] and len(result["lyrics"].splitlines()) >= 6
