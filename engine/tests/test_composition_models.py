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


def test_the_piano_can_be_the_sampled_salamander_with_the_phrased_performance(
    studio: tuple[TestClient, Path],
) -> None:
    from xsample.generation import instruments

    missing = instruments.problem(instruments.InstrumentPaths(DATA), "salamander")
    if missing:
        pytest.skip(missing)
    client, root = studio
    request = {
        "description": "a calm acoustic ballad", "title": "Sampled piano", "bpm": 70,
        "key": "D major", "duration_s": 20, "seed": 51, "instruments": ["piano", "violin"],
        "performance": "phrased", "renderers": {"piano": "salamander"},
    }  # fmt: skip
    r = client.post("/api/project/compositions", headers=AUTH, json=request)
    assert r.status_code == 202, r.text
    job = finished(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    take = job["take"]
    assert [p["renderer"] for p in take["parts"]] == ["salamander", "soundfont"]
    assert "CC-BY 3.0" in take["model"]["instruments"]["salamander"]["library_license"]
    folder = root / "generated" / take["id"]
    mix = read(folder / "take.wav")
    assert take["measurements"]["clipped_samples"] == 0
    assert np.abs(mix[-10:]).max() < 1e-4  # the piano's ring is faded, not cut
    score = json.loads((folder / "score.json").read_text("utf-8"))
    assert score["performance"] == "phrased" and score["renderers"] == {"piano": "salamander"}
    assert any("Salamander" in d for d in score["decisions"])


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


def _accepted(client: TestClient, run_id: str, tracks: int) -> dict[str, Any]:
    r = client.post(f"/api/project/generations/{run_id}/accept", headers=AUTH, json={})
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], AUTH)["state"] == "succeeded"
    deadline = time.monotonic() + 120
    view: dict[str, Any] = {}
    while time.monotonic() < deadline:  # a composition's later parts are chained imports
        busy = [j for j in client.get("/api/jobs", headers=AUTH).json()
                if j["state"] in ("queued", "running")]  # fmt: skip
        view = client.get("/api/project", headers=AUTH).json()
        if not busy and len(view["tracks"]) == tracks:
            return view
        time.sleep(0.3)
    raise AssertionError(f"accept did not finish: {view['tracks']}")


def _export(client: TestClient, root: Path, length: int, name: str) -> np.ndarray[Any, Any]:
    body = {"kind": "selection", "start": 0, "end": length, "name": name}
    r = client.post("/api/project/exports", headers=AUTH, json=body)
    assert wait_for_job(client, r.json()["id"], AUTH)["state"] == "succeeded"
    return read(sorted((root / "exports").glob(f"{name}*.wav"))[-1])


def _revise(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    r = client.post("/api/project/compositions/revise", headers=AUTH, json=body)
    assert r.status_code == 202, r.text
    job = finished(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    take: dict[str, Any] = job["take"]
    return take


def test_one_instrument_is_regenerated_replaced_added_and_removed(
    studio: tuple[TestClient, Path],
) -> None:
    """Every revision changes exactly one part of the export, and undo brings the old one back."""
    client, root = studio
    request = {"description": "calm ballad", "title": "Revise test", "bpm": 84, "key": "A minor",
               "duration_s": 40, "seed": 5,
               "instruments": ["piano", "violin", "bass", "drums"]}  # fmt: skip
    r = client.post("/api/project/compositions", headers=AUTH, json=request)
    take = finished(client, r.json()["id"])["take"]
    stems = {p["slug"]: read(root / "generated" / take["id"] / p["file"]) for p in take["parts"]}
    view = _accepted(client, take["id"], 4)
    length = view["length_samples"]
    piano = next(t for t in view["tracks"] if t["name"] == "Piano")
    client.patch(f"/api/project/tracks/{piano['id']}", headers=AUTH, json={"gain": 0.5})
    original = _export(client, root, length, "original")

    comps = client.get("/api/project/compositions", headers=AUTH).json()
    assert len(comps) == 1 and {p["slug"] for p in comps[0]["parts"]} == set(stems)
    part = {p["slug"]: p for p in comps[0]["parts"]}
    sections = comps[0]["sections"]

    # 1. A new version of the violin in two sections only.
    chosen = [1, 2]
    rev = _revise(client, {"source_id": part["violin"]["source_id"], "action": "regenerate",
                           "sections": chosen})  # fmt: skip
    assert rev["task"] == "composition_revision" and rev["revision"]["sections"]
    new_violin = read(root / "generated" / rev["id"] / rev["parts"][0]["file"])
    assert new_violin.shape == stems["violin"].shape
    outside = slice(0, round(sections[chosen[0]]["start_s"] * RATE) - RATE)
    assert float(np.abs(new_violin[outside] - stems["violin"][outside]).max()) < 2e-3
    assert float(np.abs(new_violin - stems["violin"]).max()) > 0.01, "nothing changed"
    before_accept = client.get("/api/project", headers=AUTH).json()
    view = _accepted(client, rev["id"], 4)
    assert [t["name"] for t in view["tracks"]] == ["Piano", "Violin", "Bass", "Drums"]
    assert next(t for t in view["tracks"] if t["name"] == "Piano")["gain"] == 0.5
    revised = _export(client, root, length, "violin2")
    diff = revised - original
    assert float(np.abs(diff - (new_violin - stems["violin"])).max()) < 2e-4, "only the violin"
    assert len(view["sources"]) == len(before_accept["sources"]) + 1, "the old version is kept"

    # Undo puts the previous violin back exactly.
    client.post("/api/project/undo", headers=AUTH)
    assert float(np.abs(_export(client, root, length, "undone") - original).max()) < 1e-4
    client.post("/api/project/redo", headers=AUTH)

    # 2. The bass replaced by a cello: the track follows the instrument.
    comps = client.get("/api/project/compositions", headers=AUTH).json()
    part = {p["slug"]: p for p in comps[0]["parts"]}
    rev = _revise(client, {"source_id": part["bass"]["source_id"], "action": "replace",
                           "instrument": "cello"})  # fmt: skip
    assert rev["parts"][0]["slug"] == "cello"
    view = _accepted(client, rev["id"], 4)
    assert [t["name"] for t in view["tracks"]] == ["Piano", "Violin", "Cello", "Drums"]

    # 3. Strings added on their own track, aligned with the piece.
    rev = _revise(client, {"source_id": part["piano"]["source_id"], "action": "add",
                           "instrument": "strings"})  # fmt: skip
    view = _accepted(client, rev["id"], 5)
    assert view["tracks"][-1]["name"] == "Strings"
    starts = {c["timeline_start"] - c["source_in"] for c in view["clips"]}
    assert starts == {0}

    # 4. Removing an instrument is removing its track; the others stay.
    drums = next(t for t in view["tracks"] if t["name"] == "Drums")
    client.delete(f"/api/project/tracks/{drums['id']}", headers=AUTH)
    comps = client.get("/api/project/compositions", headers=AUTH).json()
    assert {p["slug"] for p in comps[0]["parts"]} == {"piano", "violin", "cello", "strings"}

    # Refusals are clear and change nothing.
    r = client.post("/api/project/compositions/revise", headers=AUTH,
                    json={"source_id": part["piano"]["source_id"], "action": "add",
                          "instrument": "violin"})  # fmt: skip
    assert r.status_code in {409, 422} and "already" in r.json()["detail"]


def test_a_confirmed_plan_generates_checks_accepts_and_then_edits_the_new_part(
    studio: tuple[TestClient, Path],
) -> None:
    """Multi-step assistant run without the language model: the plan is what the model would
    propose for "add a flute, pan it left and give it some reverb"."""
    from xsample.assistant import orchestrator, planner

    client, _root = studio
    request = {"description": "calm", "duration_s": 30, "seed": 2,
               "instruments": ["piano", "bass"]}  # fmt: skip
    r = client.post("/api/project/compositions", headers=AUTH, json=request)
    take = finished(client, r.json()["id"])["take"]
    _accepted(client, take["id"], 2)
    state = client.app.state.engine  # type: ignore[attr-defined]
    comps = [
        planner.Composition(composition_id=c["composition_id"], title=c["title"], key=c["key"],
                            bpm=c["bpm"], sections=c["sections"], parts=c["parts"],
                            available=c["instruments_available"])
        for c in client.get("/api/project/compositions", headers=AUTH).json()
    ]  # fmt: skip
    data = {"reply": "", "actions": [
        {"action": "add_instrument", "instrument": "flute"},
        {"action": "set_pan", "track": "Flute", "pan": -40},
        {"action": "set_effects", "track": "Flute", "reverb": 30},
        {"action": "change_gain", "track": "Piano", "by_db": -3},
    ]}  # fmt: skip
    ctx = planner.Context(compositions=comps)
    plan = state.project.read(lambda _r, p: planner.resolve(p, data, ctx, "test"))
    assert plan.problems == [] and plan.steps[0].accept
    assert [s.deferred is not None for s in plan.steps] == [False, True, True, False]
    engine = orchestrator.Engine(svc=state.project, jobs=state.jobs, actions=state.actions,
                                 compositions=lambda: comps)  # fmt: skip
    run = orchestrator.start(engine, plan, set())
    deadline = time.monotonic() + 300
    while run.status().state == "running" and time.monotonic() < deadline:
        time.sleep(0.3)
    status = run.status()
    assert status.state == "done", status
    view = client.get("/api/project", headers=AUTH).json()
    tracks = {t["name"]: t for t in view["tracks"]}
    assert list(tracks) == ["Piano", "Bass", "Flute"]
    assert tracks["Flute"]["pan"] == -0.4 and tracks["Flute"]["effects"]["reverb"]["mix"] == 0.3
    assert abs(20 * np.log10(tracks["Piano"]["gain"]) + 3) < 1e-6
    # "Undo that" after the run reverses the whole run (the part and the edits).
    assert run.depth_after - run.depth_before == 2
    undo = state.project.read(
        lambda _r, p: planner.resolve(p, {"actions": [{"action": "undo"}]}, ctx, "test")
    )
    whole = orchestrator.Engine(svc=state.project, jobs=state.jobs, actions=state.actions,
                                compositions=lambda: comps, undo_span=2)  # fmt: skip
    back = orchestrator.start(whole, undo, set())
    while back.status().state == "running":
        time.sleep(0.1)
    assert back.status().state == "done", back.status()
    assert len(client.get("/api/project", headers=AUTH).json()["tracks"]) == 2

    # Cancelling while the take is being made stops the run; nothing after it runs.
    data = {"reply": "", "actions": [
        {"action": "regenerate_part", "track": "Bass"},
        {"action": "mute", "track": "Piano", "on": True},
    ]}  # fmt: skip
    plan = state.project.read(lambda _r, p: planner.resolve(p, data, ctx, "test"))
    run = orchestrator.start(engine, plan, set())
    run.cancel.set()
    while run.status().state == "running":
        time.sleep(0.2)
    status = run.status()
    assert status.state == "cancelled" and status.steps[1].state == "skipped", status
    assert not client.get("/api/project", headers=AUTH).json()["tracks"][0]["muted"]


VOCAL_LYRICS = """[Verse]
Morning light on the window
Coffee cooling in my hand
Every road I never wandered
Brings me back to where I stand

[Chorus]
Hold on, hold on
The night is almost gone
Hold on, hold on
We sing until the dawn"""


def test_a_lead_vocal_is_sung_over_a_composition_on_its_own_track(
    studio: tuple[TestClient, Path],
) -> None:
    """ACE-Step sings real lyrics over a short piece (ADR-0029): the take is placed with the
    piece, silent where there are no lyrics, measured, and ordinary project content after."""
    if runtime.acestep_problem(runtime.Paths(DATA), need_base=True):
        pytest.skip("ACE-Step base model not installed")
    client, root = studio
    request = {"description": "pop", "style": "pop", "bpm": 128, "key": "A minor",
               "duration_s": 50, "seed": 3, "instruments": ["piano", "bass", "drums"]}  # fmt: skip
    r = client.post("/api/project/compositions", headers=AUTH, json=request)
    take = finished(client, r.json()["id"])["take"]
    view = _accepted(client, take["id"], 3)
    piano = next(s["id"] for s in view["sources"] if s["generation"]["part"] == "piano")
    comps = client.get("/api/project/compositions", headers=AUTH).json()
    assert comps[0]["lyrics_template"] == "[Main theme]\n\n[Climax]"

    # Lyrics the piece cannot take are refused before anything runs.
    bad = {"source_id": piano, "lyrics": "[Drop]\nla"}
    assert (
        client.post("/api/project/compositions/vocals", headers=AUTH, json=bad).status_code == 422
    )

    body = {"source_id": piano, "lyrics": VOCAL_LYRICS, "voice": "female", "seed": 5}
    r = client.post("/api/project/compositions/vocals", headers=AUTH, json=body)
    assert r.status_code == 202, r.text
    job = finished(client, r.json()["id"], 900)
    assert job["state"] == "succeeded", job
    take = job["take"]
    m, v = take["measurements"], take["vocal_measurements"]
    assert m["clipped_samples"] == 0 and m["peak_dbfs"] <= -10.4  # headroom for the band
    assert take["lyrics"].startswith("[Main theme]\nMorning light")
    rows = {x["section"]: x["voiced_fraction"] for x in v["sections"]}
    assert rows["Main theme"] > 0.3 and rows["Climax"] > 0.3, v
    assert rows["Introduction"] < 0.05 and rows["Final chord"] == 0.0, v  # gated
    assert v["in_key_fraction"] > 0.8, v
    duration = view["length_samples"] / RATE
    assert abs(m["duration_s"] - duration) < 0.05

    view = _accepted(client, take["id"], 4)
    vocal = view["tracks"][3]
    assert vocal["name"] == "Lead vocal"
    clip = next(c for c in view["clips"] if c["track_id"] == vocal["id"])
    first = next(c for c in view["clips"] if c["source_id"] == piano)
    assert clip["timeline_start"] == first["timeline_start"]
    source = next(s for s in view["sources"] if s["id"] == clip["source_id"])
    assert (
        source["generation"]["composition"]["sections"][1]["lines"][0]
        == "Morning light on the window"
    )
    # The instrumental parts are unchanged; the vocal is an ordinary track (gain, undo, export).
    assert [t["name"] for t in view["tracks"][:3]] == ["Piano", "Bass", "Drums"]
    r = client.patch(f"/api/project/tracks/{vocal['id']}", headers=AUTH, json={"gain": 0.79})
    assert r.status_code == 200
    client.post("/api/project/undo", headers=AUTH)
    assert client.get("/api/project", headers=AUTH).json()["tracks"][3]["gain"] == 1.0
    # The mix with the voice, exported as it is: nothing clips.
    end = client.get("/api/project", headers=AUTH).json()["length_samples"]
    body = {"kind": "selection", "start": 0, "end": end, "name": "with vocal"}
    r = client.post("/api/project/exports", headers=AUTH, json=body)
    exported = wait_for_job(client, r.json()["id"], AUTH, 300)
    assert exported["state"] == "succeeded", exported
    out = client.get("/api/project", headers=AUTH).json()["exports"][-1]["processing"]["output"]
    assert out["clipped_samples"] == 0, out
    client.post("/api/project/save", headers=AUTH)
    client.post("/api/project/close", headers=AUTH)
    reopened = client.post("/api/projects/open", headers=AUTH, json={"path": str(root)}).json()
    assert [t["name"] for t in reopened["tracks"]] == ["Piano", "Bass", "Drums", "Lead vocal"]


SONG = {"description": "a calm acoustic worship song", "title": "Arranged", "style": "ballad",
        "bpm": 70, "key": "D major", "duration_s": 30, "seed": 51, "form": "song",
        "instruments": ["piano", "violin"], "performance": "phrased"}  # fmt: skip


def _placed(client: TestClient, take: dict[str, Any]) -> dict[str, Any]:
    """Accept an arrangement and wait until no part on the timeline is the one it replaced
    (the replacements are chained imports and the track count does not change; identical
    audio is the same source, so an "as written" take may bring the first parts back)."""
    view: dict[str, Any] = client.get("/api/project", headers=AUTH).json()
    replaced = set(take["revision"]["replaces"].values())
    _accepted(client, take["id"], len(view["tracks"]))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        view = client.get("/api/project", headers=AUTH).json()
        if not replaced & {c["source_id"] for c in view["clips"]}:
            return view
        time.sleep(0.3)
    raise AssertionError("the arrangement's parts did not all reach the timeline")


def _arrange(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    r = client.post("/api/project/compositions/arrange", headers=AUTH, json=body)
    assert r.status_code == 202, r.text
    job = finished(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    take: dict[str, Any] = job["take"]
    return take


def test_a_piece_is_arranged_around_the_singer_and_back_without_losing_the_score(
    studio: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0034: arrange (vocal, instrumental), accept part by part, keep settings, save,
    reopen, export; an older score; a missing renderer; a wrong section."""
    client, root = studio
    r = client.post("/api/project/compositions", headers=AUTH, json=SONG)
    composed = finished(client, r.json()["id"])
    assert composed["state"] == "succeeded", composed
    view = _accepted(client, composed["take"]["id"], 2)
    first_sources = {c["source_id"] for c in view["clips"]}
    part = view["clips"][0]["source_id"]
    # An older project: its score does not record the performance or the renderers.
    score_file = root / "generated" / composed["take"]["id"] / "score.json"
    old = json.loads(score_file.read_text("utf-8"))
    for key in ("performance", "renderers"):
        old.pop(key, None)
    score_file.write_text(json.dumps(old), "utf-8")

    bad = client.post("/api/project/compositions/arrange", headers=AUTH,
                      json={"source_id": part, "reduce_melody_sections": ["Bridge"]})  # fmt: skip
    assert bad.status_code in (400, 422) and "no section called Bridge" in bad.text

    take = _arrange(client, {"source_id": part, "mode": "vocal", "piano_under_voice": 1.0})
    assert (
        take["revision"]["action"] == "arrange" and take["arrangement"]["phrase_source"] == "plan"
    )
    assert set(take["revision"]["replaces"]) == {"piano", "violin"}
    assert [p["slug"] for p in take["parts"]] == ["piano", "violin"]
    assert all(p["measurements"]["clipped_samples"] == 0 for p in take["parts"])
    assert any("sung sections of the plan" in n for n in take["notes"])
    folder = root / "generated" / take["id"]
    stored = json.loads((folder / "score.json").read_text("utf-8"))
    assert stored["arrangement"]["mode"] == "vocal" and stored["performance"] == "phrased"
    assert (folder / "phrase_map.json").is_file() and not (folder / "work").exists()
    view = _placed(client, take)
    assert [t["name"] for t in view["tracks"]] == ["Piano", "Violin"]
    now = {c["source_id"] for c in view["clips"]}
    assert not now & first_sources and len(now) == 2
    assert first_sources <= {s["id"] for s in view["sources"]}  # kept for undo

    # Settings not given keep the arrangement on the timeline's.
    part = view["clips"][0]["source_id"]
    second = _arrange(client, {"source_id": part, "violin_under_voice": "silent"})
    settings = second["arrangement"]["settings"]
    assert settings["piano_under_voice"] == 1.0 and settings["violin_under_voice"] == "silent"

    # Back to the instrumental version: the same notes as the piece as written.
    plain = _arrange(client, {"source_id": part, "mode": "instrumental"})
    view = _placed(client, plain)
    as_written = json.loads((root / "generated" / plain["id"] / "score.json").read_text("utf-8"))
    for a, b in zip(as_written["parts"], old["parts"], strict=True):
        assert a["score"] == b["score"]
    length = max(c["timeline_start"] + c["duration"] for c in view["clips"])
    client.post("/api/project/save", headers=AUTH)
    before = _export(client, root, length, "arranged")
    assert client.post("/api/project/close", headers=AUTH).status_code == 204
    r = client.post("/api/projects/open", headers=AUTH, json={"path": str(root)})
    assert r.status_code == 200, r.text
    after = _export(client, root, length, "reopened")
    assert before.shape == after.shape and np.abs(before - after).max() == 0.0, (
        before.shape,
        after.shape,
        float(np.abs(before[: len(after)] - after[: len(before)]).max()),
    )

    # A renderer that is not installed is refused before anything runs.
    from xsample.generation import instruments

    monkeypatch.setattr(instruments, "problem", lambda *_a: "Salamander is not installed")
    r = client.post("/api/project/compositions/arrange", headers=AUTH,
                    json={"source_id": part, "renderers": {"piano": "salamander"}})  # fmt: skip
    assert r.status_code == 409 and "not installed" in r.text


def test_the_arrangement_follows_a_sung_lead_and_measures_the_change(
    studio: tuple[TestClient, Path],
) -> None:
    """The job itself with a synthetic lead (no ACE-Step needed): phrases come from the audio,
    the piano leaves the voice's register and the indicators are written."""
    from xsample.generation import arrange_job

    client, root = studio
    r = client.post("/api/project/compositions", headers=AUTH, json=SONG)
    composed = finished(client, r.json()["id"])
    take_id = composed["take"]["id"]
    sections = {s["name"]: s for s in composed["take"]["composition"]["sections"]}
    main = sections["Main theme"]
    t = np.arange(int(composed["take"]["measurements"]["duration_s"] * RATE)) / RATE
    lead = np.zeros_like(t)
    phrases = ((main["start_s"] + 0.3, main["start_s"] + 3.0, (62, 64, 66, 64)),
               (main["start_s"] + 5.0, main["end_s"] - 0.2, (66, 64, 62, 64, 66)))  # fmt: skip
    for a, b, pitches in phrases:
        step = (b - a) / len(pitches)
        for k, midi in enumerate(pitches):
            on = (t >= a + k * step) & (t < a + (k + 1) * step)
            f = 440 * 2 ** ((midi - 69) / 12)
            lead[on] = 0.2 * sum(np.sin(2 * np.pi * f * n * t[on]) / n for n in range(1, 13))
    lead_file = root / "lead.wav"
    sf.write(lead_file, np.stack([lead, lead], axis=1).astype(np.float32), RATE)
    params = {
        "project_dir": str(root), "data_dir": str(DATA), "run_id": "a" * 32,
        "sample_rate": RATE,
        "arrangement": {
            "mode": "vocal", "piano_under_voice": 0.5, "violin_under_voice": "sustain",
            "violin_answers": True, "reduce_melody_sections": [], "vocal_front": 0.5,
            "renderers": {}, "performance": "phrased",
            "base_score": f"generated/{take_id}/score.json", "composition_id": take_id,
            "replaces": {}, "place_at": 0, "common_trim_db": 0.0,
            "lead_media": str(lead_file), "lead_offset_s": 0.0,
            "lyrics": "[Main theme]\nIn green and quiet places",
        },
    }  # fmt: skip
    out = arrange_job.run_arrangement(params, lambda *_: None, lambda: False)["take"]
    arr = out["arrangement"]
    assert arr["phrase_source"] == "audio" and arr["phrases"] == 2
    assert arr["report"]["rests_considered"][0]["beats"] > 1.5
    after, before = arr["indicators"]["notes_after"], arr["indicators"]["notes_before"]
    assert after["piano"]["share_in_vocal_register"] < before["piano"]["share_in_vocal_register"]
    masking = arr["indicators"]["masking_after"]["presence_1500_4500_hz"]
    assert masking["frames"] > 0
    assert arr["mix"]["piano"]["presence_db"] < 0  # the presence dip was applied
    assert out["measurements"]["clipped_samples"] == 0


def test_a_song_can_be_written_with_room_for_the_singer_from_the_start(
    studio: tuple[TestClient, Path],
) -> None:
    client, root = studio
    r = client.post("/api/project/compositions", headers=AUTH,
                    json={**SONG, "form": "auto", "focus": "vocal"})  # fmt: skip
    assert r.status_code in (400, 422) and "song form" in r.text
    r = client.post("/api/project/compositions", headers=AUTH,
                    json={**SONG, "performance": "composer", "focus": "vocal"})  # fmt: skip
    job = finished(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    score = json.loads((root / "generated" / job["take"]["id"] / "score.json").read_text("utf-8"))
    assert score["performance"] == "phrased" and score["arrangement"]["mode"] == "vocal"
    assert any("Vocal focus" in d for d in score["decisions"])
