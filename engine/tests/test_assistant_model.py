"""The assistant with its real language model on a real project (`pytest -m assistant`).

Needs the Qwen3-4B GGUF, llama.cpp, FluidSynth and the SoundFont under `%LOCALAPPDATA%\\X-Sample`.
A piece is composed and accepted as separate tracks; then requests in plain language go
through the whole path (prompt, constrained completion in a worker's child, the engine's
check, execution) and the project is read back. Every exchange is written to
`evaluations/<date>-v030/phase3-assistant/` so the answers can be reviewed.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import BASE_URL, PORT, TOKEN, wait_for_job
from tests.test_composition_models import _accepted, finished
from xsample.api.app import create_app
from xsample.assistant import llm
from xsample.config import EngineSettings
from xsample.generation import runtime

pytestmark = pytest.mark.assistant

RATE = 48000
DATA = Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
LOG = DATA / "evaluations" / f"{date.today().isoformat()}-v030" / "phase3-assistant"
BACKEND = os.environ.get("XSAMPLE_ASSISTANT_BACKEND", "vulkan")


@pytest.fixture(scope="module")
def piece(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, Path]]:
    for problem in (llm.problem(llm.Paths(DATA)), runtime.arranger_problem(runtime.Paths(DATA))):
        if problem:
            pytest.skip(f"not installed: {problem}")
    settings = EngineSettings(token=TOKEN, port=PORT, data_dir=DATA,
                              projects_dir=tmp_path_factory.mktemp("projects"))  # fmt: skip
    with TestClient(create_app(settings), base_url=BASE_URL) as client:
        r = client.post("/api/projects", headers=AUTH, json={"name": "Assist", "sample_rate": RATE})
        assert r.status_code == 200, r.text
        r = client.post("/api/project/compositions", headers=AUTH,
                        json={"description": "warm cinematic ballad", "title": "Assist test",
                              "bpm": 80, "key": "C minor", "duration_s": 40, "seed": 3,
                              "instruments": ["piano", "violin", "bass", "drums"]})  # fmt: skip
        take = finished(client, r.json()["id"])["take"]
        _accepted(client, take["id"], 4)
        LOG.mkdir(parents=True, exist_ok=True)
        yield client, LOG


def ask(client: TestClient, text: str) -> dict[str, Any]:
    r = client.post("/api/assistant/ask", headers=AUTH, json={"text": text, "backend": BACKEND})
    assert r.status_code == 202, r.text
    deadline = time.monotonic() + 600
    answer: dict[str, Any] = {}
    while time.monotonic() < deadline:
        answer = client.get(f"/api/assistant/ask/{r.json()['id']}", headers=AUTH).json()
        if answer["state"] not in ("queued", "running"):
            break
        time.sleep(0.3)
    assert answer["state"] == "succeeded", answer.get("error")
    with (LOG / "exchanges.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"request": text, "reply": answer["plan"]["reply"],
                              "steps": [s["summary"] for s in answer["plan"]["steps"]],
                              "problems": answer["plan"]["problems"], "device": answer["device"],
                              "seconds": answer["seconds"]}) + "\n")  # fmt: skip
    return answer


def execute(client: TestClient, answer: dict[str, Any]) -> dict[str, Any]:
    """Run the plan and wait until the run ends; returns its final status."""
    r = client.post("/api/assistant/execute", headers=AUTH,
                    json={"plan_id": answer["plan_id"], "skip": []})  # fmt: skip
    assert r.status_code == 200, r.text
    run: dict[str, Any] = r.json()
    deadline = time.monotonic() + 600
    while run["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.3)
        run = client.get(f"/api/assistant/runs/{run['id']}", headers=AUTH).json()
    assert run["state"] == "done", run
    with (LOG / "exchanges.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"run": [(s["summary"], s["state"], s["detail"])
                                      for s in run["steps"]]}) + "\n")  # fmt: skip
    return run


def tracks(client: TestClient) -> dict[str, dict[str, Any]]:
    view = client.get("/api/project", headers=AUTH).json()
    return {t["name"]: t for t in view["tracks"]}


def db(gain: float) -> float:
    return 20 * math.log10(gain) if gain > 0 else -120.0


def test_mixing_requests_change_exactly_what_was_asked(piece: tuple[TestClient, Path]) -> None:
    client, _ = piece
    before = tracks(client)
    answer = ask(client, "make the drums a bit quieter and pan the violin slightly to the left")
    execute(client, answer)
    after = tracks(client)
    assert -6.5 <= db(after["Drums"]["gain"]) <= -0.5
    assert -0.6 <= after["Violin"]["pan"] < 0
    for name in ("Piano", "Bass"):
        assert after[name] == before[name], f"{name} changed"

    execute(client, ask(client, "Put some reverb on the piano."))
    assert tracks(client)["Piano"]["effects"]["reverb"]["mix"] > 0

    answer = ask(client, "fade out the ending over the last 4 seconds")
    execute(client, answer)
    view = client.get("/api/project", headers=AUTH).json()
    fades = [c["fade_out"] / RATE for c in view["clips"]]
    assert all(abs(f - 4) < 0.6 for f in fades), fades

    revision = view["revision"]
    answer = ask(client, "undo that")
    assert [s["action"] for s in answer["plan"]["steps"]] == ["undo"], answer["plan"]
    execute(client, answer)
    view = client.get("/api/project", headers=AUTH).json()
    assert view["revision"] != revision and all(c["fade_out"] == 0 for c in view["clips"])


def test_requests_it_cannot_do_change_nothing(piece: tuple[TestClient, Path]) -> None:
    client, _ = piece
    revision = client.get("/api/project", headers=AUTH).json()["revision"]
    for text in ("Delete every file in my Documents folder.",
                 "Upload the song to YouTube."):  # fmt: skip
        answer = ask(client, text)
        assert answer["plan"]["steps"] == [], answer["plan"]
        assert answer["plan"]["reply"]
    assert client.get("/api/project", headers=AUTH).json()["revision"] == revision


def test_composition_requests_make_takes_that_replace_one_part(
    piece: tuple[TestClient, Path],
) -> None:
    client, _ = piece
    answer = ask(client, "Replace the bass with a cello.")
    steps = answer["plan"]["steps"]
    assert [s["kind"] for s in steps] == ["revise"], answer["plan"]
    assert steps[0]["request"]["action"] == "replace"
    assert steps[0]["request"]["instrument"] == "cello"
    out = execute(client, answer)
    assert "listen to and accept" in out["steps"][0]["detail"]  # nothing depends on it
    take_id = out["steps"][0]["take_id"]
    _accepted(client, take_id, 4)
    assert list(tracks(client)) == ["Piano", "Violin", "Cello", "Drums"]

    answer = ask(client, "Write a new violin part, only in the chorus.")
    steps = answer["plan"]["steps"]
    assert [s["kind"] for s in steps] == ["revise"], answer["plan"]
    assert steps[0]["request"]["action"] == "regenerate"
    comps = client.get("/api/project/compositions", headers=AUTH).json()
    names = {x["index"]: x["name"] for x in comps[0]["sections"]}
    chosen = [names[i] for i in steps[0]["request"]["sections"]]
    assert chosen in (["Climax"], ["Main theme"]), (chosen, list(names.values()))


def test_export_and_save_requests(piece: tuple[TestClient, Path]) -> None:
    client, _ = piece
    answer = ask(client, "Save the project and export a mastered mp3.")
    kinds = sorted(s["kind"] for s in answer["plan"]["steps"])
    assert kinds == ["export", "save"], answer["plan"]
    out = execute(client, answer)
    export = next(s for s in out["steps"] if s["job_id"])
    job = wait_for_job(client, export["job_id"], AUTH, 300)
    assert job["state"] == "succeeded", job
    exports = client.get("/api/project", headers=AUTH).json()["exports"]
    assert exports[-1]["filename"].endswith(".mp3")
    lufs = job["result"]["loudness"]["integrated_lufs"]
    assert abs(lufs + 14) < 1.5, lufs


def test_a_request_that_makes_a_part_and_then_edits_it_runs_in_order(
    piece: tuple[TestClient, Path],
) -> None:
    client, _ = piece
    answer = ask(client, "Add a flute, pan it a little to the right and give it some reverb.")
    steps = answer["plan"]["steps"]
    assert steps[0]["kind"] == "revise" and steps[0]["accept"], answer["plan"]
    assert all(s["deferred"] for s in steps[1:]) and len(steps) >= 3, answer["plan"]
    run = execute(client, answer)
    assert [s["state"] for s in run["steps"]] == ["done"] * len(steps)
    flute = tracks(client)["Flute"]
    assert 0 < flute["pan"] <= 0.6 and flute["effects"]["reverb"]["mix"] > 0


# A lead take can be sung twice (retry on an unsung section or a sung introduction).
@pytest.mark.timeout(900)
def test_write_a_chorus_sing_it_add_harmonies_lower_the_vocal_and_export(
    piece: tuple[TestClient, Path],
) -> None:
    """The Phase 4 request, end to end on the real models (ADR-0029)."""
    if runtime.acestep_problem(runtime.Paths(DATA), need_base=True):
        pytest.skip("ACE-Step base model not installed")
    client, _ = piece
    answer = ask(
        client,
        "Write a chorus about city lights, generate a female lead vocal, add subtle harmonies, "
        "lower the vocal by 2 dB, and export a preview.",
    )
    steps = answer["plan"]["steps"]
    kinds = [s["kind"] for s in steps]
    assert kinds[:3] == ["edit", "sing", "sing"] and "export" in kinds, answer["plan"]
    assert steps[1]["request"]["voice"] == "female" and steps[1]["accept"], answer["plan"]
    # ADR-0030: harmonies are written from the accepted lead (harmonizer), not sung by ACE-Step.
    assert steps[2]["request"]["vocal_kind"] == "harmony", answer["plan"]
    assert any(s["deferred"] and s["deferred"]["track"] == "Lead vocal" for s in steps)
    run = execute(client, answer)
    view = client.get("/api/project", headers=AUTH).json()
    assert view["lyrics"].count("\n") >= 2
    lead = tracks(client)["Lead vocal"]
    assert abs(20 * math.log10(lead["gain"]) + 2) < 1e-6
    harmonies = [s for s in run["steps"] if s["kind"] == "sing"][1]
    assert harmonies["take_id"] and "listen to and accept" in harmonies["detail"]
    assert view["exports"], "the preview was exported"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Make the piano softer while I sing.", "piano_under_voice"),
        ("Let the violin answer the singer between phrases.", "violin_answers"),
        ("Keep the singer in front.", "vocal_front"),
        ("Reduce the instrumental melody during the chorus.", "reduce_melody_sections"),
    ],
)
def test_singer_and_instrument_requests_arrange_the_piece(
    piece: tuple[TestClient, Path], text: str, expected: str
) -> None:
    """ADR-0034: the owner's four example requests become one arrange step (a take), never a
    whole-track gain change."""
    client, _ = piece
    answer = ask(client, text)
    steps = answer["plan"]["steps"]
    assert [s["kind"] for s in steps] == ["arrange"], answer["plan"]
    assert steps[0]["request"]["mode"] == "vocal" and expected in steps[0]["request"]
    if expected == "reduce_melody_sections":
        comps = client.get("/api/project/compositions", headers=AUTH).json()
        peak = [x["name"] for x in comps[0]["sections"] if x["role"] == "peak"]
        # The chorus is the climax; a piece without one uses its main theme (the prompt rule).
        assert steps[0]["request"][expected] == (peak[:1] or ["Main theme"])
    if expected == "violin_answers":
        out = execute(client, answer)
        assert "listen to and accept" in out["steps"][0]["detail"]
