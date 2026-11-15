"""Command interpreter (ADR-0015, first slice): a deterministic grammar, typed tools, one edit,
a report read back from the project. It never claims an edit it cannot do."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_placement import manifest
from tests.test_stems import project, service  # noqa: F401  (fixtures)
from xsample.assistant import grammar, tools
from xsample.project.model import Project
from xsample.project.service import ProjectService
from xsample.project.store import ProjectError

RATE = 44100


def plan(svc: ProjectService, text: str, **ctx: Any) -> grammar.Plan:
    return svc.read(lambda _r, p: grammar.interpret(p, text, grammar.Context(**ctx)))


def names(svc: ProjectService) -> dict[str, str]:
    """Track name -> id. The fixture has 'mix', 'center (mix)' and 'sides (mix)'."""
    return {t.name: t.id for t in svc.view_required().tracks}


def run(svc: ProjectService, p: grammar.Plan) -> tools.Report:
    return tools.execute(svc, [tools.StepIn(**s.model_dump()) for s in p.steps])


def db(gain: float) -> float:
    return 20 * math.log10(gain)


# --- interpretation ------------------------------------------------------------------------------


def test_track_commands_resolve_names_lists_numbers_and_groups(linked: Linked) -> None:
    svc, _parent, _placed = linked
    ids = names(svc)

    p = plan(svc, "Mute center")
    assert [(s.tool, s.params) for s in p.steps] == [
        ("track.mute", {"track_ids": [ids["center (mix)"]], "on": True})
    ]
    assert p.steps[0].summary == "Mute 'center (mix)'" and "no language model" in p.interpreter

    p = plan(svc, "unmute center and sides")
    assert p.steps[0].params == {
        "track_ids": [ids["center (mix)"], ids["sides (mix)"]],
        "on": False,
    }
    assert plan(svc, "solo track 1").steps[0].params["track_ids"] == [ids["mix"]]
    assert plan(svc, "mute the stems").steps[0].params["track_ids"] == [
        ids["center (mix)"],
        ids["sides (mix)"],
    ]
    assert len(plan(svc, "unsolo all tracks").steps[0].params["track_ids"]) == 3
    # An exact name wins over the other names that contain it.
    assert plan(svc, "mute mix").steps[0].params["track_ids"] == [ids["mix"]]


def test_gain_commands_are_decibels_with_engine_limits(linked: Linked) -> None:
    svc, _parent, _placed = linked
    ids = names(svc)
    p = plan(svc, "set the gain of sides to -6 dB")
    assert p.steps[0].tool == "track.gain" and p.steps[0].params["track_ids"] == [
        ids["sides (mix)"]
    ]
    assert db(p.steps[0].params["gain"]) == pytest.approx(-6.0)
    assert db(plan(svc, "set center to +3db").steps[0].params["gain"]) == pytest.approx(3.0)
    assert db(plan(svc, "turn sides down by 4.5 dB").steps[0].params["gain"]) == pytest.approx(-4.5)
    assert db(plan(svc, "make center louder").steps[0].params["gain"]) == pytest.approx(3.0)
    assert db(plan(svc, "turn up center by 2 db").steps[0].params["gain"]) == pytest.approx(2.0)
    assert db(plan(svc, "lower center").steps[0].params["gain"]) == pytest.approx(-3.0)

    for text in ("set the gain of sides to 20 dB", "turn center up by 13 dB"):
        refused = plan(svc, text)
        assert refused.steps == [] and "dB" in refused.unsupported[0].reason


def test_clip_commands_use_the_selection_the_playhead_and_exact_samples(linked: Linked) -> None:
    svc, _parent, placed = linked
    clip = placed[0]

    p = plan(svc, "split here", playhead=20000, clip_id=clip.id)
    assert (p.steps[0].tool, p.steps[0].params) == ("clip.split", {"clip_id": clip.id, "at": 20000})
    p = plan(svc, "split center at 0.5 s")
    assert p.steps[0].params == {"clip_id": clip.id, "at": 22050}
    assert plan(svc, "split at 0:01.5", clip_id=clip.id).steps[0].params["at"] == 66150
    assert plan(svc, "cut at 30000 samples", clip_id=clip.id).steps[0].params["at"] == 30000

    p = plan(svc, "trim to selection", selection=(clip.track_id, 5000, 30000))
    assert (p.steps[0].tool, p.steps[0].params) == (
        "clip.trim",
        {"clip_id": clip.id, "start": 5000, "end": 30000},
    )
    p = plan(svc, "trim center from 0.5 s to 1 s")
    assert p.steps[0].params == {"clip_id": clip.id, "start": 22050, "end": 44100}

    assert plan(svc, "move to playhead", playhead=777, clip_id=clip.id).steps[0].params == {
        "clip_id": clip.id,
        "timeline_start": 777,
    }
    assert plan(svc, "move sides later by 100 ms").steps[0].params["timeline_start"] == 1000 + 4410
    assert (
        plan(svc, "move it earlier by 1000 samples", clip_id=clip.id)
        .steps[0]
        .params["timeline_start"]
        == 0
    )
    assert plan(svc, "remove the clip", clip_id=clip.id).steps[0].tool == "clip.delete"
    assert plan(svc, "unlink", clip_id=clip.id).steps[0].tool == "clip.unlink"
    assert [s.tool for s in plan(svc, "undo").steps] == ["history.undo"]

    # Several commands in one request, in order.
    p = plan(svc, "mute mix, then set center to -3 dB; solo sides")
    assert [s.tool for s in p.steps] == ["track.mute", "track.gain", "track.solo"]


@pytest.mark.parametrize(
    ("text", "ctx", "needle"),
    [
        ("mute guitar", {}, "no track called 'guitar'"),
        ("mute i", {}, "Which track do you mean"),
        ("split here", {}, "Select a clip first"),
        ("trim to selection", {}, "Drag on a clip"),
        ("mute track 9", {}, "no track 9"),
        ("split center at tomorrow", {}, "not a position"),
        ("undo and then mute mix", {}, "on their own"),
    ],
)
def test_ambiguous_requests_ask_instead_of_guessing(
    linked: Linked,
    text: str,
    ctx: dict[str, Any],
    needle: str,
) -> None:
    svc, _parent, _placed = linked
    p = plan(svc, text, **ctx)
    assert p.steps == [] and p.clarification is not None and needle in p.clarification


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("make it sound like R&B", "not understood as a transformation"),
        ("remove the vocals", "separation model"),
        ("isolate the drums", "separation model"),
        ("generate a song about the sea", "not understood as a generation request"),
        ("write an intro", "not understood as a generation request"),
        ("change the tempo to 120 bpm", "time-stretching"),
        ("transpose up 2 semitones", "pitch-shifting"),
        ("add reverb to center", "Effects"),
        ("replace the guitar with a piano", "not understood as an instrument request"),
        ("change the singer", "not understood as a vocal request"),
        ("export this as flac", "Export selection"),
        ("what is the key", "Analysis panel"),
        ("analyze the chords", "Analysis panel"),
        ("xyzzy plugh", "Not understood"),
        ("split center at 100 s", "is not inside the clip"),
    ],
)
def test_unsupported_requests_are_explained_and_plan_nothing(
    linked: Linked,
    text: str,
    needle: str,
) -> None:
    svc, _parent, _placed = linked
    before = manifest(svc)
    p = plan(svc, text)
    assert p.steps == [], "nothing is planned for a request that cannot be done"
    assert p.unsupported and needle in p.unsupported[0].reason
    assert manifest(svc) == before

    # One impossible part stops the whole request: it is not half done.
    mixed = plan(svc, f"mute mix; {text}")
    assert mixed.steps == [] and mixed.unsupported


# --- execution -----------------------------------------------------------------------------------


def test_a_plan_runs_as_one_edit_and_reports_what_the_project_says(linked: Linked) -> None:
    svc, _parent, placed = linked
    ids = names(svc)
    revision = svc.view_required().revision
    p = plan(svc, "mute mix, then set sides to -6 dB, then split center at 0.5 s")
    report = run(svc, p)

    assert report.status == "done" and [r.status for r in report.results] == ["done"] * 3
    assert report.revision_before == revision and report.revision_after == revision + 1
    view = svc.view_required()
    track = {t.id: t for t in view.tracks}
    assert track[ids["mix"]].muted is True
    assert db(track[ids["sides (mix)"]].gain) == pytest.approx(-6.0)
    assert len(view.clips) == 5 and {c.timeline_start for c in view.clips} == {0, 1000, 22050}
    assert "'mix' (muted" in report.results[0].detail
    assert "-6.0 dB" in report.results[1].detail
    assert "2 clip(s) cut at sample 22050" in report.results[2].detail
    assert report.project.revision == view.revision

    # The whole command is one undo step.
    assert view.undo.undo_label == "assistant.run"
    svc.undo()
    after = svc.view_required()
    assert len(after.clips) == 3 and not {t.id: t for t in after.tracks}[ids["mix"]].muted
    assert [c.id for c in after.clips if c.id in {x.id for x in placed}]


def test_a_failing_step_rolls_everything_back_and_is_reported(linked: Linked) -> None:
    svc, _parent, placed = linked
    ids = names(svc)
    before = manifest(svc)
    steps = [
        tools.StepIn(tool="track.mute", params={"track_ids": [ids["mix"]], "on": True}),
        tools.StepIn(tool="clip.split", params={"clip_id": placed[0].id, "at": 10**9}),
        tools.StepIn(tool="track.add", params={"name": "never"}),
    ]
    report = tools.execute(svc, steps)
    assert report.status == "failed"
    assert [r.status for r in report.results] == ["rolled_back", "failed", "not_run"]
    assert "split point" in report.results[1].detail
    assert manifest(svc) == before and report.revision_after == report.revision_before


def test_invalid_steps_are_refused_before_anything_runs(linked: Linked) -> None:
    svc, _parent, placed = linked
    ids = names(svc)
    before = manifest(svc)
    good = tools.StepIn(tool="track.mute", params={"track_ids": [ids["mix"]], "on": True})
    bad: list[tuple[tools.StepIn, str]] = [
        (tools.StepIn(tool="project.delete", params={}), "unknown tool"),
        (tools.StepIn(tool="track.gain", params={"track_ids": [ids["mix"]], "gain": 9}), "gain"),
        (tools.StepIn(tool="track.mute", params={"track_ids": [ids["mix"]]}), "on"),
        (
            tools.StepIn(tool="clip.move", params={"clip_id": placed[0].id, "timeline_start": -1}),
            "timeline_start",
        ),
        (tools.StepIn(tool="track.add", params={"name": "x", "path": "C:/"}), "path"),
        (tools.StepIn(tool="history.undo", params={}), "on their own"),
    ]
    for step, needle in bad:
        with pytest.raises(ProjectError, match=needle):
            tools.execute(svc, [good, step])
        assert manifest(svc) == before


def test_every_tool_the_grammar_emits_is_registered() -> None:
    import inspect
    import re

    source = inspect.getsource(grammar)
    emitted = set(re.findall(r'tool="([a-z.]+)"', source)) | {"track.mute", "track.solo"}
    assert emitted <= set(tools.TOOLS)
    assert all(issubclass(t.params, tools._P) for t in tools.TOOLS.values())
    assert Project  # the tools only use the manifest model and `ops`


# --- API -----------------------------------------------------------------------------------------


def test_api_plan_is_read_only_and_run_edits(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    r = client.get("/api/assistant", headers=auth)
    assert r.status_code == 200 and r.json()["language_model"] is False
    assert {t["name"] for t in r.json()["tools"]} == set(tools.TOOLS)

    r = client.post("/api/assistant/plan", headers=auth, json={"text": "mute everything"})
    assert r.status_code in (404, 409, 422), "no project is open"

    r = client.post("/api/projects", headers=auth, json={"name": "Asst", "sample_rate": RATE})
    assert r.status_code == 200, r.text
    wav = write_wav(tmp_path / "tone.wav", sine_array(1.0, RATE, (440.0,)), RATE)
    r = client.post(
        "/api/project/import", headers=auth, params={"filename": wav.name}, content=wav.read_bytes()
    )
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    revision = client.get("/api/project", headers=auth).json()["revision"]

    r = client.post(
        "/api/assistant/plan", headers=auth, json={"text": "turn tone down by 6 dB then mute tone"}
    )
    assert r.status_code == 200, r.text
    planned = r.json()
    assert [s["tool"] for s in planned["steps"]] == ["track.gain", "track.mute"]
    assert client.get("/api/project", headers=auth).json()["revision"] == revision

    r = client.post("/api/assistant/run", headers=auth, json={"steps": planned["steps"]})
    assert r.status_code == 200, r.text
    report = r.json()
    assert report["status"] == "done" and report["project"]["revision"] == revision + 1
    track = report["project"]["tracks"][0]
    assert track["muted"] is True and db(track["gain"]) == pytest.approx(-6.0)

    r = client.post("/api/assistant/plan", headers=auth, json={"text": "make it sound like jazz"})
    assert r.json()["steps"] == [] and "AI panel" in r.json()["unsupported"][0]["reason"]

    assert client.post("/api/assistant/run", headers=auth, json={"steps": []}).status_code == 422
    assert (
        client.post(
            "/api/assistant/run", headers=auth, json={"steps": [{"tool": "rm", "params": {}}]}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/assistant/plan", headers=auth, json={"text": "x" * 501}).status_code
        == 422
    )
    for method, route in (("get", ""), ("post", "/plan"), ("post", "/run")):
        assert getattr(client, method)(f"/api/assistant{route}").status_code in (401, 403)
