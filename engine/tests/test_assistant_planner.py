"""Language-model planner (ADR-0028) without the model: the schema it is held to, the prompt it
reads, and the engine's second check of whatever it proposes. Real inference is tested by
`tests/test_assistant_model.py` (`pytest -m assistant`)."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_stems import project, service  # noqa: F401  (fixtures)
from xsample.assistant import llm, planner, tools
from xsample.project.service import ProjectService


def resolve(svc: ProjectService, actions: list[dict[str, Any]], **ctx: Any) -> planner.ModelPlan:
    data = {"reply": "ok", "actions": actions}
    return svc.read(lambda _r, p: planner.resolve(p, data, planner.Context(**ctx), "test"))


def run(svc: ProjectService, plan: planner.ModelPlan) -> tools.Report:
    return tools.execute(svc, [s.edit for s in plan.steps if s.edit is not None])


def track(svc: ProjectService, name: str) -> Any:
    return next(t for t in svc.view_required().tracks if t.name == name)


def test_the_schema_names_only_this_project_and_the_fixed_actions(linked: Linked) -> None:
    svc, _parent, _placed = linked
    schema = svc.read(lambda _r, p: planner.schema(p, planner.Context()))
    branches = schema["properties"]["actions"]["items"]["anyOf"]
    actions = [b["properties"]["action"]["const"] for b in branches]
    assert actions == list(planner.ACTIONS_HELP)
    assert all(b["additionalProperties"] is False for b in branches)
    gain = next(b for b in branches if b["properties"]["action"]["const"] == "set_gain")
    assert gain["properties"]["track"]["enum"] == ["center (mix)", "mix", "sides (mix)"]
    assert schema["properties"]["actions"]["maxItems"] == planner.MAX_ACTIONS
    json.dumps(schema)  # llama.cpp reads it as JSON


def test_the_prompt_describes_the_project_without_audio(linked: Linked) -> None:
    svc, _parent, _placed = linked
    prompt = svc.read(lambda _r, p: planner.build_prompt(p, planner.Context(), "pan mix left"))
    assert prompt.startswith("<|im_start|>system\n") and prompt.endswith("<|im_start|>assistant\n")
    assert "- 'mix': +0.0 dB, pan centre" in prompt and "pan mix left" in prompt
    assert "cannot\nrun programs" in prompt


def test_mixing_actions_resolve_to_checked_tool_steps_and_run_as_one_undo_step(
    linked: Linked,
) -> None:
    svc, _parent, _placed = linked
    plan = resolve(svc, [
        {"action": "change_gain", "track": "mix", "by_db": -4},
        {"action": "set_pan", "track": "sides (mix)", "pan": -30},
        {"action": "set_effects", "track": "mix", "reverb": 25, "eq_high_db": 2},
        {"action": "master_gain", "db": -3},
        {"action": "fade", "track": "mix", "fade_in_s": 0.1, "fade_out_s": 0.2},
    ])  # fmt: skip
    assert plan.problems == []
    assert [s.edit.tool for s in plan.steps if s.edit] == [
        "track.gain", "track.pan", "track.effects", "master.gain", "clip.mix", "clip.mix",
    ]  # fmt: skip
    before = svc.view_required().revision
    report = run(svc, plan)
    assert report.status == "done", report
    view = svc.view_required()
    assert 20 * math.log10(track(svc, "mix").gain) == pytest.approx(-4.0)
    assert track(svc, "sides (mix)").pan == pytest.approx(-0.3)
    fx = track(svc, "mix").effects
    assert fx.reverb.mix == pytest.approx(0.25) and fx.eq.high_db == 2.0
    assert fx.delay.mix == 0  # settings that were not named stay as they were
    assert 20 * math.log10(view.master.gain) == pytest.approx(-3.0, abs=1e-3)
    assert view.revision == before + 1
    svc.undo()
    assert track(svc, "mix").gain == 1.0 and track(svc, "sides (mix)").pan == 0.0


def test_proposals_that_do_not_fit_the_project_are_refused_not_guessed(linked: Linked) -> None:
    svc, _parent, _placed = linked
    plan = resolve(svc, [
        {"action": "set_gain", "track": "Piano", "db": -3},
        {"action": "rm -rf", "track": "mix"},
        {"action": "regenerate_part", "track": "mix"},
        {"action": "add_instrument", "instrument": "flute"},
        {"action": "trim", "track": "mix", "start_s": 5, "end_s": 1},
        {"action": "mute", "track": "mix", "on": True},
    ])  # fmt: skip
    assert [s.action for s in plan.steps] == ["mute"]
    text = " | ".join(plan.problems)
    assert "no track called 'Piano'" in text and "'rm -rf' is not an action" in text
    assert "not a part of a Structured Composition" in text
    assert "no Structured Composition" in text and "must come after" in text


def test_undo_runs_alone_and_consequential_steps_are_marked(linked: Linked) -> None:
    svc, _parent, _placed = linked
    plan = resolve(svc, [{"action": "undo"}, {"action": "mute", "track": "mix", "on": True}])
    assert [s.kind for s in plan.steps] == ["history"] and plan.problems
    plan = resolve(svc, [
        {"action": "remove_track", "track": "mix"},
        {"action": "export", "format": "mp3", "master": True},
    ])  # fmt: skip
    assert [s.consequential for s in plan.steps] == [True, True]
    assert plan.steps[1].request is not None and plan.steps[1].request["master_lufs"] == -14.0


def test_composition_parts_resolve_to_revision_requests(linked: Linked) -> None:
    svc, _parent, _placed = linked
    mix = track(svc, "mix")
    comp = planner.Composition(
        composition_id="c" * 32, title="Piece", key="A minor", bpm=80.0,
        sections=[{"index": 0, "name": "intro", "start_s": 0, "end_s": 8},
                  {"index": 1, "name": "chorus", "start_s": 8, "end_s": 16}],
        parts=[{"source_id": "s1", "slug": "violin", "name": "Violin", "track_ids": [mix.id]}],
        available=["flute", "cello"],
    )  # fmt: skip
    plan = resolve(svc, [
        {"action": "regenerate_part", "track": "mix", "sections": ["chorus"]},
        {"action": "replace_instrument", "track": "mix", "instrument": "flute"},
        {"action": "add_instrument", "instrument": "cello"},
        {"action": "replace_instrument", "track": "mix", "instrument": "piano"},
    ], compositions=[comp])  # fmt: skip
    assert [s.request for s in plan.steps] == [
        {"source_id": "s1", "action": "regenerate", "sections": [1]},
        {"source_id": "s1", "action": "replace", "instrument": "flute"},
        {"source_id": "s1", "action": "add", "instrument": "cello"},
    ]
    assert plan.problems == ["replace_instrument: the composition already has a piano part"]


def test_model_output_is_parsed_and_missing_files_are_reported(tmp_path: Any) -> None:
    assert llm.extract_json('noise {"reply": "x", "actions": []} ') == {"reply": "x", "actions": []}
    with pytest.raises(llm.ModelFailed):
        llm.extract_json("no json here")
    assert "not installed" in (llm.problem(llm.Paths(tmp_path)) or "")
