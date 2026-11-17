"""Vocal-first arrangement (Phase 5C, ADR-0034): phrase map, arranger, mix and assistant.

Synthetic signals and scores only; rendering through the engine is in
test_composition_models.py (`-m generation`). These check placement and rules, not how the
result sounds: that is the owner's listening review.
"""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_stems import project, service  # noqa: F401  (fixtures)
from xsample.assistant import orchestrator, planner
from xsample.generation import arrange, composer, performance, phrase_map, vocal_mix, vocals
from xsample.generation.phrase_map import Phrase, PhraseMap, SungNote

RATE = 48000


@pytest.fixture
def song() -> dict[str, Any]:
    spec = composer.Spec(title="Still", style="ballad", bpm=70.0, tonic=2, mode="major",
                         duration_s=40.0, instruments=("piano", "violin"), seed=51,
                         form="song")  # fmt: skip
    score = composer.compose(spec)
    score["spec"] = {"tonic": 2, "mode": "major"}
    return score


def _tone(midi: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    f = 440.0 * 2 ** ((midi - 69) / 12)
    voice = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 13))  # bright, like a voice
    edge = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)
    out: np.ndarray = (0.2 * voice * edge).astype(np.float32)
    return out


def _sung(parts: list[tuple[float, float, list[int]]], total: float) -> np.ndarray:
    """Phrases (start, end, pitches sung one after the other) on silence."""
    audio = np.zeros(int(total * RATE), np.float32)
    for a, b, pitches in parts:
        step = (b - a) / len(pitches)
        for k, m in enumerate(pitches):
            x = _tone(m, step)
            at = int((a + k * step) * RATE)
            audio[at : at + len(x)] += x
    return audio[None, :]


def _pmap(spans: list[tuple[float, float]], pitches: list[int]) -> PhraseMap:
    phrases = []
    for a, b in spans:
        step = (b - a) / len(pitches)
        notes = [SungNote(a + k * step, a + (k + 1) * step, m, 1.0) for k, m in enumerate(pitches)]
        phrases.append(Phrase(a, b, "Main theme", 0.5, -20.0, notes))
    return PhraseMap(phrases, [])


def _part(score: dict[str, Any], slug: str) -> dict[str, Any]:
    return next(p for p in score["parts"] if p["slug"] == slug)


# --- phrase map -------------------------------------------------------------------------------


def test_phrase_edges_rests_and_notes_are_measured_from_the_voice() -> None:
    audio = _sung([(1.0, 3.0, [62, 64, 66, 67]), (3.2, 4.5, [69, 67]),
                   (6.0, 8.0, [66, 64, 62, 61])], 10.0)  # fmt: skip
    pm = phrase_map.from_audio(audio, RATE, [{"name": "Verse", "start_s": 0, "end_s": 10}])
    # A 0.2 s breath does not end a phrase; a 1.5 s rest does.
    assert len(pm.phrases) == 2, pm.spans()
    (a0, b0), (a1, b1) = pm.spans()
    assert abs(a0 - 1.0) < 0.06 and abs(b0 - 4.5) < 0.06
    assert abs(a1 - 6.0) < 0.06 and abs(b1 - 8.0) < 0.06
    assert pm.rests() == [(b0, a1)]
    assert [n.midi for n in pm.phrases[1].notes] == [66, 64, 62, 61]
    assert all(p.source == "audio" and not p.verified for p in pm.phrases)  # estimates
    assert pm.phrases[0].section == "Verse"
    assert PhraseMap.from_json(pm.to_json()) == pm


def test_singing_outside_the_lyric_plan_is_not_taken_as_a_phrase(song: dict[str, Any]) -> None:
    placed = vocals.place("[Main theme]\nIn green and quiet places", song["sections"])
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    audio = _sung([(1.0, 2.0, [64, 66]), (main["start_s"] + 0.5, main["start_s"] + 3, [66, 64])],
                  main["end_s"] + 1)  # fmt: skip
    pm = phrase_map.from_audio(audio, RATE, song["sections"], placed)
    assert len(pm.phrases) == 1 and pm.phrases[0].section == "Main theme"


def test_before_anything_is_sung_the_plan_gives_where_singing_is_allowed(
    song: dict[str, Any],
) -> None:
    pm = phrase_map.from_plan(song["sections"])
    assert [p.section for p in pm.phrases] == ["Main theme", "Climax"]
    assert pm.source == "plan" and all(not p.notes for p in pm.phrases)


# --- arranger ---------------------------------------------------------------------------------


def _inside(score: dict[str, Any], pm: PhraseMap) -> list[tuple[list[float], float]]:
    """Rows of the arranged piano that start inside a phrase, with their time in seconds."""
    clock = performance.BeatMap(score["bar_starts_s"], score["bpm"])
    return [(r, clock.seconds(r[0])) for r in _part(score, "piano")["score"]
            if any(a <= clock.seconds(r[0]) <= b for a, b in pm.spans())]  # fmt: skip


def test_the_piano_keeps_its_bass_and_moves_out_of_the_voice(song: dict[str, Any]) -> None:
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    pm = _pmap([(main["start_s"], main["end_s"])], [62, 64, 66, 64, 62, 64])
    written = copy.deepcopy(_part(song, "piano")["score"])
    clock = performance.BeatMap(song["bar_starts_s"], song["bpm"])
    report = arrange.arrange(song, pm, arrange.Settings())
    piano = _part(song, "piano")
    assert piano["written"] == written  # the instrumental score is kept
    lo, hi = report.windows[0]["register"]
    assert lo == 62 and 64 <= hi <= 66  # the sung range's 15th..85th percentile
    inside = _inside(song, pm)
    for beat in {r[0] for r, _t in inside}:
        chord = sorted(r[2] for r, _t in inside if r[0] == beat)
        bass = min(r[2] for r in written if r[0] == beat)
        assert chord[0] == bass  # the harmony's foundation and pulse are untouched
        assert not [p for p in chord[1:] if lo - 1 <= p <= hi + 1], (beat, chord)
    assert report.piano_moved > 0

    # Outside the phrase nothing changes.
    lo_s, hi_s = main["start_s"] - 1, main["end_s"] + 1

    def outside(rows: list[list[float]]) -> list[list[float]]:
        return sorted(r for r in rows
                      if not lo_s <= clock.seconds(r[0]) <= hi_s)  # fmt: skip

    assert outside(piano["score"]) == outside(written)
    # Every chord onset still sounds: the piano is lighter, not empty.
    onsets = {r[0] for r in written if main["start_s"] <= clock.seconds(r[0]) <= main["end_s"]}
    kept = {r[0] for r in piano["score"] if r[0] in onsets}
    assert len(kept) >= 0.85 * len(onsets)


def test_stepping_back_further_thins_the_chords_and_zero_leaves_the_piano_alone(
    song: dict[str, Any],
) -> None:
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    pm = _pmap([(main["start_s"], main["end_s"])], [62, 64, 66, 64])
    counts = {}
    for amount in (0.0, 0.5, 1.0):
        score = copy.deepcopy(song)
        arrange.arrange(score, pm, arrange.Settings(piano_under_voice=amount))
        counts[amount] = len(_part(score, "piano")["score"])
    assert counts[0.0] == len(_part(song, "piano")["score"])
    assert counts[0.0] >= counts[0.5] > counts[1.0]


def test_the_violin_answers_in_a_rest_and_never_over_the_voice(song: dict[str, Any]) -> None:
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    a, b = main["start_s"], main["end_s"]
    mid = (a + b) / 2
    pm = _pmap([(a, mid - 2.0), (mid + 1.5, b)], [62, 64, 66, 64, 62])  # a 3.5 s rest
    report = arrange.arrange(song, pm, arrange.Settings())
    assert report.violin_answers == 1, report.rests_considered
    clock = performance.BeatMap(song["bar_starts_s"], song["bpm"])
    written = {tuple(r) for r in _part(song, "violin")["written"]}
    swells = _part(song, "violin")["swells"]
    added = [r for r in _part(song, "violin")["score"] if tuple(r) not in written
             and not any(abs(r[0] - s[0]) < 1e-6 for s in swells)]  # fmt: skip
    answer = [r for r in added if mid - 2.0 <= clock.seconds(r[0]) < mid + 1.5]
    assert 2 <= len(answer) <= 4
    assert clock.seconds(answer[-1][0] + answer[-1][1]) <= mid + 1.5  # ends before the singer
    scale = {(2 + i) % 12 for i in arrange.SCALES["major"]}
    assert all(int(r[2]) % 12 in scale for r in answer)
    assert all(arrange.VIOLIN_LOW <= r[2] <= arrange.VIOLIN_HIGH for r in answer)


def test_a_short_breath_gets_no_answer_and_says_why(song: dict[str, Any]) -> None:
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    a, b = main["start_s"], main["end_s"]
    pm = _pmap([(a, (a + b) / 2), ((a + b) / 2 + 0.4, b)], [62, 64, 66])
    report = arrange.arrange(song, pm, arrange.Settings())
    assert report.violin_answers == 0 and report.piano_fills == 0
    assert report.rests_considered[0]["used"] == "too short for an answer"


def test_the_violin_swells_into_the_climax(song: dict[str, Any]) -> None:
    arrange.arrange(song, phrase_map.from_plan(song["sections"]), arrange.Settings())
    violin = _part(song, "violin")
    climax = next(s for s in song["sections"] if s["role"] == "peak")
    clock = performance.BeatMap(song["bar_starts_s"], song["bpm"])
    assert violin["swells"]
    at, length = violin["swells"][0]
    assert clock.seconds(at) < climax["start_s"] <= clock.seconds(at + length) + 0.5
    # The performance layer plays it as a crescendo through the note.
    from xsample.generation import compose_job

    compose_job.apply_performance(song)
    played = _part(song, "violin")
    note = min(played["notes"], key=lambda n: abs(n.start - clock.seconds(at)))
    cc11 = [
        c.value
        for c in played["controls"]
        if c.controller == 11 and note.start <= c.time <= note.start + note.duration
    ]
    assert cc11 and cc11[-1] > cc11[0] + 10


def test_the_instrumental_mode_is_the_score_as_written(song: dict[str, Any]) -> None:
    before = copy.deepcopy(song)
    main = next(s for s in song["sections"] if s["name"] == "Main theme")
    pm = _pmap([(main["start_s"], main["end_s"])], [62, 64, 66])
    report = arrange.arrange(song, pm, arrange.Settings(mode="instrumental"))
    assert report.piano_moved == report.violin_answers == 0
    assert [p["score"] for p in song["parts"]] == [p["score"] for p in before["parts"]]
    # A vocal arrangement made after it starts again from the written score.
    arrange.arrange(song, pm, arrange.Settings())
    again = copy.deepcopy(song)
    arrange.arrange(again, pm, arrange.Settings())
    assert [p["score"] for p in again["parts"]] == [p["score"] for p in song["parts"]]


def test_reduced_melody_sections_are_thinned_without_singing(song: dict[str, Any]) -> None:
    score = copy.deepcopy(song)
    report = arrange.arrange(score, PhraseMap([], []),
                             arrange.Settings(reduce_melody_sections=("Ending",)))  # fmt: skip
    assert report.piano_moved + report.piano_left_out > 0
    untouched = copy.deepcopy(song)
    arrange.arrange(untouched, PhraseMap([], []), arrange.Settings())
    assert _part(untouched, "piano")["score"] == _part(song, "piano")["score"]


# --- mix --------------------------------------------------------------------------------------


def test_the_step_back_ramps_smoothly_and_leaves_the_rest_alone(tmp_path: Path) -> None:
    t = np.arange(8 * RATE) / RATE
    env = vocal_mix.envelope(t, [(3.0, 5.0)])
    assert env[t < 3.0 - vocal_mix.LEAD_S - vocal_mix.RAMP_S].max() == 0.0
    assert env[(t > 3.0) & (t < 5.0)].min() == 1.0
    assert np.abs(np.diff(env)).max() < 2.0 / (vocal_mix.RAMP_S * RATE)  # no step
    noise = np.random.default_rng(1).standard_normal((8 * RATE, 2)).astype(np.float32) * 0.1
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, noise, RATE, subtype="FLOAT")
    vocal_mix.step_back(src, dst, [(3.0, 5.0)], broadband_db=2.0, presence_db=4.0)
    out, _ = sf.read(dst, dtype="float64")
    assert out.shape == noise.shape
    early = slice(0, int(2.4 * RATE))
    assert np.abs(out[early] - noise[early]).max() < 1e-6
    inside = slice(int(3.2 * RATE), int(4.8 * RATE))
    ratio = 20 * np.log10(np.std(out[inside]) / np.std(noise[inside]))
    assert -4.5 < ratio < -2.0  # 2 dB broadband plus a 4 dB dip of one band of white noise
    assert np.abs(out).max() <= np.abs(noise).max() + 1e-6  # never louder, never clipped


def test_the_masking_indicator_sees_a_louder_accompaniment(tmp_path: Path) -> None:
    voice = _sung([(0.5, 3.5, [64, 66, 67])], 4.0)[0]
    rng = np.random.default_rng(2)
    pm = _pmap([(0.5, 3.5)], [64, 66, 67])
    sf.write(tmp_path / "v.wav", voice, RATE)
    results = []
    for level in (0.005, 0.2):
        path = tmp_path / f"a{level}.wav"
        sf.write(path, (rng.standard_normal(len(voice)) * level).astype(np.float32), RATE)
        results.append(vocal_mix.masking(tmp_path / "v.wav", [path], pm))
    quiet, loud = (r["presence_1500_4500_hz"] for r in results)
    assert quiet["frames"] > 50
    assert quiet["median_vocal_to_accompaniment_db"] > loud["median_vocal_to_accompaniment_db"]
    assert loud["accompaniment_at_or_over_vocal"] > quiet["accompaniment_at_or_over_vocal"]


def test_note_collisions_count_unisons_and_the_voice_register() -> None:
    pm = _pmap([(0.0, 4.0)], [62, 64, 66, 64])
    from xsample.generation.midi import Note

    parts = {"violin": [Note(0.0, 4.0, 64, 60, 0), Note(1.0, 0.5, 76, 60, 0)]}
    got = vocal_mix.collisions(parts, pm)["violin"]
    assert got["notes_on_a_sung_pitch"] == 1 and got["notes_an_octave_from_a_sung_pitch"] == 1
    assert got["melodic_onsets_while_singing"] == 1  # the short 76, not the held 64
    assert 0.8 < got["share_in_vocal_register"] <= 1.0


# --- assistant --------------------------------------------------------------------------------


def _ctx(song: dict[str, Any], source: str, request: str) -> planner.Context:
    sections = [{"index": i, "name": s["name"], "start_s": s["start_s"], "end_s": s["end_s"],
                 "role": s["role"], "sung": s["role"] in vocals.SINGABLE}
                for i, s in enumerate(song["sections"])]  # fmt: skip
    comp = planner.Composition(composition_id="c" * 32, title="Still", key="D major", bpm=70,
                               sections=sections, parts=[{"source_id": source, "slug": "piano",
                               "name": "Piano", "track_ids": []}], available=[])  # fmt: skip
    return planner.Context(compositions=[comp], request=request)


@pytest.mark.parametrize(
    ("request_text", "action", "expected"),
    [
        ("Make the piano softer while I sing.", {"piano": "softer"},
         {"piano_under_voice": 0.7}),
        ("Let the violin answer the singer between phrases.", {"violin": "answer"},
         {"violin_answers": True, "violin_under_voice": "sustain"}),
        ("Keep the singer in front.", {"singer_in_front": True}, {"vocal_front": 0.85}),
        ("Reduce the instrumental melody during the chorus.",
         {"reduce_melody_sections": ["Main theme"]}, {"reduce_melody_sections": ["Climax"]}),
    ],
)  # fmt: skip
def test_the_assistant_arranges_around_the_singer(
    linked: Linked,
    song: dict[str, Any],
    request_text: str,
    action: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    svc, _parent, _placed = linked
    source = svc.view_required().sources[0].id
    ctx = _ctx(song, source, request_text)
    data = {"reply": "", "actions": [{"action": "arrange", "mode": "vocal", **action}]}
    plan = svc.read(lambda _r, p: planner.resolve(p, data, ctx, "t"))
    assert plan.problems == [], plan.problems
    (step,) = plan.steps
    assert step.kind == "arrange" and step.request is not None
    # Only what was asked: the route keeps every other setting as it is.
    assert step.request == {"source_id": source, "mode": "vocal", **expected}
    from xsample.api.routes_generation import ArrangementRequest

    ArrangementRequest.model_validate(step.request)
    assert "arrange" in planner.schema(svc.read(lambda _r, p: p), ctx)["properties"]["actions"][
        "items"]["anyOf"][-5]["properties"]["action"]["const"]  # fmt: skip


def test_the_assistant_refuses_to_arrange_without_a_composition(linked: Linked) -> None:
    svc, _parent, _placed = linked
    data = {"reply": "", "actions": [{"action": "arrange", "mode": "vocal"}]}
    plan = svc.read(lambda _r, p: planner.resolve(p, data, planner.Context(), "t"))
    assert not plan.steps and "no Structured Composition" in plan.problems[0]


def test_an_arranged_take_is_checked_part_by_part() -> None:
    good = {"peak": 0.5, "peak_dbfs": -6.0, "clipped_samples": 0, "silent_fraction": 0.1,
            "duration_s": 40.0}  # fmt: skip
    bad = {**good, "clipped_samples": 3}
    take = {"parts": [{"name": "Piano", "measurements": good},
                      {"name": "Violin", "measurements": bad}]}  # fmt: skip
    assert orchestrator.check_take(take, 40.0) == "the new violin has 3 clipped samples"
    take["parts"][1]["measurements"] = good
    assert orchestrator.check_take(take, 40.0) is None
