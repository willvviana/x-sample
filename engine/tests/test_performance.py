"""The performance layer (ADR-0032): rules, not randomness."""

from __future__ import annotations

import itertools

import numpy as np

from xsample.generation import compose_job, composer, performance

SPEC = composer.Spec(
    title="t", style="ballad", bpm=72.0, tonic=2, mode="minor", duration_s=40.0,
    instruments=("piano", "violin"), seed=41, roles=("piano", "violin", None),
)  # fmt: skip


def _play(score: dict, slug: str, settings: performance.Settings | None = None):  # type: ignore[no-untyped-def,type-arg]
    part = next(p for p in score["parts"] if p["slug"] == slug)
    firsts = [s["first_bar"] for s in score["sections"]]
    return part, *performance.perform(part, score["bar_starts_s"], score["bpm"], firsts, settings)


def test_the_composer_records_its_written_score_without_changing_its_playing() -> None:
    score = composer.compose(SPEC)
    again = composer.compose(SPEC)
    piano = next(p for p in score["parts"] if p["slug"] == "piano")
    assert len(piano["score"]) == len(piano["notes"]) > 50
    assert piano["notes"] == next(p for p in again["parts"] if p["slug"] == "piano")["notes"]
    beat, beats, pitch, velocity = piano["score"][0]
    assert beat >= 0 and beats > 0 and 0 <= pitch <= 127 and 1 <= velocity <= 127


def test_the_same_score_always_plays_the_same_way() -> None:
    score = composer.compose(SPEC)
    _, a, ca = _play(score, "piano")
    _, b, cb = _play(score, "piano")
    assert a == b and ca == cb


def test_mechanical_playback_is_on_the_grid_at_written_velocities() -> None:
    score = composer.compose(SPEC)
    part, notes, controls = _play(score, "piano", performance.Settings.mechanical())
    beats = performance.BeatMap(score["bar_starts_s"], score["bpm"])
    expected = sorted((round(beats.seconds(r[0]), 4), r[2]) for r in part["score"])
    assert sorted((round(n.start, 4), n.pitch) for n in notes) == expected
    assert not [c for c in controls if c.controller == 64]


def test_dynamics_follow_the_phrase_and_the_top_voice_sings() -> None:
    score = composer.compose(SPEC)
    part, notes, _ = _play(score, "piano")
    plain = {(round(n.start, 3), n.pitch): n.velocity
             for n in _play(score, "piano", performance.Settings.mechanical())[1]}  # fmt: skip
    firsts = [s["first_bar"] for s in score["sections"]]
    groups = performance.phrases(part["score"], [4.0 * (b - 1) for b in firsts])
    assert len(groups) >= 4
    # Averaged over the piece, the middle of a phrase is louder than its start and its end.
    by_pos: dict[str, list[float]] = {"start": [], "peak": [], "end": []}
    shaped = sorted(notes, key=lambda n: n.start)
    assert len(shaped) == len(plain)
    beats = performance.BeatMap(score["bar_starts_s"], score["bpm"])
    for g in groups:
        span = g.end - g.start
        for r in g.notes:
            x = (r[0] - g.start) / span
            t = beats.seconds(r[0])
            near = min(shaped, key=lambda n, t=t, p=r[2]: abs(n.start - t) + 100 * (n.pitch != p))
            key = "start" if x < 0.15 else "peak" if 0.45 < x < 0.7 else "end" if x > 0.85 else ""
            if key:
                by_pos[key].append(near.velocity - r[3])
    assert np.mean(by_pos["peak"]) > np.mean(by_pos["start"]) + 2
    assert np.mean(by_pos["peak"]) > np.mean(by_pos["end"]) + 2


def test_pedal_lifts_at_each_change_of_bass_and_is_up_after_each_phrase() -> None:
    score = composer.compose(SPEC)
    _, _, controls = _play(score, "piano")
    pedal = [c for c in controls if c.controller == 64]
    downs = [c for c in pedal if c.value > 0]
    ups = [c for c in pedal if c.value == 0]
    assert len(downs) >= 8 and len(ups) > len(downs)
    for d in downs:  # every press follows a lift by 50-90 ms
        assert any(0.04 < d.time - u.time < 0.09 for u in ups)


def test_violin_slurs_inside_a_phrase_and_vibrato_comes_late_on_long_notes() -> None:
    score = composer.compose(SPEC)
    _, notes, controls = _play(score, "violin")
    ordered = sorted(notes, key=lambda n: n.start)
    overlaps = [a.start + a.duration - b.start for a, b in itertools.pairwise(ordered)
                if b.start - a.start < 3.0]  # fmt: skip
    assert sum(o > 0 for o in overlaps) > len(overlaps) / 2
    vib = [c for c in controls if c.controller == 1 and c.value > 0]
    assert vib
    for c in vib:
        start = max(n.start for n in ordered if n.start <= c.time)
        assert c.time - start >= 0.3


def test_the_vocal_register_is_softened_while_the_singer_sings() -> None:
    score = composer.compose(SPEC)
    _, plain, _ = _play(score, "piano")
    room = performance.Settings(vocal_spans=((0.0, 999.0),))
    _, roomy, _ = _play(score, "piano", room)
    pairs = list(zip(sorted(plain, key=lambda n: (n.start, n.pitch)),
                     sorted(roomy, key=lambda n: (n.start, n.pitch)), strict=True))  # fmt: skip
    inside = [a.velocity - b.velocity for a, b in pairs if 57 <= a.pitch <= 76]
    outside = [a.velocity - b.velocity for a, b in pairs if not 57 <= a.pitch <= 76]
    assert np.mean(inside) > 4 and max(outside) == 0


def test_a_phrased_composition_keeps_its_setup_and_written_score() -> None:
    score = composer.compose(SPEC)
    before = [list(r) for r in next(p for p in score["parts"] if p["slug"] == "piano")["score"]]
    compose_job.apply_performance(score)
    piano = next(p for p in score["parts"] if p["slug"] == "piano")
    assert piano["score"] == before
    assert {c.controller for c in piano["controls"] if c.time <= 0.0} >= {7, 10, 91}
    assert any("performance layer" in d for d in score["decisions"])
