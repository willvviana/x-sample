"""Vocals over a Structured Composition (ADR-0029) without the model: lyrics placed on the
piece's sections, the request ACE-Step sings from, the gate, the measurements, the lyrics edit
and the assistant's lyric and singing actions. Real singing: `pytest -m generation -k vocal`."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_stems import project, service  # noqa: F401  (fixtures)
from xsample.assistant import planner, tools
from xsample.audio import reference
from xsample.generation import composer, vocals

RATE = 48000


@pytest.fixture
def piece() -> dict:  # type: ignore[type-arg]
    spec = composer.Spec(title="Song", style="pop", bpm=128, tonic=9, mode="minor",
                         duration_s=50, instruments=("piano", "bass", "drums"), seed=3)  # fmt: skip
    return composer.compose(spec)


def test_lyrics_are_placed_by_section_name_or_song_part(piece: dict) -> None:  # type: ignore[type-arg]
    names = [s["name"] for s in piece["sections"]]
    assert names == ["Introduction", "Main theme", "Climax", "Ending", "Final chord"]
    assert vocals.template(piece["sections"]) == "[Main theme]\n\n[Climax]"
    placed = vocals.place("[Chorus]\nHold on, hold on\n[Verse]\nMorning light", piece["sections"])
    by = {p.name: p.lines for p in placed}
    assert by["Climax"] == ["Hold on, hold on"] and by["Main theme"] == ["Morning light"]
    # Untagged lines go to the first section that can be sung.
    assert vocals.place("Just one line", piece["sections"])[1].lines == ["Just one line"]
    ace = vocals.ace_lyrics(placed)
    assert ace.splitlines()[0] == "[Intro]" and "[Verse]\nMorning light" in ace
    assert "[Chorus]\nHold on, hold on" in ace and ace.rstrip().endswith("[Outro]")
    assert (
        vocals.stored_lyrics(placed) == "[Main theme]\nMorning light\n\n[Climax]\nHold on, hold on"
    )
    main, climax = piece["sections"][1], piece["sections"][2]
    assert vocals.sung_ranges(placed) == [(main["start_s"] - 0.4, climax["end_s"])]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("[Introduction]\nla la", "instrumental"),
        ("[Drop]\nla la", "not a section"),
        ("<b>bold</b>", "cannot be sung"),
        ("[Main theme]\n" + "word " * 80, "longer than"),
        ("[Main theme]\n" + "\n".join(["one two three four five six"] * 12), "will not fit"),
        ("   \n", "no lyrics"),
    ],
)
def test_lyrics_that_cannot_be_sung_are_refused_with_the_reason(
    piece: dict,  # type: ignore[type-arg]
    text: str,
    why: str,
) -> None:
    with pytest.raises(vocals.LyricsError, match=why):
        vocals.place(text, piece["sections"])


def test_the_gate_silences_outside_the_sung_sections_with_fades() -> None:
    audio = np.ones((2, 10 * RATE), np.float32)
    out = vocals.gate(audio, RATE, [(2.0, 4.0)], fade_s=0.25, tail_s=1.0)
    assert out[:, : 2 * RATE].max() == 0.0 and out[:, int(5.25 * RATE) :].max() == 0.0
    assert out[0, int(3 * RATE)] == 1.0 and 0 < out[0, int(2.1 * RATE)] < 1
    assert 0 < out[0, int(5.1 * RATE)] < 1  # the release after the tail


def test_gate_and_level_sets_the_voice_against_the_band(tmp_path: Path) -> None:
    t = np.arange(10 * RATE) / RATE
    band = (0.1 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
    voice = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(tmp_path / "band.wav", np.stack([band, band], 1), RATE)
    sf.write(tmp_path / "voice.wav", np.stack([voice, voice], 1), RATE)
    out = vocals.gate_and_level(tmp_path / "voice.wav", tmp_path / "band.wav",
                                tmp_path / "out.wav", [(2.0, 6.0)], -1.0)  # fmt: skip
    got, _ = sf.read(out, dtype="float32", always_2d=True)
    # Set by loudness (K-weighted, where it sings), not by RMS: a 110 Hz band weighs less.
    balance = reference.vocal_balance(out, tmp_path / "band.wav")
    assert balance["lead_minus_band_while_singing_lu"]["median"] == pytest.approx(-1.0, abs=0.3)
    assert np.abs(got[: int(1.5 * RATE)]).max() == 0.0


def test_pitch_measurements_on_a_known_melody(piece: dict) -> None:  # type: ignore[type-arg]
    # A sung-like line: A minor scale notes held 0.4 s each, sung only in the Main theme.
    placed = vocals.place("[Main theme]\nla la la", piece["sections"])
    main = piece["sections"][1]
    notes = [57, 59, 60, 62, 64, 65, 67, 69]
    audio = np.zeros(int(piece["total_s"] * RATE), np.float32)
    start, step = int(main["start_s"] * RATE), int(0.4 * RATE)
    k = 0
    while start + step <= int(main["end_s"] * RATE):
        f = 440 * 2 ** ((notes[k % len(notes)] - 69) / 12)
        tt = np.arange(step) / RATE
        audio[start : start + step] = 0.3 * np.sin(2 * np.pi * f * tt)
        start, k = start + step, k + 1
    m = vocals.measure(np.stack([audio, audio]), RATE, 9, "minor", placed)
    assert m["in_key_fraction"] > 0.95 and m["median_abs_cents_from_semitone"] < 3
    assert m["held_note_fraction"] > 0.6
    rows = {r["section"]: r["voiced_fraction"] for r in m["sections"]}
    assert rows["Main theme"] > 0.9 and rows["Climax"] == 0.0


def test_one_section_of_the_stored_lyrics_is_replaced() -> None:
    text = "[Main theme]\nold line\n\n[Climax]\nkeep me"
    out = vocals.set_section(text, "Main theme", ["new line", "  second   line "])
    assert vocals.blocks(out) == [
        ("Climax", ["keep me"]),
        ("Main theme", ["new line", "second line"]),
    ]
    with pytest.raises(vocals.LyricsError):
        vocals.set_section(text, "Main theme", ["[Chorus]"])


def _ctx(piece: dict, part_source: str) -> planner.Context:  # type: ignore[type-arg]
    sections = [{"index": i, "name": s["name"], "start_s": s["start_s"], "end_s": s["end_s"],
                 "role": s["role"], "sung": s["role"] in vocals.SINGABLE}
                for i, s in enumerate(piece["sections"])]  # fmt: skip
    comp = planner.Composition(composition_id="c" * 32, title="Song", key="A minor", bpm=128,
                               sections=sections, parts=[{"source_id": part_source,
                               "slug": "piano", "name": "Piano", "track_ids": []}],
                               available=["violin"])  # fmt: skip
    return planner.Context(compositions=[comp])


def test_the_assistant_writes_a_chorus_sings_it_and_edits_the_new_vocal(
    linked: Linked,
    piece: dict,  # type: ignore[type-arg]
) -> None:
    svc, _parent, _placed = linked
    source = svc.view_required().sources[0].id
    ctx = _ctx(piece, source)
    actions = [
        {"action": "write_lyrics", "section": "Chorus",
         "lines": ["Hold on, hold on", "The night is almost gone"]},
        {"action": "sing", "part": "lead", "voice": "female"},
        {"action": "sing", "part": "harmonies", "voice": "female"},
        {"action": "change_gain", "track": "Lead vocal", "by_db": -2},
        {"action": "export", "format": "mp3", "master": False},
    ]  # fmt: skip
    plan = svc.read(lambda _r, p: planner.resolve(p, {"reply": "", "actions": actions}, ctx, "t"))
    assert plan.problems == [], plan.problems
    kinds = [s.kind for s in plan.steps]
    assert kinds == ["edit", "sing", "sing", "edit", "export"]
    lyric, lead, harmonies, gain, _export = plan.steps
    assert lyric.edit is not None and lyric.edit.params["section"] == "Climax"
    assert lead.accept and lead.creates == "Lead vocal"  # harmonies and the gain depend on it
    assert not harmonies.accept and harmonies.request == {
        "source_id": source, "vocal_kind": "harmony", "voice": "female",
        "harmony": "above"}  # fmt: skip
    assert gain.deferred == actions[3]
    # The lyrics edit is an ordinary, undoable edit.
    report = tools.execute(svc, [lyric.edit])
    assert report.status == "done"
    assert svc.view_required().lyrics == "[Climax]\nHold on, hold on\nThe night is almost gone"
    svc.undo()
    assert svc.view_required().lyrics == ""


def test_singing_without_lyrics_or_harmonies_without_a_lead_are_refused(
    linked: Linked,
    piece: dict,  # type: ignore[type-arg]
) -> None:
    svc, _parent, _placed = linked
    ctx = _ctx(piece, svc.view_required().sources[0].id)
    for actions, why in (
        ([{"action": "sing", "part": "lead", "voice": "any"}], "no lyrics"),
        ([{"action": "write_lyrics", "section": "Verse", "lines": ["la"]},
          {"action": "sing", "part": "harmonies", "voice": "any"}], "lead first"),
    ):  # fmt: skip
        plan = svc.read(lambda _r, p, a=actions: planner.resolve(
            p, {"reply": "", "actions": a}, ctx, "t"))  # fmt: skip
        assert any(why in x for x in plan.problems), plan.problems


def test_a_take_is_sung_again_when_a_lyric_section_is_unsung_or_the_register_is_off() -> None:
    def m(sung: float, midi: int | None) -> dict[str, object]:
        out: dict[str, object] = {"sections": [{"lines": 4, "voiced_fraction": 0.8},
                                               {"lines": 4, "voiced_fraction": sung},
                                               {"lines": 0, "voiced_fraction": 0.0}]}  # fmt: skip
        if midi is not None:
            out.update(median_midi=midi, median_note=f"midi {midi}")
        return out

    assert vocals.retry_reason(m(0.7, 65), "female") is None
    assert "unsung" in str(vocals.retry_reason(m(0.05, 65), "female"))
    assert "outside its usual range" in str(vocals.retry_reason(m(0.7, 57), "female"))  # A3
    assert "outside its usual range" in str(vocals.retry_reason(m(0.7, 70), "male"))
    assert vocals.retry_reason(m(0.7, 57), "any") is None
    assert vocals.retry_reason(m(0.7, None), "female") is None  # nothing voiced to measure
