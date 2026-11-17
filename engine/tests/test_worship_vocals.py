"""Phase 4B without models: the song form, the harmony written from the lead, the worship
songwriting direction and the assistant's vocal options."""

# ruff: noqa: F811  (fixtures imported from other test modules are used as arguments)

from __future__ import annotations

import numpy as np
import pytest

from tests.test_linked_editing import Linked, linked  # noqa: F401  (fixture)
from tests.test_stems import project, service  # noqa: F401  (fixtures)
from tests.test_vocals import _ctx, piece  # noqa: F401  (fixture)
from xsample.assistant import planner
from xsample.generation import composer, harmony, songwriting, vocals

RATE = 48000


def test_the_song_form_gives_a_slow_short_piece_a_verse_and_a_chorus() -> None:
    for bpm, seconds in ((72, 50), (76, 45), (76, 60), (82, 55)):
        spec = composer.Spec(title="S", style="ballad", bpm=bpm, tonic=2, mode="minor",
                             duration_s=seconds, instruments=("piano", "violin", "bass", "drums"),
                             seed=1, form="song")  # fmt: skip
        made = composer.Composer(spec)
        roles = [s.role for s in made.sections]
        assert roles == ["intro", "theme", "peak", "outro"], roles
        assert abs(made.end - seconds) < 8, (bpm, seconds, made.end)
    auto = composer.Composer(composer.Spec(title="S", style="ballad", bpm=76, tonic=2,
                                           mode="minor", duration_s=60,
                                           instruments=("piano",), seed=1))  # fmt: skip
    assert "peak" not in [s.role for s in auto.sections]  # why the song form exists
    with pytest.raises(composer.CompositionError):
        composer.Spec(title="S", style="ballad", bpm=76, tonic=2, mode="minor", duration_s=60,
                      instruments=("piano",), seed=1, form="sonata").check()  # fmt: skip


def test_the_harmony_interval_is_a_diatonic_third_never_a_unison() -> None:
    # D minor: over D the third above is F (3), over F it is A (4), over A it is C (3).
    assert harmony.target_interval(62, 2, "minor") == 3
    assert harmony.target_interval(65, 2, "minor") == 4
    assert harmony.target_interval(69, 2, "minor") == 3
    assert harmony.target_interval(62, 2, "minor", above=False) == -4  # B flat below D
    for midi in range(55, 80):
        assert harmony.target_interval(midi + 0.2, 2, "minor") in (3, 4, 5)


def _voice(notes: list[int], seconds: float) -> np.ndarray:
    """A voice-like tone: harmonics with a formant-ish rolloff, 5.5 Hz vibrato, held notes."""
    out = []
    for n in notes:
        t = np.arange(int(seconds * RATE)) / RATE
        f = 440 * 2 ** ((n - 69) / 12) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(f) / RATE
        tone = sum(np.sin(k * phase) / k**1.2 for k in range(1, 12))
        env = np.minimum(1, np.minimum(t, t[-1] - t) / 0.05)
        out.append(0.1 * tone * env)
    return np.concatenate(out).astype(np.float32)


def test_the_harmony_follows_the_lead_a_third_above_in_the_asked_sections_only() -> None:
    lead = _voice([62, 65, 69, 67], 0.8)  # D F A G, D minor
    lead = np.concatenate([np.zeros(RATE, np.float32), lead, np.zeros(RATE, np.float32)])
    stereo = np.stack([lead, lead])
    part, info = harmony.harmonize(stereo, RATE, 2, "minor", [(1.0, 4.2)])
    assert part.shape == stereo.shape
    f_lead = vocals.yin(vocals.resample(lead, RATE, 16000), 16000)
    f_part = vocals.yin(vocals.resample(part[0], RATE, 16000), 16000)
    both = (f_lead > 0) & (f_part > 0)
    steps = np.round(12 * np.log2(f_part[both] / f_lead[both]))
    assert both.sum() > 150
    assert np.mean(np.isin(steps, (3, 4))) > 0.85, np.unique(steps, return_counts=True)
    assert np.mean(steps == 0) < 0.02  # not a double of the lead
    assert set(info["intervals_semitones"]) <= {"2", "3", "4", "5"}
    # Quieter than the lead, and silent outside the section it was asked for.
    assert np.sqrt(np.mean(part[0] ** 2)) < 0.5 * np.sqrt(np.mean(lead**2))
    assert np.abs(part[0, : int(0.5 * RATE)]).max() == 0.0


def test_scripture_wording_is_marked_and_original_lines_are_not() -> None:
    lyrics = "[Verse]\nThe Lord is my shepherd, I shall not want\nMorning finds me by quiet water"
    check = songwriting.scripture_check(lyrics)
    assert check["label"] == "contains Scripture quotations (marked)"
    assert [q["line"] for q in check["quoted_lines"]] == [
        "The Lord is my shepherd, I shall not want"
    ]
    assert check["quoted_lines"][0]["quotes"] == ["Psalm 23:1"]
    assert songwriting.scripture_check("Morning finds me by quiet water")["label"] == (
        "original lyrics"
    )


def test_the_worship_direction_describes_an_original_song_inspired_by_the_psalm() -> None:
    text = songwriting.lyric_prompt(style="christian_rnb", passage="Psalm 23", mood="peaceful",
                                    vocal_style="natural, expressive")  # fmt: skip
    assert "original christian r&b song inspired by Psalm 23" in text
    assert "God's guidance and care" in text and "Do not quote a Bible translation" in text
    with pytest.raises(ValueError):
        songwriting.lyric_prompt(style="metal")


def test_the_assistant_sings_softer_and_writes_a_chorus_harmony(
    linked: Linked,
    piece: dict,  # type: ignore[type-arg]
) -> None:
    svc, _parent, _placed = linked
    source = svc.view_required().sources[0].id
    ctx = _ctx(piece, source)
    actions = [
        {"action": "write_lyrics", "section": "Chorus", "lines": ["You lead me home"]},
        {"action": "sing", "part": "lead", "voice": "female", "delivery": "soft"},
        {"action": "sing", "part": "harmonies", "voice": "female", "sections": ["Chorus"]},
    ]
    plan = svc.read(lambda _r, p: planner.resolve(p, {"reply": "", "actions": actions}, ctx, "t"))
    assert plan.problems == [], plan.problems
    _lyrics, lead, harm = plan.steps
    assert lead.request is not None and "soft" in lead.request["prompt"]
    assert harm.request == {"source_id": source, "vocal_kind": "harmony", "voice": "female",
                            "harmony": "above", "sections": ["Climax"]}  # fmt: skip
    assert harm.creates == "Harmony"
    # One section of the lead alone cannot be sung again: refused with the reason.
    one = [{"action": "sing", "part": "lead", "voice": "any", "sections": ["Verse"]}]
    plan = svc.read(lambda _r, p: planner.resolve(p, {"reply": "", "actions": one}, ctx, "t"))
    assert any("not supported" in x for x in plan.problems), plan.problems


def test_the_gate_opens_at_the_start_of_a_pickup_and_closes_after_the_held_last_word() -> None:
    # Voice from 3.0 s to 9.0 s, a rest, then nothing. The lyric section is 4.0-7.0 s: the
    # plain gate (open 0.4 s before, close 1.5 s after) would cut the phrase at both ends.
    t = np.arange(12 * RATE) / RATE
    voice = (0.2 * np.sin(2 * np.pi * 330 * t) * ((t >= 3.0) & (t < 9.0))).astype(np.float32)
    stereo = np.stack([voice, voice])
    edges, rows = vocals.phrase_ranges(stereo, RATE, [(3.6, 7.0)])
    (start, end), row = edges[0], rows[0]
    assert 2.9 <= start <= 3.0 and 9.0 <= end <= 9.2, edges
    assert row["start_in_phrase"] is False and row["end_in_phrase"] is False
    # A phrase that never rests within reach keeps the plain edge and is reported.
    long_voice = np.stack([0.2 * np.sin(2 * np.pi * 330 * t).astype(np.float32)] * 2)
    _edges, rows = vocals.phrase_ranges(long_voice, RATE, [(6.0, 7.0)])
    assert rows[0]["start_in_phrase"] is True


def test_a_take_that_sings_through_the_introduction_is_sung_again() -> None:
    rows = [{"lines": 0, "voiced_fraction": 0.8}, {"lines": 4, "voiced_fraction": 0.8},
            {"lines": 0, "voiced_fraction": 0.5}]  # fmt: skip
    assert "introduction" in str(vocals.retry_reason({"sections": rows}, "female"))
    rows[0]["voiced_fraction"] = 0.02  # singing on in the ending alone is gated, not retried
    assert vocals.retry_reason({"sections": rows}, "female") is None
