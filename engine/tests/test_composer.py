"""Structured composition (ADR-0026): the brief reader, the composer and its routes.

Nothing here needs FluidSynth; the real render is in `test_composition_models.py`.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from xsample.generation import brief, composer, post

RATE = 48000
BRIEF = (
    "Create a 3-minute emotional R&B instrumental with realistic piano, expressive violin, "
    "warm bass, and subtle drums. Make it cinematic, with a gentle introduction, emotional "
    "development, and natural ending."
)
BAND = ("piano", "violin", "bass", "drums")


def spec(**changes: Any) -> composer.Spec:
    values: dict[str, Any] = {
        "title": "Test", "style": "ballad", "bpm": 76.0, "tonic": 2, "mode": "minor",
        "duration_s": 180.0, "instruments": BAND, "seed": 7,
    }  # fmt: skip
    return composer.Spec(**{**values, **changes})


def test_the_brief_is_read_and_what_was_assumed_is_said() -> None:
    found = brief.interpret(BRIEF)
    assert found["genre"] == "R&B / cinematic" and found["style"] == "ballad"
    assert found["duration_s"] == 180.0
    assert found["instruments"] == ["piano", "violin", "bass", "drums"]
    assert "emotional" in found["mood"] and found["mode"] == "minor"
    assert found["recommended_engine"] == "composer" and not found["vocals"]
    assert any(a.startswith("tempo") for a in found["assumed"])
    assert any(a.startswith("key") for a in found["assumed"])


@pytest.mark.parametrize(
    "text,expected",
    [
        ("a 45 second jazz trio at 132 bpm in F minor", {"duration_s": 45.0, "bpm": 132.0,
                                                           "key": "F minor", "style": "jazz"}),
        ("two and a half minutes of happy acoustic pop with guitar, no drums",
         {"duration_s": 150.0, "style": "pop", "mode": "major", "instruments": ["guitar"]}),
        ("1:30 ambient piece in Bb major for piano and strings",
         {"duration_s": 90.0, "key": "Bb major", "instruments": ["piano", "strings"]}),
        ("a soul song with a female singer and saxophone",
         {"vocals": True, "recommended_engine": "acestep"}),
        ("slow blues with trumpet, instrumental",
         {"recommended_engine": "acestep", "unsupported_instruments": ["trumpet"]}),
        ("something nice in a gentle way", {"style": "ballad", "duration_s": 120.0}),
    ],
)  # fmt: skip
def test_descriptions_are_read(text: str, expected: dict[str, Any]) -> None:
    found = brief.interpret(text)
    assert {k: found[k] for k in expected} == expected


def test_the_same_seed_writes_the_same_piece_and_another_seed_another() -> None:
    def notes(score: dict[str, Any]) -> list[Any]:
        return [(p["slug"], n) for p in score["parts"] for n in p["notes"]]

    first = composer.compose(spec())
    assert notes(first) == notes(composer.compose(spec()))
    other = composer.compose(spec(seed=8))
    melody = lambda s: [n.pitch for n in s["parts"][0]["notes"]]  # noqa: E731
    assert melody(first) != melody(other)


def test_the_three_minute_form_is_the_first_release_form_and_every_part_plays() -> None:
    score = composer.compose(spec(duration_s=173.0))
    roles = [s["role"] for s in score["sections"]]
    assert roles == ["intro", "theme", "counter", "development", "build", "peak", "resolution",
                     "outro", "final"]  # fmt: skip
    assert score["bars"] == 53 and abs(score["total_s"] - 173.0) < 3.0
    assert score["key"] == "D minor" and score["roles"] == {
        "chords": "piano", "theme": "piano", "second": "violin"}  # fmt: skip
    counts = {p["slug"]: len(p["notes"]) for p in score["parts"]}
    assert all(counts[i] > 50 for i in BAND), counts
    # Sections follow each other without gaps and the last three bars slow down.
    for a, b in zip(score["sections"], score["sections"][1:], strict=False):
        assert a["end_s"] == b["start_s"]
    bars = score["bar_starts_s"]
    assert bars[-1] - bars[-2] > 1.2 * (bars[1] - bars[0])


@pytest.mark.parametrize("seconds", [10, 20, 30, 60, 120, 180, 300, 600])
@pytest.mark.parametrize("style", composer.STYLES)
def test_every_length_and_style_is_written_inside_its_duration(seconds: int, style: str) -> None:
    score = composer.compose(spec(duration_s=float(seconds), style=style, bpm=90.0))
    total = score["total_s"]
    assert abs(total - seconds) <= max(6.0, 0.08 * seconds), total
    assert score["sections"][-1]["role"] == "final"
    played = [p for p in score["parts"] if p["notes"]]
    assert played, "nothing plays"
    for part in played:
        assert min(n.start for n in part["notes"]) >= 0.0
        assert max(n.start + n.duration for n in part["notes"]) <= total, part["slug"]
        assert all(1 <= n.velocity <= 127 and 0 <= n.pitch <= 127 for n in part["notes"])
    # Something sounds in every section: no instrument-free stretch inside the piece.
    for section in score["sections"]:
        assert any(
            section["start_s"] - 0.1 <= n.start < section["end_s"]
            for part in played for n in part["notes"]
        ), section["name"]  # fmt: skip


@pytest.mark.parametrize("tonic,mode", [(2, "minor"), (0, "major"), (10, "major"), (6, "minor")])
def test_melodies_stay_in_the_key(tonic: int, mode: str) -> None:
    made = composer.Composer(spec(tonic=tonic, mode=mode, instruments=("piano", "violin")))
    scale = {(tonic + s) % 12 for s in composer.SCALES[mode]}
    allowed = scale | {(tonic + 11) % 12}  # the dominant's leading note in minor
    for line in (made.line_theme, made.line_counter, made.line_development, made.line_peak,
                 made.line_bridge, made.line_outro):  # fmt: skip
        assert line and all(p % 12 in allowed for _, _, _, p in line)
        steps = [abs(b[3] - a[3]) for a, b in itertools.pairwise(line)]
        assert max(steps) <= 12 and sum(s <= 4 for s in steps) >= 0.6 * len(steps)
    # The theme ends on the dominant so that it leads on.
    assert made.line_theme[-1][3] % 12 in composer.melody_tones(tonic, (7, "7"))


@pytest.mark.parametrize("instruments", [
    ("violin",), ("guitar", "bass"), ("strings", "flute"), ("synth", "drums"),
    ("piano", "guitar", "cello", "strings", "synth", "flute", "violin", "bass", "drums"),
])  # fmt: skip
def test_any_choice_of_instruments_gets_parts(instruments: tuple[str, ...]) -> None:
    score = composer.compose(spec(instruments=instruments, duration_s=120.0))
    silent = [p["slug"] for p in score["parts"] if not p["notes"]]
    assert silent == [], silent


def test_bad_requests_are_refused() -> None:
    doubled = spec(instruments=("piano", "piano"))
    for bad in (spec(instruments=()), spec(instruments=("kazoo",)), spec(bpm=20.0),
                spec(duration_s=5.0), spec(style="polka"), doubled):  # fmt: skip
        with pytest.raises(composer.CompositionError):
            composer.compose(bad)


# --- routes -------------------------------------------------------------------------------------


def test_composition_routes_require_token(client: TestClient) -> None:
    for path in ("/api/generation/brief", "/api/project/compositions"):
        assert client.post(path, json={}).status_code == 401


def test_the_brief_route_plans_the_form_and_nothing_is_claimed_without_the_runtime(
    client: TestClient, auth: dict[str, str]
) -> None:
    r = client.post("/api/generation/brief", headers=auth, json={"text": BRIEF})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["key"].endswith("minor") and body["recommended_engine"] == "composer"
    assert body["sections"][0].startswith("Introduction") and len(body["sections"]) >= 8
    assert abs(body["planned_duration_s"] - 180.0) < 10.0

    caps = client.get("/api/generation/capabilities", headers=auth).json()
    composition = next(c for c in caps["capabilities"] if c["id"] == "composition")
    assert not composition["available"] and composition["reason"]
    assert {i["id"] for i in caps["composer_instruments"]} == set(composer.INSTRUMENTS)
    r = client.post("/api/projects", headers=auth, json={"name": "Comp", "sample_rate": RATE})
    assert r.status_code == 200
    r = client.post("/api/project/compositions", headers=auth, json={"description": BRIEF})
    assert r.status_code == 409 and "not installed" in r.json()["detail"]


def fake_composition(root: Path, run_id: str, parts: list[tuple[str, str, float]]) -> None:
    folder = root / "generated" / run_id
    (folder / "stems").mkdir(parents=True)
    listed = []
    for slug, name, hz in parts:
        file = folder / "stems" / f"{slug}.wav"
        write_wav(file, sine_array(2.0, RATE, (hz,), amp=0.2), RATE, "PCM_24")
        listed.append({"slug": slug, "name": name, "file": f"stems/{slug}.wav", "notes": 10,
                       "gain_db": -3.0, "pan": 64, "reverb_send": 40, "highpass_hz": 30,
                       "measurements": post.measure(file)})  # fmt: skip
    write_wav(folder / "take.wav", sine_array(2.0, RATE, (330.0,), amp=0.3), RATE, "PCM_24")
    meta = {
        "id": run_id, "task": "composition", "engine": "composer", "title": "Test piece",
        "prompt": "a test", "lyrics": "", "instrument": None, "vocal_kind": None, "fidelity": 1.0,
        "seed": 3, "source_id": None, "reference_source_id": None, "device": "cpu",
        "created_at": "2026-11-15T10:00:00+00:00", "notes": [],
        "model": {"name": "X-Sample Structured Composition + FluidSynth", "kind": "rule-based",
                  "license": "LGPL-2.1"},
        "composition": {"bpm": 76.0, "key": "D minor", "meter": "4/4", "style": "ballad",
                        "bars": 5, "sections": []},
        "parts": listed, "measurements": post.measure(folder / "take.wav"),
        "timings": {"wall_s": 1.0, "audio_s": 2.0}, "file": "take.wav",
    }  # fmt: skip
    (folder / "take.json").write_text(json.dumps(meta), "utf-8")


def test_accepting_a_composition_adds_one_track_per_instrument_in_order(
    client: TestClient, auth: dict[str, str]
) -> None:
    r = client.post("/api/projects", headers=auth, json={"name": "Comp", "sample_rate": RATE})
    root = Path(r.json()["path"])
    run_id = "c" * 32
    parts = [("piano", "Piano", 440.0), ("violin", "Violin", 660.0), ("bass", "Bass", 110.0)]
    fake_composition(root, run_id, parts)
    r = client.post(f"/api/project/generations/{run_id}/accept", headers=auth, json={})
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    # The other parts follow one after the other.
    view: dict[str, Any] = {}
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        view = client.get("/api/project", headers=auth).json()
        if len(view["tracks"]) == 3:
            break
        time.sleep(0.1)
    assert [t["name"] for t in view["tracks"]] == ["Piano", "Violin", "Bass"]
    by_track = {c["track_id"]: c for c in view["clips"]}
    sources = {s["id"]: s for s in view["sources"]}
    for track, (slug, _name, _hz) in zip(view["tracks"], parts, strict=True):
        clip = by_track[track["id"]]
        assert clip["timeline_start"] == 0 and clip["duration"] == 2 * RATE
        described = sources[clip["source_id"]]["generation"]
        assert described["id"] == run_id and described["part"] == slug
        assert described["composition"]["key"] == "D minor"
        assert sources[clip["source_id"]]["origin"] == "generated"
    assert not list((root / "cache" / "incoming").glob("*.wav"))
    # A file outside the take is never imported.
    meta_file = root / "generated" / run_id / "take.json"
    meta = json.loads(meta_file.read_text("utf-8"))
    meta["parts"][0]["file"] = "../../project.json"
    meta_file.write_text(json.dumps(meta), "utf-8")
    r = client.post(f"/api/project/generations/{run_id}/accept", headers=auth, json={})
    assert r.status_code in (400, 404, 409, 422), r.text
