"""Generation (ADR-0025): arranger, take handling, fidelity mapping, routes and intents.

These tests need no model: they cover everything around inference. Real inference with the
installed runtimes is in `test_generation_models.py` (`pytest -m generation`).
"""

from __future__ import annotations

import itertools
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from xsample.assistant import intent
from xsample.audio.errors import AudioError
from xsample.generation import acestep, arranger, midi, post, runtime
from xsample.generation import job as generation_job
from xsample.jobs.kinds import GENERATION_RAM_LIMIT, KINDS
from xsample.project import store
from xsample.project.model import FORMAT_VERSION

RATE = 48000


def context(seconds: float = 32.0, bpm: float = 120.0, **overrides: Any) -> dict[str, Any]:
    step = 60.0 / bpm
    beats = [int(RATE * (0.5 + i * step)) for i in range(int((seconds - 0.5) / step))]
    chords = [(9, "min"), (5, "maj"), (0, "maj"), (7, "maj")]
    bar = 4 * step
    ctx: dict[str, Any] = {
        "sample_rate": RATE,
        "frames": int(seconds * RATE),
        "bpm": bpm,
        "meter": 4,
        "beats": beats,
        "downbeats": beats[::4],
        "chords": [
            {
                "start": int(RATE * (0.5 + i * bar)),
                "end": int(RATE * (0.5 + (i + 1) * bar)),
                "root": chords[i % 4][0],
                "quality": chords[i % 4][1],
            }
            for i in range(int((seconds - 0.5) / bar) + 1)
        ],
        "key_tonic": 9,
        "key_mode": "minor",
    }
    ctx.update(overrides)
    return ctx


# --- MIDI and arranger ------------------------------------------------------------------------


def test_midi_file_places_notes_in_seconds(tmp_path: Path) -> None:
    path = tmp_path / "part.mid"
    midi.write_midi(path, [midi.Note(1.0, 0.5, 60, 100), midi.Note(2.0, 0.25, 64, 90)], {0: 40})
    data = path.read_bytes()
    assert data[:4] == b"MThd"
    assert struct.unpack(">IHHH", data[4:14]) == (6, 0, 1, 480)
    track = data[22:]
    assert b"\xc0\x28" in track  # program 40 on channel 0
    # First note-on: delta 960 ticks (1 s at 120 bpm, 480 PPQ) = varlen 0x87 0x40.
    assert b"\x87\x40\x90\x3c\x64" in track
    assert track.endswith(b"\x00\xff\x2f\x00")


@pytest.mark.parametrize("instrument", sorted(arranger.INSTRUMENTS))
def test_every_instrument_writes_a_part_inside_the_recording(instrument: str) -> None:
    ctx = context()
    part = arranger.arrange(ctx, instrument, 0.7, seed=3)
    duration = ctx["frames"] / RATE
    assert part.notes
    assert all(n.start >= 0 and n.start + n.duration <= duration + 1e-6 for n in part.notes)
    assert all(1 <= n.velocity <= 127 and 0 <= n.pitch <= 127 for n in part.notes)
    again = arranger.arrange(ctx, instrument, 0.7, seed=3)
    assert again.notes == part.notes  # the same seed gives the same part
    assert part.info["chord_source"] == "detected chords"


@pytest.mark.parametrize("instrument", ["piano", "violin", "bass", "drums", "guitar"])
def test_lower_fidelity_writes_a_busier_part(instrument: str) -> None:
    counts = [
        arranger.arrange(context(), instrument, f, seed=1).info["note_count"]
        for f in (1.0, 0.7, 0.2)
    ]
    assert counts[0] < counts[1] < counts[2], counts


def test_the_part_follows_the_measured_beats_and_chords() -> None:
    ctx = context(bpm=96.0)
    beats = [b / RATE for b in ctx["beats"]]
    bass = arranger.arrange(ctx, "bass", 1.0, seed=0)
    for note in bass.notes:
        nearest = min(beats, key=lambda b: abs(b - note.start))
        assert abs(nearest - note.start) < 0.02  # on a beat, within the humanising jitter
        chord = next(
            c for c in ctx["chords"] if c["start"] / RATE <= note.start + 0.02 < c["end"] / RATE
        )
        assert note.pitch % 12 == chord["root"]  # sparse bass plays the chord roots
    drums = arranger.arrange(ctx, "drums", 0.7, seed=0)
    kicks = [n.start for n in drums.notes if n.pitch == 36]
    downs = [d / RATE for d in ctx["downbeats"]]
    assert all(any(abs(k - d) < 0.01 for k in kicks) for d in downs[:-1])


def test_melody_stays_in_the_key_and_range() -> None:
    ctx = context()
    part = arranger.arrange(ctx, "violin", 0.3, seed=5)
    scale = {(9 + i) % 12 for i in (0, 2, 3, 5, 7, 8, 10)}
    chord_tones = {0, 4, 7, 9, 5, 2, 11}
    assert all(62 <= n.pitch <= 88 for n in part.notes)
    assert all(n.pitch % 12 in scale | chord_tones for n in part.notes)
    ordered = sorted(part.notes, key=lambda n: n.start)
    assert all(b.start >= a.start + a.duration - 0.03 for a, b in itertools.pairwise(ordered))


def test_without_chords_the_key_gives_a_progression_and_without_both_it_refuses() -> None:
    part = arranger.arrange(context(chords=[]), "piano", 0.7, seed=1)
    assert "no chords were detected" in part.info["chord_source"]
    with pytest.raises(arranger.ArrangerError, match="no chords and no key"):
        arranger.arrange(context(chords=[], key_tonic=None, key_mode=None), "piano", 0.7, 1)


def test_without_a_beat_grid_the_part_says_what_it_assumed() -> None:
    part = arranger.arrange(context(beats=[], downbeats=[]) | {"bpm": 0}, "strings", 0.7, seed=1)
    assert any("steady 90 bpm" in n for n in part.info["notes"])


# --- fidelity ---------------------------------------------------------------------------------


def test_fidelity_mapping_is_monotonic_and_documented_ranges_hold() -> None:
    high = [generation_job.cover_settings(f) for f in (0.75, 0.8, 0.9, 1.0)]
    low = [generation_job.cover_settings(f) for f in (0.1, 0.3, 0.5, 0.74)]
    assert all(s["task_type"] == "cover-nofsq" for s in high)
    assert all(s["task_type"] == "cover" for s in low)
    for group in (high, low):
        strengths = [s["audio_cover_strength"] for s in group]
        assert strengths == sorted(strengths) and len(set(strengths)) == len(strengths)
    assert high[0]["audio_cover_strength"] == 0.55 and high[-1]["audio_cover_strength"] == 0.8
    assert low[0]["audio_cover_strength"] == 0.2 and low[-1]["audio_cover_strength"] == 1.0
    assert generation_job.stem_level_db(1.0) == -12.0
    assert generation_job.stem_level_db(0.1) == pytest.approx(-3.9)


# --- post-processing --------------------------------------------------------------------------


def test_finish_take_fits_length_and_level_and_measures(tmp_path: Path) -> None:
    raw = write_wav(tmp_path / "raw.wav", sine_array(3.0, RATE, (440.0,), amp=0.9), RATE, "FLOAT")
    out = tmp_path / "take.wav"
    longer = post.finish_take(raw, out, target_frames=4 * RATE, target_rms=0.05)
    assert longer["frames"] == 4 * RATE and longer["silent_seconds"] == 1
    data, _ = sf.read(out, dtype="float32", always_2d=True)
    assert float(np.sqrt(np.mean(data[: 3 * RATE] ** 2))) == pytest.approx(0.05, rel=0.02)
    shorter = post.finish_take(raw, out, target_frames=2 * RATE, target_peak=0.5, fade_out_s=0.5)
    assert shorter["frames"] == 2 * RATE and shorter["peak"] == pytest.approx(0.5, abs=0.01)
    data, _ = sf.read(out, dtype="float32", always_2d=True)
    assert abs(float(data[-1].max())) < 1e-3  # faded to silence at the cut
    assert sf.info(out).subtype == "PCM_24"


def test_silence_and_clipping_are_detected(tmp_path: Path) -> None:
    silent = write_wav(tmp_path / "s.wav", np.zeros((RATE, 1), np.float32), RATE, "FLOAT")
    with pytest.raises(AudioError, match="silence"):
        post.finish_take(silent, tmp_path / "o.wav", target_frames=None, target_peak=0.89)
    loud = write_wav(tmp_path / "l.wav", np.ones((RATE, 1), np.float32), RATE, "FLOAT")
    assert post.measure(loud)["clipped_samples"] == RATE


def test_similarity_separates_same_from_unrelated(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    t = np.arange(8 * RATE) / RATE
    env = (0.2 + 0.8 * (np.sin(2 * np.pi * 0.5 * t) > 0)).astype(np.float32)
    tone = (env * np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    noise = (rng.standard_normal(8 * RATE) * 0.1).astype(np.float32)
    a = write_wav(tmp_path / "a.wav", tone[:, None], RATE, "FLOAT")
    b = write_wav(tmp_path / "b.wav", noise[:, None], RATE, "FLOAT")
    same = post.similarity(a, a)
    other = post.similarity(a, b)
    assert same is not None and other is not None
    assert same["loudness_contour"] > 0.99 and same["harmony"] > 0.99
    assert other["loudness_contour"] < 0.5 and other["harmony"] < 0.5


def test_broken_language_model_output_is_recognised() -> None:
    # What ace-lm wrote on Vulkan with flash attention on the RX 5700 XT (2026-11-15).
    assert not acestep.looks_like_text("9000000000000000000 -1 - 1 -7 -7 -7 -7 -7 -7 -7 -7 -7 -7")
    assert not acestep.looks_like_text(
        "fi fi fi fi fi fi fi fi fi fi fi fi [ fi fi fi fi fi] 2021 2021"
    )
    assert not acestep.looks_like_text("")
    assert acestep.looks_like_text(
        "[Verse 1]\nRain on the window, thunder in the night\nYou held my hand and all was right"
    )


def test_model_files_are_checked_against_the_pin(tmp_path: Path) -> None:
    file = tmp_path / "model.gguf"
    file.write_bytes(b"weights")
    import hashlib

    good = (7, hashlib.sha256(b"weights").hexdigest())
    runtime.verify_file(file, good, lambda: None)
    assert (tmp_path / "model.gguf.verified.json").is_file()
    with pytest.raises(runtime.RuntimeMissing, match="wrong size"):
        runtime.verify_file(file, (8, good[1]), lambda: None)
    with pytest.raises(runtime.RuntimeMissing, match="checksum"):
        runtime.verify_file(file, (7, "0" * 64), lambda: None)
    # Same size, edited later: the remembered check (keyed by size and modification time) must
    # not pass it. The time is set explicitly; two writes can share one timestamp.
    file.write_bytes(b"WEIGHTS")
    later = file.stat().st_mtime_ns + 2_000_000_000
    os.utime(file, ns=(later, later))
    with pytest.raises(runtime.RuntimeMissing, match="checksum"):
        runtime.verify_file(file, good, lambda: None)


def test_generation_jobs_get_their_own_memory_limit() -> None:
    assert KINDS["generate_audio"].memory_limit_bytes == GENERATION_RAM_LIMIT
    assert KINDS["generate_audio"].public is False and KINDS["write_lyrics"].public is False
    assert KINDS["import_audio"].memory_limit_bytes is None


# --- intents ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Add piano.", {"task": "instrument", "instrument": "piano"}),
        ("Add a violin melody.", {"task": "instrument", "instrument": "violin"}),
        (
            "Add drums that follow the original tempo.",
            {"task": "instrument", "instrument": "drums"},
        ),
        (
            "Add a bassline matching the existing harmony.",
            {"task": "instrument", "instrument": "bass"},
        ),
        (
            "Add soft orchestral strings behind the original recording.",
            {"task": "instrument", "instrument": "strings"},
        ),
        (
            "Add a female singing voice performing these lyrics.",
            {"task": "vocals", "vocal_kind": "lead"},
        ),
        ("Add subtle background harmonies.", {"task": "vocals", "vocal_kind": "backing"}),
        ("Turn this recording into R&B.", {"task": "transform", "prompt": "R&B"}),
        ("Make this sample cinematic.", {"task": "transform", "prompt": "cinematic"}),
        (
            "Convert the arrangement into acoustic jazz.",
            {"task": "transform", "prompt": "acoustic jazz"},
        ),
        (
            "Keep the melody but change the accompaniment to orchestral.",
            {"task": "transform", "prompt": "orchestral"},
        ),
        (
            "Create a 30-second cinematic orchestral composition with piano, violin and soft "
            "percussion.",
            {"task": "music", "duration_s": 30.0},
        ),
        ("Generate a 2 minute ambient piece of music", {"task": "music", "duration_s": 120.0}),
    ],
)
def test_requests_become_generation_requests(text: str, expected: dict[str, Any]) -> None:
    result = intent.interpret(text)
    assert result.kind == "generation" and result.request is not None
    assert {k: result.request.get(k) for k in expected} == expected
    assert "no language model" in result.interpreter


def test_other_requests_are_sorted_honestly() -> None:
    assert intent.interpret("Generate romantic lyrics with natural rhymes.").kind == "lyrics"
    fid = intent.interpret("set fidelity to 85%")
    assert fid.kind == "fidelity" and fid.fidelity == 0.85
    combined = intent.interpret("add piano with the arranger at 60% fidelity")
    assert combined.request is not None and combined.request["engine"] == "arranger"
    assert combined.fidelity == 0.6
    for text in (
        "Replace the existing vocal performance.",
        "Keep the instrumental unchanged while modifying the lyrics.",
        "separate the vocals",
    ):
        refused = intent.interpret(text)
        assert refused.kind == "none" and refused.reason and "separation" in refused.reason
    for text in ("mute the drums", "make the piano track louder", "split here"):
        assert intent.interpret(text).reason == "not a generation request"


# --- API without any model installed --------------------------------------------------------------


def _project(client: TestClient, auth: dict[str, str]) -> dict[str, Any]:
    r = client.post("/api/projects", headers=auth, json={"name": "Gen", "sample_rate": RATE})
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def _import(client: TestClient, auth: dict[str, str], path: Path) -> str:
    r = client.post(
        "/api/project/import",
        headers=auth,
        params={"filename": path.name},
        content=path.read_bytes(),
    )
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    source_id: str = client.get("/api/project", headers=auth).json()["sources"][0]["id"]
    return source_id


@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/generation/capabilities", "GET"),
        ("/api/generation/estimate?task=music&seconds=30", "GET"),
        ("/api/project/generations", "GET"),
        ("/api/project/generations", "POST"),
        ("/api/project/generations/" + "0" * 32 + "/audio", "GET"),
        ("/api/project/generations/" + "0" * 32 + "/accept", "POST"),
        ("/api/project/generations/" + "0" * 32, "DELETE"),
        ("/api/generation/jobs/abc", "GET"),
        ("/api/generation/jobs/abc/cancel", "POST"),
        ("/api/generation/lyrics", "POST"),
        ("/api/generation/prosody", "POST"),
        ("/api/project/lyrics", "PUT"),
        ("/api/assistant/intent", "POST"),
    ],
)
def test_generation_routes_require_token(client: TestClient, path: str, method: str) -> None:
    assert client.request(method, path).status_code == 401
    wrong = {"Authorization": "Bearer wrong-token-000000000000"}
    assert client.request(method, path, headers=wrong).status_code == 401


def test_nothing_is_claimed_when_no_model_is_installed(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    caps = client.get("/api/generation/capabilities", headers=auth).json()
    by_id = {c["id"]: c for c in caps["capabilities"]}
    assert set(by_id) == {
        "composition",
        "music",
        "instrument",
        "vocals",
        "lyrics",
        "transform",
        "reference",
        "separation",
    }
    assert not any(c["available"] for c in caps["capabilities"])
    assert all(c["reason"] for c in caps["capabilities"])
    assert "cleared rights" in by_id["separation"]["reason"]
    assert not any(e["available"] for e in caps["engines"])

    _project(client, auth)
    source = _import(
        client, auth, write_wav(tmp_path / "t.wav", sine_array(2.0, RATE, (440.0,)), RATE)
    )
    for body in (
        {"task": "music", "prompt": "warm piano"},
        {"task": "instrument", "instrument": "piano", "source_id": source},
        {"task": "instrument", "engine": "arranger", "instrument": "piano", "source_id": source},
        {"task": "transform", "prompt": "jazz", "source_id": source},
    ):
        r = client.post("/api/project/generations", headers=auth, json=body)
        assert r.status_code == 409 and "not installed" in r.json()["detail"], r.text
    r = client.post("/api/generation/lyrics", headers=auth, json={"prompt": "love song"})
    assert r.status_code == 409
    assert client.get("/api/project/generations", headers=auth).json() == {"takes": [], "jobs": []}


def _fake_take(root: Path, run_id: str, source_id: str | None, seconds: float = 2.0) -> None:
    folder = root / "generated" / run_id
    folder.mkdir(parents=True)
    write_wav(folder / "take.wav", sine_array(seconds, RATE, (330.0,), amp=0.3), RATE, "PCM_24")
    meta = {
        "id": run_id,
        "task": "instrument",
        "engine": "arranger",
        "title": "Piano (arranger)",
        "prompt": "",
        "lyrics": "",
        "instrument": "piano",
        "vocal_kind": None,
        "fidelity": 0.8,
        "fidelity_mapping": "density 'moving'",
        "seed": 1,
        "source_id": source_id,
        "reference_source_id": None,
        "device": "cpu",
        "created_at": "2026-11-15T10:00:00+00:00",
        "notes": [],
        "model": {
            "name": "X-Sample arranger + FluidSynth",
            "kind": "rule-based",
            "license": "LGPL-2.1",
        },
        "measurements": post.measure(folder / "take.wav"),
        "timings": {"wall_s": 1.0, "audio_s": seconds},
        "file": "take.wav",
    }
    (folder / "take.json").write_text(json.dumps(meta), "utf-8")


def test_a_take_is_previewed_accepted_edited_and_survives_reopen(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    project = _project(client, auth)
    root = Path(project["path"])
    source = _import(
        client, auth, write_wav(tmp_path / "t.wav", sine_array(2.0, RATE, (440.0,)), RATE)
    )
    view = client.get("/api/project", headers=auth).json()
    clip = view["clips"][0]
    moved = client.post(
        f"/api/project/clips/{clip['id']}/move", headers=auth, json={"timeline_start": 24000}
    )
    assert moved.status_code == 200
    run_id = "a" * 32
    _fake_take(root, run_id, source)

    listed = client.get("/api/project/generations", headers=auth).json()
    assert [t["id"] for t in listed["takes"]] == [run_id]
    audio = client.get(f"/api/project/generations/{run_id}/audio", headers=auth)
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert (
        client.get("/api/project/generations/" + "b" * 32 + "/audio", headers=auth).status_code
        == 404
    )
    assert (
        client.get(
            "/api/project/generations/..%2F..%2Fproject.json/audio", headers=auth
        ).status_code
        == 404
    )

    r = client.post(f"/api/project/generations/{run_id}/accept", headers=auth, json={})
    assert r.status_code == 202, r.text
    assert wait_for_job(client, r.json()["id"], auth)["state"] == "succeeded"
    view = client.get("/api/project", headers=auth).json()
    generated = [s for s in view["sources"] if s["origin"] == "generated"]
    assert len(generated) == 1
    assert generated[0]["generation"]["model"]["name"] == "X-Sample arranger + FluidSynth"
    assert generated[0]["generation"]["fidelity"] == 0.8
    track = next(t for t in view["tracks"] if t["name"] == "Piano (arranger)")
    new_clip = next(c for c in view["clips"] if c["track_id"] == track["id"])
    # Placed where the recording it accompanies starts, so the two stay in sync.
    assert new_clip["timeline_start"] == 24000 and new_clip["duration"] == 2 * RATE
    assert view["format_version"] == FORMAT_VERSION == 8

    # The generated clip is ordinary project content: gain, move, undo.
    assert (
        client.patch(
            f"/api/project/tracks/{track['id']}", headers=auth, json={"gain": 0.5}
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/project/clips/{new_clip['id']}/move",
            headers=auth,
            json={"timeline_start": 30000, "linked": False},
        ).status_code
        == 200
    )
    assert client.post("/api/project/undo", headers=auth).status_code == 200
    assert (
        client.put("/api/project/lyrics", headers=auth, json={"text": "[Verse]\nla la"}).status_code
        == 200
    )

    client.post("/api/project/save", headers=auth)
    assert client.post("/api/project/close", headers=auth).status_code == 204
    reopened = client.post("/api/projects/open", headers=auth, json={"path": str(root)}).json()
    assert reopened["lyrics"] == "[Verse]\nla la"
    again = next(s for s in reopened["sources"] if s["origin"] == "generated")
    assert again["generation"]["seed"] == 1 and again["status"] == "ok"
    kept = next(c for c in reopened["clips"] if c["source_id"] == again["id"])
    assert kept["timeline_start"] == 24000
    assert next(t for t in reopened["tracks"] if t["name"] == "Piano (arranger)")["gain"] == 0.5
    assert reopened["issues"] == []

    assert client.delete(f"/api/project/generations/{run_id}", headers=auth).status_code == 204
    assert client.get("/api/project/generations", headers=auth).json()["takes"] == []
    # Discarding the take does not touch the accepted audio.
    assert any(
        s["origin"] == "generated"
        for s in client.get("/api/project", headers=auth).json()["sources"]
    )


def test_format_5_projects_open_unchanged(
    client: TestClient, auth: dict[str, str], tmp_path: Path
) -> None:
    project = _project(client, auth)
    root = Path(project["path"])
    _import(client, auth, write_wav(tmp_path / "t.wav", sine_array(1.0, RATE, (440.0,)), RATE))
    client.post("/api/project/close", headers=auth)
    manifest = root / "project.json"
    raw = json.loads(manifest.read_text("utf-8"))
    raw["format_version"] = 5
    raw.pop("lyrics", None)
    for s in raw["sources"]:
        s.pop("generation", None)
    manifest.write_text(json.dumps(raw), "utf-8")
    (root / "project.json.bak").unlink(missing_ok=True)
    opened = client.post("/api/projects/open", headers=auth, json={"path": str(root)})
    assert opened.status_code == 200, opened.text
    assert opened.json()["lyrics"] == "" and len(opened.json()["sources"]) == 1
    loaded = store.load_project(root)
    assert loaded.project.sources[0].generation is None


def test_an_unfinished_run_is_cleaned_up_and_a_finished_take_is_kept(tmp_path: Path) -> None:
    (tmp_path / "generated" / ("c" * 32) / "work").mkdir(parents=True)
    generation_job.cleanup(tmp_path, "c" * 32)
    assert not (tmp_path / "generated" / ("c" * 32)).exists()
    _fake_take(tmp_path, "d" * 32, None)
    generation_job.cleanup(tmp_path, "d" * 32)
    assert (tmp_path / "generated" / ("d" * 32) / "take.wav").is_file()
    for bad in ("../outside", "..", "", "D" * 32):
        with pytest.raises(ValueError, match="run id"):
            generation_job.take_dir(tmp_path, bad)


@pytest.mark.parametrize(
    "text,prompt",
    [
        ("Turn this recording into cinematic orchestral at 60% fidelity", "cinematic orchestral"),
        ("Make this sample cinematic with fidelity 40%", "cinematic"),
        ("Convert the arrangement into acoustic jazz, fidelity 90", "acoustic jazz"),
    ],
)
def test_the_fidelity_phrase_never_ends_up_in_the_prompt(text: str, prompt: str) -> None:
    result = intent.interpret(text)
    assert result.request is not None and result.request["prompt"] == prompt
    assert result.fidelity is not None


def test_the_language_model_is_asked_again_when_its_text_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = "[Verse 1]\nRain on the window, thunder in the night\nYou held my hand and all was right"
    outputs = ["7 7 7 7 7 7 7 7 7 7 7 7", "fi fi fi fi fi fi fi fi fi fi", good]
    seeds: list[Any] = []

    def fake_child(command: list[Any], **_: Any) -> None:
        request = json.loads(Path(command[4]).read_text("utf-8"))
        seeds.append((command[6], request.get("seed")))
        (tmp_path / "lm0.json").write_text(json.dumps({"lyrics": outputs[len(seeds) - 1]}), "utf-8")

    monkeypatch.setattr(acestep, "run_child", fake_child)
    result, device, notes = acestep.run_lm(
        runtime.Paths(tmp_path), tmp_path, {"caption": "x", "seed": 5}, "vulkan",
        lambda *_: None, lambda: False, check_fields=("lyrics",),
    )  # fmt: skip
    assert result["lyrics"] == good and device == "cpu"
    assert seeds == [("Vulkan0", 5), ("CPU", 5), ("CPU", 5 + 7919)]
    assert len(notes) == 2 and "asked again" in notes[1]

    seeds.clear()
    outputs[:] = ["1 1 1 1 1 1 1 1 1 1 1 1"] * 4
    with pytest.raises(acestep.ChildFailed, match="usable text"):
        acestep.run_lm(runtime.Paths(tmp_path), tmp_path, {"caption": "x"}, "cpu",
                       lambda *_: None, lambda: False, check_fields=("lyrics",))  # fmt: skip
    assert len(seeds) == acestep.CPU_ATTEMPTS
