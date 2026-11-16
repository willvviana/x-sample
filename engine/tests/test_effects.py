"""Mixing (ADR-0027): pan, clip gain and fades, track effects, master gain, MP3 and mastered
exports, through the functions, the renderer and the API.

What is pinned here is behaviour that can be measured: neutral settings change nothing, a
region rendered alone equals that region of the whole render, each effect moves level or
spectrum in the stated direction. None of it says how an effect sounds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.audio_fixtures import sine_array, write_wav
from tests.conftest import wait_for_job
from tests.test_api_project import _import, _project
from xsample.audio import effects, mastering
from xsample.audio.render import Bus, RenderPlan, Segment, export_audio, render_blocks
from xsample.project import layout
from xsample.project.model import FORMAT_VERSION, Effects

RATE = 44100
REVERB = {"reverb": {"mix": 0.3, "size": 0.4}}
ALL_ON = {
    "eq": {"low_db": 4.0, "mid_db": -3.0, "high_db": 5.0},
    "compressor": {"enabled": True, "threshold_db": -24.0, "ratio": 4.0, "makeup_db": 3.0},
    "delay": {"mix": 0.3, "time_ms": 180.0, "feedback": 0.4},
    "reverb": {"mix": 0.25, "size": 0.3},
}


def music(seconds: float, seed: int = 1) -> np.ndarray:
    """(frames, 2) float32: tone bursts and noise, so every effect has something to act on."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    gate = (np.sin(2 * np.pi * 1.7 * t) > 0.2).astype(np.float64)
    left = 0.35 * np.sin(2 * np.pi * 220 * t) * gate + 0.05 * rng.standard_normal(n)
    right = 0.3 * np.sin(2 * np.pi * 3300 * t) * gate + 0.05 * rng.standard_normal(n)
    return np.stack([left, right], axis=1).astype(np.float32)


def band(x: np.ndarray, lo: float, hi: float) -> float:
    spectrum = np.abs(np.fft.rfft(x[:, 0].astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / RATE)
    return float(spectrum[(freqs >= lo) & (freqs < hi)].sum())


def plan_for(path: Path, frames: int, fx: dict[str, Any] | None, **seg: Any) -> RenderPlan:
    segment = Segment(str(path), 2, 0, 0, frames, 1.0, "t", **seg)
    return RenderPlan(RATE, (segment,), {"t": Bus(0.0, fx)})


def rendered(plan: RenderPlan, start: int, end: int, block: int | None = None) -> np.ndarray:
    return np.concatenate(list(render_blocks(plan, start, end, block_frames=block)))


# --- the effects themselves -----------------------------------------------------------------


def test_default_effects_are_neutral_and_skipped() -> None:
    assert effects.is_neutral(None) and effects.is_neutral(Effects().model_dump())
    assert not effects.is_neutral(REVERB)
    x = music(1.0)
    assert effects.process(x, RATE, Effects().model_dump(), 0) is x


def test_equaliser_moves_the_bands_it_names() -> None:
    x = music(2.0)
    low = effects.equalise(x, RATE, {"low_db": 9.0})
    high = effects.equalise(x, RATE, {"high_db": -12.0})
    assert 6.0 < 10 * np.log10(band(low, 40, 120) / band(x, 40, 120)) < 9.5
    assert abs(10 * np.log10(band(low, 6000, 12000) / band(x, 6000, 12000))) < 0.5
    assert -12.5 < 10 * np.log10(band(high, 9000, 16000) / band(x, 9000, 16000)) < -9.0
    assert abs(10 * np.log10(band(high, 40, 120) / band(x, 40, 120))) < 0.5


def test_compressor_reduces_loud_parts_and_leaves_quiet_ones() -> None:
    t = np.arange(2 * RATE) / RATE
    tone = np.sin(2 * np.pi * 440 * t)
    x = np.stack([tone, tone], axis=1).astype(np.float32)
    x[:RATE] *= 0.02  # about -37 dBFS RMS, far below the threshold
    x[RATE:] *= 0.7  # about -6 dBFS RMS
    out = effects.compress(x, RATE, {"threshold_db": -20.0, "ratio": 4.0, "makeup_db": 0.0}, 0)
    quiet = slice(RATE // 4, RATE // 2)
    loud = slice(RATE + RATE // 2, 2 * RATE - RATE // 4)
    assert np.allclose(out[quiet], x[quiet], atol=1e-6)
    reduction = 20 * np.log10(np.abs(out[loud]).max() / np.abs(x[loud]).max())
    assert -11.5 < reduction < -9.5  # (-6 + 20) * (1 - 1/4) = 10.5 dB over, nearly reached


def test_delay_repeats_and_reverb_rings_after_the_sound_stops() -> None:
    x = np.zeros((3 * RATE, 2), dtype=np.float32)
    x[1000] = 1.0
    wet = effects.echo(x, RATE, {"mix": 0.5, "time_ms": 100.0, "feedback": 0.5})
    step = round(0.1 * RATE)
    assert wet[1000 + step, 0] == pytest.approx(0.5) and wet[1000 + 2 * step, 0] == pytest.approx(
        0.25
    )
    assert not wet[: 1000 + step].any()
    tail = effects.reverberate(x, RATE, {"mix": 0.5, "size": 0.0})
    assert np.abs(tail[:1000]).max() < 1e-9  # FFT rounding only
    early = float(np.sum(tail[1000 : 1000 + RATE // 4] ** 2))
    late = float(np.sum(tail[1000 + RATE // 2 : 1000 + RATE] ** 2))
    assert early > 0 and late < early * 0.1
    assert effects.reverberate(x, RATE, {"mix": 0.5, "size": 0.0}).tobytes() == tail.tobytes()


def test_pan_turns_down_the_far_side_only() -> None:
    assert effects.pan_gains(0.0) == (1.0, 1.0)
    assert effects.pan_gains(-1.0) == (1.0, 0.0)
    assert effects.pan_gains(0.5) == (0.5, 1.0)


# --- the renderer ---------------------------------------------------------------------------


@pytest.fixture
def clip(tmp_path: Path) -> tuple[Path, int, np.ndarray]:
    audio = music(9.0)
    path = tmp_path / "music.wav"
    sf.write(path, audio, RATE, subtype="FLOAT")
    return path, len(audio), audio


def test_a_neutral_bus_is_bit_identical_to_no_bus(clip: tuple[Path, int, np.ndarray]) -> None:
    path, frames, audio = clip
    plain = rendered(RenderPlan(RATE, (Segment(str(path), 2, 0, 0, frames, 1.0),)), 0, frames)
    bused = rendered(plan_for(path, frames, Effects().model_dump()), 0, frames)
    assert plain.tobytes() == bused.tobytes() == audio.tobytes()


@pytest.mark.parametrize("fx", [REVERB, ALL_ON], ids=["reverb", "all"])
def test_a_region_alone_equals_that_region_of_the_whole(
    clip: tuple[Path, int, np.ndarray], fx: dict[str, Any]
) -> None:
    """Previews start anywhere and exports are cut into blocks: neither may change the audio."""
    path, frames, _ = clip
    plan = plan_for(path, frames, fx, fade_in=20000, fade_out=30000)
    whole = rendered(plan, 0, frames)
    assert np.isfinite(whole).all() and np.abs(whole).max() > 0.05
    small = rendered(plan, 0, frames, block=30011)
    a, b = 5 * RATE + 123, 7 * RATE
    region = rendered(plan, a, b)
    # Float rounding only, except the compressor's detector, which has settled to within a
    # few thousandths of a dB one second into its context.
    limit = 2e-3 if fx is ALL_ON else 2e-5
    assert np.abs(small - whole).max() < limit
    assert np.abs(region - whole[a:b]).max() < limit


def test_effects_change_the_audio_and_pan_and_master_scale_it(
    clip: tuple[Path, int, np.ndarray],
) -> None:
    path, frames, audio = clip
    wet = rendered(plan_for(path, frames, REVERB), 0, frames)
    assert np.abs(wet - audio).max() > 0.01
    segment = Segment(str(path), 2, 0, 0, frames, 1.0, "t")
    right = rendered(RenderPlan(RATE, (segment,), {"t": Bus(1.0, None)}, 0.5), 0, frames)
    assert not right[:, 0].any()
    assert np.allclose(right[:, 1], audio[:, 1] * 0.5, atol=1e-7)


def test_fades_start_and_end_in_silence(clip: tuple[Path, int, np.ndarray]) -> None:
    path, frames, audio = clip
    out = rendered(plan_for(path, frames, None, fade_in=RATE, fade_out=2 * RATE), 0, frames)
    assert np.abs(out[:50]).max() < 1e-5 and np.abs(out[-50:]).max() < 1e-5
    middle = slice(RATE, frames - 2 * RATE)
    assert out[middle].tobytes() == audio[middle].tobytes()
    half = RATE // 2
    assert out[half, 0] == pytest.approx(audio[half, 0] * 0.5, abs=1e-4)


def test_long_render_with_effects_keeps_memory_bounded(tmp_path: Path) -> None:
    import tracemalloc

    path = tmp_path / "long.wav"
    with sf.SoundFile(path, "w", RATE, 2, subtype="PCM_16") as out:
        for i in range(12):  # two minutes
            out.write(music(10.0, seed=i))
    frames = sf.info(path).frames
    plan = plan_for(path, frames, ALL_ON)
    tracemalloc.start()
    total = sum(len(block) for block in render_blocks(plan, 0, frames))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert total == frames
    assert peak < 200 * 2**20, f"{peak / 2**20:.0f} MiB for a block-wise render"


# --- exports --------------------------------------------------------------------------------


def export(plan: RenderPlan, frames: int, dest: Path, fmt: str, subtype: str, **kw: Any) -> Any:
    return export_audio(
        plan, 0, frames, dest, "mix", fmt, subtype, lambda _f, _m: None, lambda: False, {}, **kw
    )


def test_mp3_export_is_a_real_mp3_of_the_same_length(clip: tuple[Path, int, np.ndarray]) -> None:
    path, frames, _ = clip
    out = export(plan_for(path, frames, None), frames, path.parent / "e", "mp3", "MP3_192")
    file = path.parent / "e" / out["filename"]
    assert file.suffix == ".mp3" and file.read_bytes()[:3] in (b"ID3", b"\xff\xfb\x90"[:3])
    info = sf.info(file)
    assert info.format == "MP3" and abs(info.frames - frames) < 3000
    assert 150_000 < out["size_bytes"] * 8 / (frames / RATE) < 230_000  # about 192 kbit/s
    assert out["loudness"]["integrated_lufs"] is not None
    assert [p.name for p in file.parent.iterdir()] == [file.name], "no temporary file is left"


def test_mastered_export_reaches_the_target_under_the_ceiling(
    clip: tuple[Path, int, np.ndarray],
) -> None:
    path, frames, _ = clip
    plan = plan_for(path, frames, None)
    plain = export(plan, frames, path.parent / "a", "wav", "PCM_24")
    done = export(plan, frames, path.parent / "b", "flac", "PCM_24", master_lufs=-16.0)
    assert plain["loudness"]["integrated_lufs"] != pytest.approx(-16.0, abs=1.0)
    assert done["loudness"]["integrated_lufs"] == pytest.approx(-16.0, abs=0.6)
    assert done["loudness"]["true_peak_dbtp"] <= -0.9
    assert done["processing"]["output"]["mastering"]["target_lufs"] == -16.0
    measured = mastering.loudness(path.parent / "b" / done["filename"])
    assert measured["integrated_lufs"] == done["loudness"]["integrated_lufs"]
    assert sf.info(path.parent / "b" / done["filename"]).frames == frames


def test_a_cancelled_export_leaves_nothing(clip: tuple[Path, int, np.ndarray]) -> None:
    from xsample.audio.errors import Cancelled

    path, frames, _ = clip
    dest = path.parent / "c"
    calls = iter([False, True])
    with pytest.raises(Cancelled):
        export_audio(
            plan_for(path, frames, None), 0, frames, dest, "mix", "mp3", "MP3_320",
            lambda _f, _m: None, lambda: next(calls, True), {},
        )  # fmt: skip
    assert list(dest.iterdir()) == []


# --- through the API ------------------------------------------------------------------------


def _render(client: TestClient, auth: dict[str, str], start: int, end: int) -> np.ndarray:
    import io

    r = client.get("/api/project/render", headers=auth, params={"start": start, "end": end})
    assert r.status_code == 200, r.text
    return sf.read(io.BytesIO(r.content), dtype="float32", always_2d=True)[0]


@pytest.fixture
def opened(client: TestClient, auth: dict[str, str], tmp_path: Path) -> dict[str, Any]:
    _project(client, auth)
    _import(client, auth, write_wav(tmp_path / "tone.wav", sine_array(4.0, RATE, (330.0,)), RATE))
    view: dict[str, Any] = client.get("/api/project", headers=auth).json()
    return view


def test_mixing_routes_edit_save_undo_and_reopen(
    client: TestClient, auth: dict[str, str], opened: dict[str, Any]
) -> None:
    track, clip_id = opened["tracks"][0], opened["clips"][0]["id"]
    assert opened["format_version"] == FORMAT_VERSION == 8
    assert track["pan"] == 0.0 and track["effects"] == Effects().model_dump()
    assert opened["master"] == {"gain": 1.0} and opened["clips"][0]["fade_out"] == 0
    dry = _render(client, auth, 0, 4 * RATE)

    def patch(path: str, body: dict[str, Any], status: int = 200) -> dict[str, Any]:
        r = client.patch(path, headers=auth, json=body)
        assert r.status_code == status, r.text
        out: dict[str, Any] = r.json()
        return out

    patch(f"/api/project/tracks/{track['id']}", {"pan": -1.0})
    left = _render(client, auth, 0, 4 * RATE)
    assert not left[:, 1].any() and np.array_equal(left[:, 0], dry[:, 0])

    patch(f"/api/project/tracks/{track['id']}", {"pan": 0.0, "effects": REVERB})
    wet = _render(client, auth, 0, 4 * RATE)
    assert np.abs(wet - dry).max() > 0.01

    patch(f"/api/project/clips/{clip_id}/mix", {"gain": 0.5, "fade_in": RATE})
    patch("/api/project/master", {"gain": 0.5})
    view = client.get("/api/project", headers=auth).json()
    assert view["clips"][0]["gain"] == 0.5 and view["clips"][0]["fade_in"] == RATE
    assert view["tracks"][0]["effects"]["reverb"] == {"mix": 0.3, "size": 0.4}
    assert view["master"] == {"gain": 0.5}
    mixed = _render(client, auth, 0, 4 * RATE)
    assert np.abs(mixed[:20]).max() < 1e-3
    # Past the fade and the reverberation of the faded second, only the two gains differ.
    assert np.abs(mixed[3 * RATE :] - wet[3 * RATE :] * 0.25).max() < 2e-4

    # Wrong values are refused and change nothing.
    patch(f"/api/project/tracks/{track['id']}", {"pan": 1.5}, 422)
    patch(f"/api/project/tracks/{track['id']}", {"effects": {"reverb": {"mix": 2}}}, 422)
    patch(f"/api/project/tracks/{track['id']}", {"effects": {"chorus": {}}}, 422)
    patch("/api/project/master", {"gain": 9}, 422)
    r = client.patch(
        f"/api/project/clips/{clip_id}/mix", headers=auth, json={"fade_out": 4 * RATE + 1}
    )
    assert r.status_code in {409, 422} and "longer than the clip" in r.json()["detail"]
    assert client.get("/api/project", headers=auth).json()["revision"] == view["revision"]

    # Undo steps back through the master and the clip; redo restores them.
    assert client.post("/api/project/undo", headers=auth).json()["master"] == {"gain": 1.0}
    assert client.post("/api/project/undo", headers=auth).json()["clips"][0]["gain"] == 1.0
    client.post("/api/project/redo", headers=auth)
    again = client.post("/api/project/redo", headers=auth).json()
    assert again["master"] == {"gain": 0.5} and again["clips"][0]["fade_in"] == RATE

    # Saved and reopened: the same settings and the same audio.
    assert client.post("/api/project/close", headers=auth).status_code == 204
    back = client.post("/api/projects/open", headers=auth, json={"path": view["path"]}).json()
    assert back["tracks"] == view["tracks"] and back["clips"] == view["clips"]
    assert back["master"] == view["master"] and back["issues"] == []
    assert np.array_equal(_render(client, auth, 0, 4 * RATE), mixed)


def test_splitting_and_trimming_keep_fades_inside_the_clips(
    client: TestClient, auth: dict[str, str], opened: dict[str, Any]
) -> None:
    clip_id, length = opened["clips"][0]["id"], opened["clips"][0]["duration"]
    body = {"gain": 0.8, "fade_in": RATE, "fade_out": RATE}
    client.patch(f"/api/project/clips/{clip_id}/mix", headers=auth, json=body)
    before = _render(client, auth, 0, length)
    r = client.post(f"/api/project/clips/{clip_id}/split", headers=auth, json={"at": 2 * RATE})
    left, right = r.json()["clips"]
    assert (left["fade_in"], left["fade_out"], left["gain"]) == (RATE, 0, 0.8)
    assert (right["fade_in"], right["fade_out"], right["gain"]) == (0, RATE, 0.8)
    assert np.array_equal(_render(client, auth, 0, length), before), "a split is inaudible"
    r = client.post(
        f"/api/project/clips/{left['id']}/trim",
        headers=auth,
        json={"start": 0, "end": RATE // 2},
    )
    assert r.json()["clips"][0]["fade_in"] == RATE // 2


def test_export_through_the_job_records_format_loudness_and_mastering(
    client: TestClient, auth: dict[str, str], opened: dict[str, Any]
) -> None:
    track = opened["tracks"][0]["id"]
    client.patch(f"/api/project/tracks/{track}", headers=auth, json={"effects": REVERB})
    body = {
        "kind": "selection",
        "start": 0,
        "end": opened["length_samples"],
        "format": "mp3",
        "subtype": "MP3_320",
        "master_lufs": -14.0,
    }
    r = client.post("/api/project/exports", headers=auth, json=body)
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth)
    assert job["state"] == "succeeded", job
    view = client.get("/api/project", headers=auth).json()
    record = view["exports"][-1]
    assert record["format"] == "mp3" and record["subtype"] == "MP3_320"
    output = record["processing"]["output"]
    assert output["loudness"]["integrated_lufs"] == pytest.approx(-14.0, abs=1.0)
    assert output["loudness"]["true_peak_dbtp"] < 0.0
    assert output["mastering"]["target_lufs"] == -14.0
    file = Path(view["path"]) / layout.EXPORTS / record["filename"]
    assert sf.info(file).format == "MP3"
    dl = client.get(f"/api/project/exports/{record['filename']}", headers=auth)
    assert dl.status_code == 200 and len(dl.content) == file.stat().st_size
    for bad in ({"format": "mp3", "subtype": "PCM_24"}, {"master_lufs": -2.0}):
        r = client.post("/api/project/exports", headers=auth, json={**body, **bad})
        if r.status_code == 202:
            assert wait_for_job(client, r.json()["id"], auth)["state"] == "failed"
        else:
            assert r.status_code == 422


def test_a_format_6_project_opens_unchanged_and_sounds_the_same(
    client: TestClient, auth: dict[str, str], opened: dict[str, Any]
) -> None:
    dry = _render(client, auth, 0, RATE)
    assert client.post("/api/project/close", headers=auth).status_code == 204
    manifest = Path(opened["path"]) / layout.MANIFEST
    data = json.loads(manifest.read_text("utf-8"))
    data["format_version"] = 6
    del data["master"]
    for t in data["tracks"]:
        del t["pan"], t["effects"]
    for c in data["clips"]:
        del c["gain"], c["fade_in"], c["fade_out"]
    old = json.dumps(data, indent=2)
    manifest.write_text(old, "utf-8")
    back = client.post("/api/projects/open", headers=auth, json={"path": opened["path"]})
    assert back.status_code == 200, back.text
    assert back.json()["tracks"][0]["pan"] == 0.0 and back.json()["issues"] == []
    assert manifest.read_text("utf-8") == old, "opening does not rewrite an older manifest"
    assert np.array_equal(_render(client, auth, 0, RATE), dry)
