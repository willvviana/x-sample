"""Reference measurements, lead-to-band balance, the vocal ride and the comparison routes
(ADR-0031). Synthetic signals only; the reference folder must be left exactly as it was."""

from __future__ import annotations

import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tests.conftest import wait_for_job
from tests.test_api_project import _import, _project
from xsample.audio import mastering, reference
from xsample.audio.mastering import encode_mp3
from xsample.generation import vocals

RATE = 48000


def noise(seconds: float, level: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (level * rng.standard_normal(int(seconds * RATE))).astype(np.float32)


def tone(seconds: float, level: float, hz: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def stereo(x: np.ndarray, width: float = 0.0) -> np.ndarray:
    side = width * np.roll(x, 113)
    return np.stack([x + side, x - side], 1)


@pytest.fixture
def ref_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "references"
    folder.mkdir()
    wav = tmp_path / "src.wav"
    sf.write(wav, stereo(noise(8.0, 0.1), 0.3), RATE, subtype="FLOAT")
    encode_mp3(wav, folder / "Reference song.mp3", 192)
    (folder / "Reference song.mp3").chmod(stat.S_IREAD)
    return folder


def test_a_reference_is_measured_without_writing_next_to_it(ref_folder: Path) -> None:
    before = sorted((p.name, p.stat().st_mtime_ns) for p in ref_folder.iterdir())
    report = reference.measure(ref_folder / "Reference song.mp3")
    assert sorted((p.name, p.stat().st_mtime_ns) for p in ref_folder.iterdir()) == before
    loud = report["loudness"]
    assert (
        loud["integrated_lufs"]
        == mastering.loudness(ref_folder / "Reference song.mp3")["integrated_lufs"]
    )
    assert loud["short_term_spread_lu"] < 1.5  # steady noise
    assert report["dynamics"]["plr_db"] == pytest.approx(
        loud["true_peak_dbtp"] - loud["integrated_lufs"], abs=0.02
    )
    assert report["format"] == {
        "sample_rate": RATE,
        "channels": 2,
        "duration_s": pytest.approx(8.0, abs=0.1),
        "decoded_from": "mp3",
    }
    # Wide noise: the side carries a real share; a mono copy has none.
    assert -12 < report["stereo"]["side_to_mid_db"] < 0
    assert report["stereo"]["bands"]["below_120_hz"]["correlation"] is not None


def test_mono_content_has_no_side(tmp_path: Path) -> None:
    path = tmp_path / "mono-in-stereo.wav"
    sf.write(path, stereo(noise(5.0, 0.1)), RATE, subtype="FLOAT")
    report = reference.measure(path)
    assert report["stereo"]["side_to_mid_db"] is None or report["stereo"]["side_to_mid_db"] < -60
    assert report["stereo"]["correlation"] == pytest.approx(1.0, abs=1e-3)


def _song(tmp_path: Path, lead_db: tuple[float, float], band_up: float = 4.0) -> tuple[Path, Path]:
    """Band louder in its second half; a voice singing phrases with rests in both halves."""
    band = np.concatenate([noise(10.0, 0.03), noise(10.0, 0.03 * band_up, 2)])
    voice = np.zeros_like(band)
    for half, db in enumerate(lead_db):
        for k in range(3):
            start = int((half * 10 + 1 + k * 3) * RATE)
            voice[start : start + int(2.4 * RATE)] = tone(2.4, 10 ** (db / 20), 330 + 40 * k)
    sf.write(tmp_path / "band.wav", stereo(band), RATE, subtype="FLOAT")
    sf.write(tmp_path / "voice.wav", stereo(voice), RATE, subtype="FLOAT")
    return tmp_path / "voice.wav", tmp_path / "band.wav"


def test_vocal_balance_follows_the_band_phrase_by_phrase(tmp_path: Path) -> None:
    voice, band = _song(tmp_path, (-30.0, -30.0))
    balance = reference.vocal_balance(voice, band)
    assert balance["available"] and len(balance["phrases"]) == 6
    first = [p["lead_minus_band_lu"] for p in balance["phrases"][:3]]
    second = [p["lead_minus_band_lu"] for p in balance["phrases"][3:]]
    # The same voice level sits ~12 dB further under the louder half of the band.
    assert np.median(first) - np.median(second) == pytest.approx(12.0, abs=1.5)


def test_the_ride_puts_every_section_at_the_same_distance_from_the_band(tmp_path: Path) -> None:
    voice, band = _song(tmp_path, (-24.0, -24.0), band_up=2.0)  # band 6 dB up: within range
    rows: list[dict[str, Any]] = []
    out = vocals.gate_and_level(voice, band, tmp_path / "out.wav", [(0.5, 19.9)], -3.0, None,
                                rows, [10.0])  # fmt: skip
    after = reference.vocal_balance(out, band)
    offsets = [p["lead_minus_band_lu"] for p in after["phrases"]]
    assert max(offsets) - min(offsets) < 1.5, offsets
    peak = float(np.abs(sf.read(out)[0]).max())
    if peak < vocals.PEAK - 1e-3:  # the peak cap did not have to lower everything
        assert np.median(offsets) == pytest.approx(-3.0, abs=1.0)
    assert len(rows) == 6 and rows[3]["gain_db"] - rows[0]["gain_db"] > 5.0
    # Gains change in the rests, never inside a phrase.
    got = sf.read(out)[0][:, 0]
    phrase = got[int(14.2 * RATE) : int(16.2 * RATE)]
    ratio = np.abs(phrase).max() / np.abs(phrase[: RATE // 10]).max()
    assert ratio == pytest.approx(1.0, abs=0.02)


def test_the_ride_stays_within_its_range(tmp_path: Path) -> None:
    voice, band = _song(tmp_path, (-12.0, -40.0))  # one half 28 dB quieter than the other
    rows: list[dict[str, Any]] = []
    vocals.gate_and_level(voice, band, tmp_path / "out.wav", [(0.5, 19.9)], -3.0, None, rows)
    gains = [r["gain_db"] for r in rows]
    assert max(gains) - min(gains) <= 2 * vocals.RIDE_MAX_DB + 0.01


def test_comparison_suggests_a_lead_gain_and_explains_the_peak_limit() -> None:
    mix = {
        "loudness": {"integrated_lufs": -20.7, "true_peak_dbtp": -2.5},
        "dynamics": {"plr_db": 18.2},
        "spectrum": {"low_to_mid_db": -8.7, "high_to_mid_db": -21.5},
        "stereo": {"side_to_mid_db": -13.5},
    }
    ref = {
        "loudness": {"integrated_lufs": -13.6, "true_peak_dbtp": 0.0},
        "dynamics": {"plr_db": 13.6},
        "spectrum": {"low_to_mid_db": 6.3, "high_to_mid_db": -32.6},
        "stereo": {"side_to_mid_db": -7.2},
    }
    balance = {
        "available": True,
        "lead_minus_band_while_singing_lu": {"median": -6.3},
        "phrases": [{"lead_minus_band_lu": -1.4}, {"lead_minus_band_lu": -8.9}],
    }
    lead = [{"id": "trk_1", "name": "Lead vocal", "gain": 1.0}]
    out = reference.compare(mix, ref, balance, lead)
    by_id = {s["id"]: s for s in out["suggestions"]}
    assert by_id["master_target"]["master_lufs"] == -13.6
    assert by_id["master_target"]["reachable_lufs"] == pytest.approx(-16.2, abs=0.05)
    assert "peaks" in by_id and "lead_uneven" in by_id
    gain = by_id["lead_level"]
    assert gain["kind"] == "track_gain" and gain["track_id"] == "trk_1"
    assert 20 * np.log10(gain["gain"]) == pytest.approx(4.8, abs=0.1)
    assert out["playback_gain_db"] == pytest.approx(-7.1)
    assert not out["reference_vocal_balance"]["available"]
    rows = {r["label"]: r for r in out["rows"]}
    assert rows["Integrated loudness"]["difference"] == pytest.approx(-7.1)


def test_reference_routes(
    client: TestClient, auth: dict[str, str], tmp_path: Path, ref_folder: Path
) -> None:
    _project(client, auth, rate=RATE)
    sf.write(tmp_path / "band.wav", stereo(noise(6.0, 0.05)), RATE, subtype="FLOAT")
    _import(client, auth, tmp_path / "band.wav")
    target = ref_folder / "Reference song.mp3"
    assert client.post("/api/project/references", json={"path": str(target)}).status_code == 401
    bad = client.post("/api/project/references", headers=auth, json={"path": "relative.mp3"})
    assert bad.status_code in (400, 409, 422)
    r = client.post("/api/project/references", headers=auth, json={"path": str(target)})
    assert r.status_code == 202, r.text
    job = wait_for_job(client, r.json()["id"], auth, timeout=120)
    assert job["state"] == "succeeded", job
    listed = client.get("/api/project/references", headers=auth).json()
    assert [x["name"] for x in listed] == ["Reference song"]
    ref_id = listed[0]["id"]
    doc = client.get(f"/api/project/references/{ref_id}", headers=auth).json()
    assert doc["path"] == str(target)
    assert doc["comparison"]["vocal_balance"]["available"] is False  # no vocal track
    assert {s["id"] for s in doc["comparison"]["suggestions"]} >= {"master_target"}
    audio = client.get(
        f"/api/project/references/{ref_id}/audio", headers=auth, params={"seconds": 2}
    )
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert client.get("/api/project/references/nope", headers=auth).status_code == 422
    assert client.delete(f"/api/project/references/{ref_id}", headers=auth).status_code == 204
    assert client.get("/api/project/references", headers=auth).json() == []
    assert target.is_file() and [p.name for p in ref_folder.iterdir()] == ["Reference song.mp3"]
