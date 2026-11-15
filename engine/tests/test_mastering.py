"""Technical audio measurement and the loudness master (audio/mastering.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.audio_fixtures import encode, write_wav
from xsample.audio import mastering
from xsample.audio.errors import AudioError
from xsample.generation import midi

RATE = 48000


def tone(seconds: float, freq: float, amp: float, phase: float = 0.0) -> np.ndarray:
    t = np.arange(round(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def stereo(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    return np.stack([left, left if right is None else right], axis=1)


def test_loudness_of_the_ebu_reference_tone(tmp_path: Path) -> None:
    # EBU Tech 3341: a 1 kHz stereo sine at -23 dBFS reads -23.0 LUFS.
    wav = write_wav(tmp_path / "t.wav", stereo(tone(20, 1000, 10 ** (-23 / 20))), RATE, "FLOAT")
    report = mastering.analyze(wav)
    assert report["loudness"]["integrated_lufs"] == pytest.approx(-23.0, abs=0.2)
    assert report["loudness"]["short_term_max_lufs"] == pytest.approx(-23.0, abs=0.3)
    assert report["loudness"]["loudness_range_lu"] == pytest.approx(0.0, abs=0.5)
    assert report["sample_peak_dbfs"] == pytest.approx(-23.0, abs=0.05)
    assert report["crest_factor_db"] == pytest.approx(3.01, abs=0.05)
    assert report["stereo"]["balance_db_left_minus_right"] == 0.0
    assert report["stereo"]["correlation"] == pytest.approx(1.0, abs=1e-3)
    assert report["clipped_samples"] == 0 and report["click_candidates"]["count"] == 0
    assert report["spectral_balance_percent"]["mid_250_4000_hz"] > 99


def test_true_peak_sees_what_sample_peak_misses(tmp_path: Path) -> None:
    # A sine at a quarter of the sample rate, sampled 45 degrees off its crests.
    # Faded in and out: an abrupt start would itself overshoot between samples.
    sine = tone(5, RATE / 4, 0.9, np.pi / 4)
    ramp = np.minimum(1.0, np.arange(len(sine)) / (0.5 * RATE)).astype(np.float32)
    wav = write_wav(tmp_path / "t.wav", stereo(sine * ramp * ramp[::-1]), RATE, "FLOAT")
    report = mastering.analyze(wav)
    assert report["sample_peak_dbfs"] == pytest.approx(20 * np.log10(0.9) - 3.01, abs=0.05)
    assert report["loudness"]["true_peak_dbtp"] == pytest.approx(20 * np.log10(0.9), abs=0.3)


def test_clipping_silence_imbalance_low_end_and_clicks_are_reported(tmp_path: Path) -> None:
    left = np.concatenate([np.zeros(2 * RATE, np.float32), tone(4, 60, 0.5),
                           np.zeros(3 * RATE, np.float32), tone(4, 60, 0.5),
                           np.zeros(RATE, np.float32)])  # fmt: skip
    right = left * 0.5
    left = left.copy()
    left[3 * RATE : 3 * RATE + 5] = 1.0  # a flattened peak
    left[11 * RATE] += 0.6  # a click
    wav = write_wav(tmp_path / "t.wav", stereo(left, right), RATE, "FLOAT")
    report = mastering.analyze(wav, boundaries_s=(11.0, 4.0))
    assert report["clipped_samples"] == 5 and report["clipped_runs_of_3"] == 3
    silence = report["silence"]
    assert (silence["leading_s"], silence["trailing_s"]) == (2, 1)
    assert silence["internal_silent_s"] == 3 and silence["longest_internal_s"] == 3
    assert report["stereo"]["balance_db_left_minus_right"] == pytest.approx(6.0, abs=0.3)
    assert report["spectral_balance_percent"]["bass_40_120_hz"] > 95
    assert report["click_candidates"]["count"] >= 1
    assert any(abs(t - 11.0) < 0.01 for t, _ in report["click_candidates"]["first"])
    at_click, clean = report["boundaries"]
    assert at_click["ratio_to_surroundings"] > 20 > clean["ratio_to_surroundings"]


def dynamic_mix(seconds: int = 24) -> np.ndarray:
    rng = np.random.default_rng(3)
    t = np.arange(seconds * RATE) / RATE
    body = 0.05 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 440 * t)
    hits = np.zeros_like(body)
    for beat in np.arange(0.5, seconds - 0.5, 0.79):
        i = int(beat * RATE)
        n = int(0.12 * RATE)
        noise = np.clip(rng.standard_normal(n), -3, 3)
        hits[i : i + n] += 0.1 * np.exp(-np.arange(n) / (0.02 * RATE)) * noise
    return (body + hits).astype(np.float32)


def test_master_holds_the_ceiling_and_never_limits_more_than_allowed(tmp_path: Path) -> None:
    src = write_wav(tmp_path / "mix.wav", stereo(dynamic_mix()), RATE, "PCM_24")
    out = tmp_path / "master.wav"
    report = mastering.master(src, out, target_lufs=-14.0, ceiling_dbtp=-1.0, max_limiting_db=3.0)
    after = mastering.analyze(out)
    assert after["subtype"] == "PCM_24" and after["sample_rate"] == RATE
    assert after["frames"] == 24 * RATE
    assert after["loudness"]["true_peak_dbtp"] <= -1.0
    assert after["clipped_samples"] == 0
    assert report["peaks_pushed_into_limiter_db"] <= 3.0 + 1e-6
    # Peaks are far above the body: the target is out of reach within 3 dB of limiting.
    assert report["target_lowered_to_keep_dynamics"] is True
    assert after["loudness"]["integrated_lufs"] < -14.0
    assert after["loudness"]["integrated_lufs"] > report["before"]["integrated_lufs"]


def test_master_is_a_plain_gain_when_there_is_headroom(tmp_path: Path) -> None:
    quiet = stereo(tone(12, 440, 10 ** (-30 / 20)))
    src = write_wav(tmp_path / "mix.wav", quiet, RATE, "PCM_24")
    report = mastering.master(src, tmp_path / "m.wav", target_lufs=-20.0)
    assert report["limiter_used"] is False and not report["target_lowered_to_keep_dynamics"]
    assert report["after"]["integrated_lufs"] == pytest.approx(-20.0, abs=0.2)
    silent = write_wav(tmp_path / "s.wav", np.zeros((RATE, 2), np.float32), RATE, "PCM_24")
    with pytest.raises(AudioError, match="silent"):
        mastering.master(silent, tmp_path / "x.wav")


def test_lossy_files_are_measured_after_decoding(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "t.wav", stereo(tone(6, 1000, 0.25)), RATE, "PCM_16")
    mp3 = encode(wav, tmp_path / "t.mp3", "-c:a", "libmp3lame", "-b:a", "320k")
    report = mastering.analyze(mp3)
    assert report["file"] == "t.mp3" and report["channels"] == 2
    assert report["loudness"]["integrated_lufs"] == pytest.approx(-12.0, abs=0.4)
    assert not (tmp_path / "t.mp3.decoded.wav").exists()


def test_controller_changes_sit_between_note_offs_and_note_ons(tmp_path: Path) -> None:
    path = tmp_path / "c.mid"
    midi.write_midi(
        path,
        [midi.Note(0.0, 1.0, 60, 80), midi.Note(1.0, 1.0, 62, 80)],
        {0: 0},
        [midi.Control(1.0, 64, 127), midi.Control(0.0, 10, 40)],
    )
    track = path.read_bytes()[22:]
    assert track.index(b"\xb0\x0a\x28") < track.index(b"\x90\x3c\x50")  # pan before first note
    off, pedal, on = (track.index(b"\x80\x3c\x00"), track.index(b"\xb0\x40\x7f"),
                      track.index(b"\x90\x3e\x50"))  # fmt: skip
    assert off < pedal < on
