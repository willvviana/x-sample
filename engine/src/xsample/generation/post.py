"""Turning a model's raw output into a take: resample, fit length, set level, measure.

Everything is processed in bounded blocks, so memory does not grow with the length of the audio.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio.errors import AudioError
from xsample.audio.ffmpeg import find_tool
from xsample.generation.proc import run_child

BLOCK = 1 << 16
SILENCE = 10 ** (-60 / 20)
CLIP = 0.999


def ffmpeg_convert(
    src: Path,
    dst: Path,
    rate: int,
    codec: str,
    cancelled: Callable[[], bool],
    max_seconds: float | None = None,
) -> None:
    """Decode `src` to a stereo WAV at `rate` (pcm_s16le for model input, pcm_f32le for work)."""
    argv = [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0"]
    if max_seconds is not None:
        argv += ["-t", f"{max_seconds:.3f}"]
    argv += ["-ac", "2", "-ar", str(rate), "-c:a", codec, str(dst)]
    run_child(argv, cwd=dst.parent, cancelled=cancelled)


def measure(path: Path) -> dict[str, Any]:
    """Level and defect measurements of an audio file (not a judgement of how it sounds)."""
    peak, sumsq, frames, clipped, silent_blocks, blocks, bad = 0.0, 0.0, 0, 0, 0, 0, 0
    with sf.SoundFile(path) as handle:
        rate, channels = handle.samplerate, handle.channels
        for block in handle.blocks(blocksize=rate, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                bad += 1
                block = np.nan_to_num(block)
            mag = np.abs(block)
            peak = max(peak, float(mag.max(initial=0.0)))
            energy = float(np.sum(block.astype(np.float64) ** 2))
            sumsq += energy
            frames += len(block)
            clipped += int((mag >= CLIP).sum())
            blocks += 1
            if len(block) and (energy / block.size) ** 0.5 < SILENCE:
                silent_blocks += 1
    rms = (sumsq / max(1, frames * channels)) ** 0.5
    return {
        "sample_rate": rate,
        "channels": channels,
        "frames": frames,
        "duration_s": round(frames / rate, 3) if rate else 0.0,
        "peak": round(peak, 5),
        "peak_dbfs": round(20 * np.log10(peak), 2) if peak > 0 else None,
        "rms": round(rms, 6),
        "rms_dbfs": round(20 * np.log10(rms), 2) if rms > 0 else None,
        "clipped_samples": clipped,
        "silent_seconds": silent_blocks,
        "silent_fraction": round(silent_blocks / blocks, 3) if blocks else 1.0,
        "non_finite_blocks": bad,
    }


def finish_take(
    raw: Path,
    out: Path,
    *,
    target_frames: int | None,
    target_peak: float | None = None,
    target_rms: float | None = None,
    fade_out_s: float = 0.03,
) -> dict[str, Any]:
    """Write `raw` (already at the project rate) as the 24-bit take.

    `target_frames` pads with silence or cuts (with a fade) so a stem is exactly as long as the
    recording it accompanies. The level is set by one gain for the whole file: to `target_rms`
    when given (never letting the peak pass 0.89), else to `target_peak`.
    """
    before = measure(raw)
    if before["non_finite_blocks"]:
        raise AudioError("The model produced invalid audio (non-finite samples)")
    if before["frames"] == 0 or before["rms"] < 1e-4:
        raise AudioError("The model produced silence; nothing was added")
    gain = 1.0
    if target_rms is not None:
        gain = min(target_rms / before["rms"], 0.89 / before["peak"])
    elif target_peak is not None:
        gain = target_peak / before["peak"]
    total = target_frames if target_frames is not None else before["frames"]
    rate = before["sample_rate"]
    fade = max(1, min(int(fade_out_s * rate), total))
    written = 0
    with (
        sf.SoundFile(raw) as src,
        sf.SoundFile(
            out, "w", samplerate=rate, channels=src.channels, subtype="PCM_24", format="WAV"
        ) as dst,
    ):
        for block in src.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
            if written >= total:
                break
            block = block[: total - written] * np.float32(gain)
            start = written
            written += len(block)
            if written > total - fade:  # ramp down over the last `fade` frames
                idx = np.arange(start, written)
                ramp = np.clip((total - idx) / fade, 0.0, 1.0).astype(np.float32)
                block = block * ramp[:, None]
            dst.write(block)
        while written < total:
            n = min(BLOCK, total - written)
            dst.write(np.zeros((n, src.channels), np.float32))
            written += n
    result = measure(out)
    result["gain_db"] = round(20 * float(np.log10(gain)), 2)
    result["raw_duration_s"] = before["duration_s"]
    return result


def _features(path: Path, n: int = 4096) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Per-frame log energy and 12-bin chroma (non-overlapping frames), block by block."""
    window = np.hanning(n).astype(np.float32)
    energies: list[float] = []
    chromas: list[np.ndarray[Any, Any]] = []
    with sf.SoundFile(path) as handle:
        freqs = np.fft.rfftfreq(n, 1.0 / handle.samplerate)
        band = (freqs > 80) & (freqs < 4000)
        pitch_class = (np.round(12 * np.log2(freqs[band] / 440.0)) % 12).astype(int)
        for block in handle.blocks(blocksize=n, dtype="float32", always_2d=True):
            if len(block) < n:
                break
            power = np.abs(np.fft.rfft(block.mean(axis=1) * window)) ** 2
            energies.append(float(np.log(power.sum() + 1e-9)))
            chroma = np.bincount(pitch_class, weights=power[band], minlength=12)
            chromas.append(chroma / (chroma.sum() + 1e-12))
    return np.asarray(energies), np.asarray(chromas)


def similarity(a: Path, b: Path) -> dict[str, float] | None:
    """How closely `b` follows `a`: correlation of loudness contour and of pitch-class content.

    1.0 means the same contour/harmony frame by frame, 0 means unrelated. These are signal
    measurements used to show that a setting changed the audio; they are not perceptual scores.
    """
    ea, ca = _features(a)
    eb, cb = _features(b)
    n = min(len(ea), len(eb))
    if n < 8:
        return None

    def corr(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
        if float(np.std(x)) < 1e-9 or float(np.std(y)) < 1e-9:
            return 0.0
        return round(float(np.corrcoef(x, y)[0, 1]), 3)

    return {
        "loudness_contour": corr(ea[:n], eb[:n]),
        "harmony": corr(ca[:n].ravel(), cb[:n].ravel()),
    }
