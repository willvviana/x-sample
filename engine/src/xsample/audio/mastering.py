"""Technical measurement of finished audio files, and a conservative loudness master.

Loudness (EBU R 128 integrated, short-term, momentary, range) and true peak come from
FFmpeg's `ebur128` filter; everything else is computed here from the decoded samples, read
in blocks so memory does not grow with duration. The master is a gain and, only when the
gain would push peaks over the ceiling, an oversampled look-ahead limiter: no compression,
no equalisation. When reaching the loudness target would need more limiting than allowed,
the target is lowered instead and the report says so.

These are measurements. They say nothing about how the music sounds.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio.errors import AudioError
from xsample.audio.ffmpeg import find_tool

CLIP_LEVEL = 0.9999
SILENCE_DBFS = -60.0
BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_below_40_hz", 0.0, 40.0),
    ("bass_40_120_hz", 40.0, 120.0),
    ("low_mid_120_250_hz", 120.0, 250.0),
    ("mid_250_4000_hz", 250.0, 4000.0),
    ("high_above_4000_hz", 4000.0, 1e9),
)
_FFT = 16384


def _db(value: float, floor: float = -150.0) -> float:
    return round(20 * math.log10(value), 2) if value > 10 ** (floor / 20) else floor


def _run(args: list[str]) -> str:
    proc = subprocess.run(
        [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-nostats", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise AudioError(f"FFmpeg failed: {proc.stderr.strip()[-400:]}")
    return proc.stderr


def encode_mp3(src: Path, dst: Path, kbps: int) -> None:
    """Constant-bit-rate MP3 (libmp3lame) of any file FFmpeg can decode."""
    _run(["-y", "-i", str(src), "-vn", "-c:a", "libmp3lame", "-b:a", f"{kbps}k",
          "-f", "mp3", str(dst)])  # fmt: skip


def ebur128(path: Path) -> dict[str, Any]:
    """EBU R 128 summary plus the 100 ms series of momentary (400 ms) and short-term (3 s)
    loudness, from FFmpeg's `ebur128` filter. The file is only read."""
    log = _run(["-i", str(path), "-filter_complex", "ebur128=peak=true:framelog=info",
                "-f", "null", "-"])  # fmt: skip
    summary = log[log.rfind("Summary:") :] if "Summary:" in log else ""

    def field(pattern: str) -> float | None:
        m = re.search(pattern, summary)
        if not m or m.group(1) in ("-inf", "nan", "inf"):
            return None
        return float(m.group(1))

    frames = log[: log.rfind("Summary:")] if summary else log
    times: list[float] = []
    moment: list[float] = []
    short: list[float] = []
    for m in re.finditer(
        r"\bt:\s*(-?\d+(?:\.\d+)?)\s.*?\bM:\s*(-?\d+(?:\.\d+)?|-inf|nan)"
        r"\s+S:\s*(-?\d+(?:\.\d+)?|-inf|nan)",
        frames,
    ):
        times.append(float(m.group(1)))
        moment.append(_finite(m.group(2)))
        short.append(_finite(m.group(3)))
    return {
        "integrated_lufs": field(r"I:\s+(-?[\d.]+|-inf|nan) LUFS"),
        "loudness_range_lu": field(r"LRA:\s+(-?[\d.]+|-inf|nan) LU"),
        "true_peak_dbtp": field(r"Peak:\s+(-?[\d.]+|-inf|nan) dBFS"),
        "times_s": times,
        "momentary_lufs": moment,
        "short_term_lufs": short,
    }


def _finite(text: str) -> float:
    """FFmpeg prints -inf / nan / -120.7 for silence; all of it is 'below -100'."""
    try:
        value = float(text)
    except ValueError:
        return -150.0
    return value if math.isfinite(value) and value > -100 else -150.0


def loudness(path: Path) -> dict[str, float | None]:
    """EBU R 128 loudness and true peak of any file FFmpeg can decode."""
    full = ebur128(path)
    short = [v for v in full["short_term_lufs"] if v > -100]
    moment = [v for v in full["momentary_lufs"] if v > -100]
    return {
        "integrated_lufs": full["integrated_lufs"],
        "loudness_range_lu": full["loudness_range_lu"],
        "true_peak_dbtp": full["true_peak_dbtp"],
        "short_term_max_lufs": max(short) if short else None,
        "short_term_min_lufs": min(short) if short else None,
        "momentary_max_lufs": max(moment) if moment else None,
    }


def _signal(path: Path, boundaries_s: tuple[float, ...]) -> dict[str, Any]:
    info = sf.info(str(path))
    rate, channels, frames = info.samplerate, info.channels, info.frames
    peak = 0.0
    clipped = 0
    clipped_runs = 0
    sums = np.zeros(channels, np.float64)
    cross = 0.0
    seconds_rms: list[float] = []
    spectrum = np.zeros(_FFT // 2 + 1, np.float64)
    window = np.hanning(_FFT).astype(np.float32)
    previous: np.ndarray[Any, Any] | None = None
    jumps: list[tuple[float, float]] = []
    non_finite = 0
    position = 0
    with sf.SoundFile(str(path)) as handle:
        while True:
            block = handle.read(rate, dtype="float32", always_2d=True)
            if not len(block):
                break
            if not np.isfinite(block).all():
                non_finite += 1
                block = np.nan_to_num(block)
            magnitude = np.abs(block)
            peak = max(peak, float(magnitude.max()))
            over = magnitude >= CLIP_LEVEL
            clipped += int(over.sum())
            for ch in range(channels):
                column = over[:, ch]
                # Three or more consecutive full-scale samples: a flattened peak, not one sample.
                clipped_runs += int((column[2:] & column[1:-1] & column[:-2]).sum())
            sums += (block.astype(np.float64) ** 2).sum(axis=0)
            if channels >= 2:
                cross += float((block[:, 0].astype(np.float64) * block[:, 1]).sum())
            mono = block.mean(axis=1)
            seconds_rms.append(float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))))
            for start in range(0, len(mono) - _FFT + 1, _FFT):
                spectrum += np.abs(np.fft.rfft(mono[start : start + _FFT] * window)) ** 2
            # Sample-to-sample jumps far above the block's own rate of change: click candidates.
            joined = block if previous is None else np.vstack([previous, block])
            diff = np.abs(np.diff(joined, axis=0)).max(axis=1)
            typical = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))
            threshold = max(0.12, 14.0 * typical)
            for index in np.nonzero(diff > threshold)[0][:20]:
                offset = int(index) + (0 if previous is None else -1)
                jumps.append((round((position + offset) / rate, 4), round(float(diff[index]), 4)))
            previous = block[-1:].copy()
            position += len(block)

    total = float(sums.sum())
    rms = math.sqrt(total / max(1, frames * channels))
    silent = [r < 10 ** (SILENCE_DBFS / 20) for r in seconds_rms]
    leading = next((i for i, s in enumerate(silent) if not s), len(silent))
    trailing = next((i for i, s in enumerate(reversed(silent)) if not s), len(silent))
    inner = silent[leading : len(silent) - trailing] if leading + trailing < len(silent) else []
    longest = run = 0
    for s in inner:
        run = run + 1 if s else 0
        longest = max(longest, run)
    freqs = np.fft.rfftfreq(_FFT, 1.0 / rate)
    energy = float(spectrum.sum()) or 1.0
    bands = {
        name: round(100.0 * float(spectrum[(freqs >= lo) & (freqs < hi)].sum()) / energy, 2)
        for name, lo, hi in BANDS
    }
    out: dict[str, Any] = {
        "sample_rate": rate,
        "channels": channels,
        "frames": frames,
        "duration_s": round(frames / rate, 3),
        "subtype": info.subtype,
        "sample_peak_dbfs": _db(peak),
        "rms_dbfs": _db(rms),
        "crest_factor_db": round(_db(peak) - _db(rms), 2) if rms > 0 else None,
        "clipped_samples": clipped,
        "clipped_runs_of_3": clipped_runs,
        "non_finite_blocks": non_finite,
        "silence": {
            "threshold_dbfs": SILENCE_DBFS,
            "leading_s": leading,
            "trailing_s": trailing,
            "internal_silent_s": int(sum(inner)),
            "longest_internal_s": longest,
        },
        "spectral_balance_percent": bands,
        "click_candidates": {"count": len(jumps), "first": jumps[:8]},
    }
    if channels >= 2:
        left, right = math.sqrt(sums[0] / max(1, frames)), math.sqrt(sums[1] / max(1, frames))
        denominator = math.sqrt(sums[0] * sums[1])
        out["stereo"] = {
            "left_rms_dbfs": _db(left),
            "right_rms_dbfs": _db(right),
            "balance_db_left_minus_right": round(_db(left) - _db(right), 2),
            "correlation": round(cross / denominator, 3) if denominator > 0 else None,
        }
    if boundaries_s:
        out["boundaries"] = _boundaries(path, rate, boundaries_s)
    return out


def _boundaries(path: Path, rate: int, times: tuple[float, ...]) -> list[dict[str, float]]:
    """Largest sample-to-sample jump within 20 ms of each given time, against its surroundings."""
    result = []
    with sf.SoundFile(str(path)) as handle:
        for t in times:
            centre = round(t * rate)
            start = max(0, centre - rate // 2)
            handle.seek(min(start, max(0, handle.frames - 1)))
            block = handle.read(rate, dtype="float32", always_2d=True)
            if len(block) < 4:
                continue
            diff = np.abs(np.diff(block, axis=0)).max(axis=1)
            near = slice(max(0, centre - start - rate // 50), centre - start + rate // 50)
            around = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))) or 1e-9
            jump = float(diff[near].max()) if diff[near].size else 0.0
            result.append(
                {
                    "time_s": round(t, 3),
                    "max_jump": round(jump, 5),
                    "ratio_to_surroundings": round(jump / around, 1),
                }
            )
    return result


def analyze(path: Path, boundaries_s: tuple[float, ...] = ()) -> dict[str, Any]:
    """Everything measured about one audio file. Lossy files are decoded by FFmpeg first."""
    loud = loudness(path)
    decoded = path
    scratch: tempfile.TemporaryDirectory[str] | None = None
    if path.suffix.lower() not in (".wav", ".flac"):
        # Decoded outside the source's folder: references are read-only and may not be ours.
        scratch = tempfile.TemporaryDirectory(prefix="xsample-measure-")
        temporary = Path(scratch.name) / "decoded.wav"
        _run(["-y", "-i", str(path), "-map", "0:a:0", "-c:a", "pcm_f32le", str(temporary)])
        decoded = temporary
    try:
        report = _signal(decoded, boundaries_s)
    finally:
        if scratch is not None:
            scratch.cleanup()
    report["file"] = path.name
    report["bytes"] = path.stat().st_size
    report["loudness"] = loud
    integrated, true_peak = loud["integrated_lufs"], loud["true_peak_dbtp"]
    report["peak_to_loudness_db"] = (
        round(true_peak - integrated, 2)
        if integrated is not None and true_peak is not None
        else None
    )
    return report


def master(
    src: Path,
    dst: Path,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
    max_limiting_db: float = 3.0,
) -> dict[str, Any]:
    """Write a 24-bit master of `src`: gain to the loudness target under a true-peak ceiling.

    `max_limiting_db` bounds how far peaks may be pushed into the limiter. If the target needs
    more, the gain is reduced until it does not, so dynamics are kept and the master is
    quieter than the target.
    """
    before = loudness(src)
    integrated, peak = before["integrated_lufs"], before["true_peak_dbtp"]
    if integrated is None or peak is None:
        raise AudioError("The mix is silent; there is nothing to master")
    rate = sf.info(str(src)).samplerate
    gain = target_lufs - integrated
    overshoot = peak + gain - ceiling_dbtp
    reduced = overshoot > max_limiting_db
    if reduced:
        gain -= overshoot - max_limiting_db
    limit = ceiling_dbtp - 0.1
    attempts = []
    after: dict[str, float | None] = {}
    for _ in range(6):
        over = peak + gain - ceiling_dbtp
        filters = [f"volume={gain:.3f}dB"]
        if over > 0:
            filters += [
                "aresample=192000",
                f"alimiter=limit={10 ** (limit / 20):.5f}:attack=5:release=120:level=0:asc=1",
                f"aresample={rate}",
            ]
        _run(["-y", "-i", str(src), "-af", ",".join(filters), "-c:a", "pcm_s24le", str(dst)])
        after = loudness(dst)
        out_peak, out_loud = after["true_peak_dbtp"], after["integrated_lufs"]
        attempts.append({"gain_db": round(gain, 2), "limit_dbfs": round(limit, 2), **after})
        if out_peak is None or out_loud is None:
            raise AudioError("Mastering produced silence")
        if out_peak > ceiling_dbtp:
            limit -= out_peak - ceiling_dbtp + 0.05
            if over <= 0:  # plain gain overshot through rounding: back the gain off
                gain -= out_peak - ceiling_dbtp + 0.05
            continue
        # The limiter takes a little loudness away; make it up once if the budget allows.
        short = target_lufs - out_loud
        room = max_limiting_db - max(0.0, over)
        if not reduced and short > 0.3 and room > 0.2 and len(attempts) < 4:
            gain += min(short, room)
            continue
        break
    else:
        raise AudioError("The limiter could not hold the true-peak ceiling")
    return {
        "source": src.name,
        "file": dst.name,
        "target_lufs": target_lufs,
        "ceiling_dbtp": ceiling_dbtp,
        "max_limiting_db": max_limiting_db,
        "before": before,
        "after": after,
        "gain_db": round(gain, 2),
        "peaks_pushed_into_limiter_db": round(max(0.0, peak + gain - ceiling_dbtp), 2),
        "limiter_used": peak + gain - ceiling_dbtp > 0,
        "target_lowered_to_keep_dynamics": reduced,
        "chain": "gain, then (only if needed) 4x oversampled look-ahead limiter; "
        "no compression, no equalisation; 24-bit PCM",
        "attempts": attempts,
    }
