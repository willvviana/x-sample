"""Reference recordings: production measurements, and how a mix compares with them (ADR-0031).

A reference is a listening and production guide. It is only read (decoded into a scratch
folder, never next to the original), never mixed into a song, never uploaded and never used to
train anything. What is compared are production characteristics - loudness, dynamics,
spectral balance, stereo image, and the lead-to-band balance where stems exist - never melody,
words or sound.

Vocal-to-band balance needs the vocal on its own. X-Sample has it for its own songs (the lead
is a track); for a finished reference it is only measured when the owner supplies a matching
vocal stem, otherwise it is reported as unavailable: there is no commercially usable stem
separation (docs/SEPARATION_LICENSES.md) and the number is not guessed.

These are measurements. They say nothing about how either piece sounds.
"""

from __future__ import annotations

import math
import statistics
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio import mastering

MEASURES_VERSION = 1
_FFT = 8192
# Stereo width is reported per band: low end that is wide in a reference is rare, and that is
# where a mix's width usually goes wrong.
WIDTH_BANDS: tuple[tuple[str, float, float], ...] = (
    ("below_120_hz", 20.0, 120.0),
    ("120_hz_to_2_khz", 120.0, 2000.0),
    ("above_2_khz", 2000.0, 20000.0),
)
# Short-term loudness below integrated - 20 LU is silence/fade by the R 128 relative gate.
_GATE_LU = 20.0
# A lead frame is "sung" when its momentary loudness is within this of the lead's own
# integrated loudness; quieter frames are breaths, tails and gate leakage.
_SUNG_LU = 12.0


def _r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values), q)) if len(values) else None


def decode(path: Path, work_dir: Path) -> Path:
    """Float WAV of the first audio stream (album art and other streams ignored)."""
    out = work_dir / "decoded.wav"
    mastering._run(["-y", "-i", str(path), "-map", "0:a:0", "-c:a", "pcm_f32le", str(out)])
    return out


def stereo_image(wav: Path) -> dict[str, Any]:
    """Side-to-mid energy and L/R correlation, overall and per band (block FFT, streamed)."""
    info = sf.info(str(wav))
    if info.channels < 2:
        return {"channels": info.channels, "mono": True}
    freqs = np.fft.rfftfreq(_FFT, 1.0 / info.samplerate)
    masks = {name: (freqs >= lo) & (freqs < hi) for name, lo, hi in WIDTH_BANDS}
    acc = {name: np.zeros(4) for name in masks}  # |L|^2, |R|^2, Re(L R*), |S|^2 (|M|^2 below)
    mid = {name: 0.0 for name in masks}
    window = np.hanning(_FFT)
    with sf.SoundFile(str(wav)) as handle:
        for block in handle.blocks(blocksize=_FFT, dtype="float64", always_2d=True):
            if len(block) < _FFT:
                break
            left = np.fft.rfft(block[:, 0] * window)
            right = np.fft.rfft(block[:, 1] * window)
            for name, mask in masks.items():
                lb, rb = left[mask], right[mask]
                acc[name] += (
                    float(np.sum(np.abs(lb) ** 2)),
                    float(np.sum(np.abs(rb) ** 2)),
                    float(np.sum((lb * np.conj(rb)).real)),
                    float(np.sum(np.abs((lb - rb) / 2) ** 2)),
                )
                mid[name] += float(np.sum(np.abs((lb + rb) / 2) ** 2))
    bands: dict[str, Any] = {}
    for name, (ll, rr, lr, ss) in acc.items():
        mm = mid[name]
        bands[name] = {
            "correlation": _r(lr / math.sqrt(ll * rr), 3) if ll > 0 and rr > 0 else None,
            "side_to_mid_db": _r(10 * math.log10(ss / mm), 1) if ss > 0 and mm > 0 else None,
        }
    total_side = sum(a[3] for a in acc.values())
    total_mid = sum(mid.values())
    return {
        "side_to_mid_db": _r(10 * math.log10(total_side / total_mid), 1)
        if total_side > 0 and total_mid > 0
        else None,
        "bands": bands,
    }


def loudness_profile(ebu: dict[str, Any]) -> dict[str, Any]:
    """Integrated, range, true peak, and the distribution of short-term loudness while playing."""
    integrated = ebu["integrated_lufs"]
    short = [v for v in ebu["short_term_lufs"] if v > -100]
    moment = [v for v in ebu["momentary_lufs"] if v > -100]
    if integrated is not None:
        short = [v for v in short if v > integrated - _GATE_LU]
    p10, p50, p95 = (_percentile(short, q) for q in (10, 50, 95))
    return {
        "integrated_lufs": integrated,
        "loudness_range_lu": ebu["loudness_range_lu"],
        "true_peak_dbtp": ebu["true_peak_dbtp"],
        "momentary_max_lufs": _r(max(moment)) if moment else None,
        "short_term_max_lufs": _r(max(short)) if short else None,
        "short_term_p10_lufs": _r(p10),
        "short_term_median_lufs": _r(p50),
        "short_term_p95_lufs": _r(p95),
        "short_term_spread_lu": _r(p95 - p10) if p95 is not None and p10 is not None else None,
    }


def measure(path: Path, work_dir: Path | None = None) -> dict[str, Any]:
    """Production measurements of one file. `path` is only read."""
    ebu = mastering.ebur128(path)
    loud = loudness_profile(ebu)
    with tempfile.TemporaryDirectory(prefix="xsample-ref-", dir=work_dir) as scratch:
        wav = path if path.suffix.lower() in (".wav", ".flac") else decode(path, Path(scratch))
        signal = mastering._signal(wav, ())
        stereo = stereo_image(wav)
    bands = signal["spectral_balance_percent"]
    low = bands["sub_below_40_hz"] + bands["bass_40_120_hz"]
    tp, integrated = loud["true_peak_dbtp"], loud["integrated_lufs"]
    return {
        "measures_version": MEASURES_VERSION,
        "file": path.name,
        "format": {
            "sample_rate": signal["sample_rate"],
            "channels": signal["channels"],
            "duration_s": signal["duration_s"],
            "decoded_from": path.suffix.lower().lstrip("."),
        },
        "loudness": loud,
        "dynamics": {
            "sample_peak_dbfs": signal["sample_peak_dbfs"],
            "rms_dbfs": signal["rms_dbfs"],
            "crest_factor_db": signal["crest_factor_db"],
            # Peak-to-loudness ratio: how much limiting reaching a loudness target would take.
            "plr_db": _r(tp - integrated) if tp is not None and integrated is not None else None,
            "psr_db": _r(tp - loud["short_term_max_lufs"])
            if tp is not None and loud["short_term_max_lufs"] is not None
            else None,
            "clipped_samples": signal["clipped_samples"],
            "clipped_runs_of_3": signal["clipped_runs_of_3"],
        },
        "spectrum": {
            "balance_percent": bands,
            "low_below_120_hz_percent": round(low, 2),
            "low_to_mid_db": _r(10 * math.log10(low / bands["mid_250_4000_hz"]), 1)
            if low > 0 and bands["mid_250_4000_hz"] > 0
            else None,
            "high_to_mid_db": _r(
                10 * math.log10(bands["high_above_4000_hz"] / bands["mid_250_4000_hz"]), 1
            )
            if bands["high_above_4000_hz"] > 0 and bands["mid_250_4000_hz"] > 0
            else None,
        },
        "stereo": {**stereo, "correlation": (signal.get("stereo") or {}).get("correlation")},
        "silence": signal["silence"],
    }


def _phrases(times: list[float], active: list[bool], gap_s: float = 0.3) -> list[tuple[int, int]]:
    """Index ranges of sung phrases: active runs, joined across gaps shorter than `gap_s`,
    kept when at least 0.8 s long (shorter runs are pickups, breaths or leakage)."""
    step = (times[1] - times[0]) if len(times) > 1 else 0.1
    runs: list[list[int]] = []
    for i, on in enumerate(active):
        if not on:
            continue
        if runs and (i - runs[-1][1]) * step <= gap_s:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [(a, b) for a, b in runs if (b - a + 1) * step >= 0.8]


def vocal_balance(lead: Path, band: Path) -> dict[str, Any]:
    """Lead-to-band balance from separate stems rendered at their mix levels.

    Momentary (400 ms) loudness of both, compared only where the lead sings, so instrumental
    introductions do not pull the number down. Phrase loudness is the median momentary
    loudness inside each sung phrase; its spread is how even the lead is.
    """
    a, b = mastering.ebur128(lead), mastering.ebur128(band)
    n = min(len(a["momentary_lufs"]), len(b["momentary_lufs"]))
    lead_m, band_m, times = a["momentary_lufs"][:n], b["momentary_lufs"][:n], a["times_s"][:n]
    lead_i = a["integrated_lufs"]
    if lead_i is None or n == 0:
        return {"available": False, "reason": "the lead is silent"}
    active = [v > lead_i - _SUNG_LU for v in lead_m]
    diffs = [lm - bm for lm, bm, on in zip(lead_m, band_m, active, strict=True) if on]
    phrases = _phrases(times, active)
    phrase_level = [statistics.median(lead_m[i : j + 1]) for i, j in phrases]
    phrase_ratio = [
        statistics.median([lead_m[k] - band_m[k] for k in range(i, j + 1)]) for i, j in phrases
    ]
    return {
        "available": True,
        "method": "stems: momentary loudness (EBU R 128, 400 ms) where the lead sings",
        "lead_integrated_lufs": lead_i,
        "band_integrated_lufs": b["integrated_lufs"],
        "lead_minus_band_integrated_lu": _r(lead_i - b["integrated_lufs"])
        if b["integrated_lufs"] is not None
        else None,
        "sung_seconds": round(sum(active) * 0.1, 1),
        "lead_minus_band_while_singing_lu": {
            "median": _r(_percentile(diffs, 50)),
            "p10": _r(_percentile(diffs, 10)),
            "p90": _r(_percentile(diffs, 90)),
        },
        "phrases": [
            {
                "start_s": round(times[i], 1),
                "end_s": round(times[j], 1),
                "lead_lufs": _r(level),
                "lead_minus_band_lu": _r(ratio),
            }
            for (i, j), level, ratio in zip(phrases, phrase_level, phrase_ratio, strict=True)
        ],
        "phrase_level_spread_lu": _r(max(phrase_level) - min(phrase_level))
        if phrase_level
        else None,
        "phrase_level_stdev_lu": _r(statistics.pstdev(phrase_level))
        if len(phrase_level) > 1
        else None,
    }


# --- comparison -------------------------------------------------------------------------------
TRUE_PEAK_CEILING_DBTP = -1.0
MAX_LIMITING_DB = 3.0  # mastering.master's default: peaks pushed into the limiter at most this
LEAD_BALANCE_TOLERANCE_LU = 2.0
# Lead to band while singing that the suggestions aim at: the same convention new vocal takes
# are ridden to (vocals.LEAD_LEVEL_LU). Not a measurement of any reference.
LEAD_TARGET_LU = -1.5

ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("Integrated loudness", "loudness", "integrated_lufs", "LUFS"),
    ("Loudness range", "loudness", "loudness_range_lu", "LU"),
    ("Short-term spread (p95 - p10)", "loudness", "short_term_spread_lu", "LU"),
    ("True peak", "loudness", "true_peak_dbtp", "dBTP"),
    ("Peak to loudness (PLR)", "dynamics", "plr_db", "dB"),
    ("Crest factor", "dynamics", "crest_factor_db", "dB"),
    ("Low end (< 120 Hz) to mids", "spectrum", "low_to_mid_db", "dB"),
    ("Highs (> 4 kHz) to mids", "spectrum", "high_to_mid_db", "dB"),
    ("Side to mid (stereo width)", "stereo", "side_to_mid_db", "dB"),
    ("L/R correlation", "stereo", "correlation", ""),
)


def _get(report: dict[str, Any], section: str, key: str) -> float | None:
    value = (report.get(section) or {}).get(key)
    return float(value) if isinstance(value, int | float) else None


def _loudness_suggestions(mix: dict[str, Any], ref: dict[str, Any]) -> list[dict[str, Any]]:
    mix_i, ref_i = (
        _get(mix, "loudness", "integrated_lufs"),
        _get(ref, "loudness", "integrated_lufs"),
    )
    mix_plr, ref_plr = _get(mix, "dynamics", "plr_db"), _get(ref, "dynamics", "plr_db")
    if mix_i is None or ref_i is None or mix_plr is None:
        return []
    # What a master to the reference's loudness can reach under the ceiling and the limiter
    # budget (mastering.master lowers the target rather than limit harder).
    reachable = TRUE_PEAK_CEILING_DBTP + MAX_LIMITING_DB - mix_plr
    target = round(min(ref_i, -9.0), 1)
    text = (
        f"Export mastered at {target} LUFS (the reference measures {ref_i} LUFS; the mix is "
        f"{mix_i} LUFS before mastering)."
    )
    if reachable < target - 0.3:
        text += (
            f" With the mix's peaks (PLR {mix_plr} dB) the master stops near {reachable:.1f} "
            "LUFS under the -1 dBTP ceiling without limiting more than 3 dB; reduce the peaks "
            "first."
        )
    out = [
        {
            "id": "master_target",
            "kind": "export_master",
            "text": text,
            "master_lufs": target,
            "reachable_lufs": round(reachable, 1),
        }
    ]
    if ref_plr is not None and mix_plr - ref_plr > 2.0 and reachable < target - 0.3:
        out.append(
            {
                "id": "peaks",
                "kind": "advice",
                "text": (
                    f"The mix's peaks stand {mix_plr - ref_plr:.1f} dB further above its "
                    f"loudness than the reference's (PLR {mix_plr} vs {ref_plr} dB). Lower or "
                    "gently compress the track whose hits make the peaks (often drums or piano "
                    "attacks); normalising alone cannot fix this."
                ),
            }
        )
    return out


def _balance_suggestions(
    balance: dict[str, Any] | None, lead_tracks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not balance or not balance.get("available"):
        return []
    out: list[dict[str, Any]] = []
    median = (balance.get("lead_minus_band_while_singing_lu") or {}).get("median")
    if isinstance(median, int | float) and lead_tracks:
        delta = round(LEAD_TARGET_LU - median, 1)
        if abs(delta) > LEAD_BALANCE_TOLERANCE_LU:
            track = lead_tracks[0]
            gain = round(float(track["gain"]) * 10 ** (delta / 20), 3)
            out.append(
                {
                    "id": "lead_level",
                    "kind": "track_gain",
                    "track_id": track["id"],
                    "gain": max(0.0, min(4.0, gain)),
                    "text": (
                        f"The lead sits {median} LU from the band while singing; "
                        f"{'raise' if delta > 0 else 'lower'} '{track['name']}' by {abs(delta)} "
                        f"dB to bring it to about {LEAD_TARGET_LU} LU (a mixing convention: the "
                        "reference's own vocal level cannot be measured without its vocal stem)."
                    ),
                }
            )
    offsets = [
        p["lead_minus_band_lu"]
        for p in balance.get("phrases", [])
        if isinstance(p.get("lead_minus_band_lu"), int | float)
    ]
    if len(offsets) > 1 and max(offsets) - min(offsets) > 4.0:
        out.append(
            {
                "id": "lead_uneven",
                "kind": "advice",
                "text": (
                    f"The lead's distance from the band changes by "
                    f"{max(offsets) - min(offsets):.1f} LU between phrases: it does not follow "
                    "the arrangement. New vocal takes are ridden phrase by phrase; an older take "
                    "can be sung again."
                ),
            }
        )
    return out


def _tone_suggestions(mix: dict[str, Any], ref: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, label, limit in (
        ("low_to_mid_db", "low end", 3.0),
        ("high_to_mid_db", "high end", 4.0),
    ):
        a, b = _get(mix, "spectrum", key), _get(ref, "spectrum", key)
        if a is not None and b is not None and abs(a - b) > limit:
            out.append(
                {
                    "id": key,
                    "kind": "advice",
                    "text": (
                        f"The mix has {'more' if a > b else 'less'} {label} than the reference "
                        f"({a - b:+.1f} dB relative to the mids). An equaliser on the band "
                        "tracks can move it; the reference's genre may simply differ."
                    ),
                }
            )
    a, b = _get(mix, "stereo", "side_to_mid_db"), _get(ref, "stereo", "side_to_mid_db")
    if a is not None and b is not None and abs(a - b) > 4.0:
        out.append(
            {
                "id": "width",
                "kind": "advice",
                "text": (
                    f"The mix is {'wider' if a > b else 'narrower'} than the reference (side to "
                    f"mid {a} vs {b} dB). Pan the band tracks to change it; artificial widening "
                    "is not offered."
                ),
            }
        )
    return out


def compare(
    mix: dict[str, Any],
    ref: dict[str, Any],
    balance: dict[str, Any] | None,
    lead_tracks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Side-by-side measurements and suggested changes. Nothing is applied here: a suggestion
    that changes the project is an action the user confirms (a track gain, an export target),
    so its undo and persistence are the project's own."""
    rows = []
    for label, section, key, unit in ROWS:
        a, b = _get(mix, section, key), _get(ref, section, key)
        diff = _r(a - b) if a is not None and b is not None else None
        rows.append({"label": label, "unit": unit, "mix": a, "reference": b, "difference": diff})
    mix_i, ref_i = (
        _get(mix, "loudness", "integrated_lufs"),
        _get(ref, "loudness", "integrated_lufs"),
    )
    return {
        "rows": rows,
        "suggestions": _loudness_suggestions(mix, ref)
        + _balance_suggestions(balance, lead_tracks)
        + _tone_suggestions(mix, ref),
        "vocal_balance": balance or {"available": False, "reason": "no lead vocal track"},
        "reference_vocal_balance": {
            "available": False,
            "reason": "a finished recording's vocal cannot be measured without its vocal stem "
            "(no commercially usable separation is installed)",
        },
        # Gain that plays the reference at the mix's integrated loudness (A/B).
        "playback_gain_db": _r(mix_i - ref_i) if mix_i is not None and ref_i is not None else None,
        "needs_listening": [
            "how natural the voice sounds",
            "whether the words are clear",
            "whether the balance suits the genre",
            "harmonies",
            "timing feel",
        ],
    }
