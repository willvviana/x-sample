"""Phase 4B: why does a vocal sound doubled or echo-like? Measurements on existing stems.

    uv run python tools/diagnose_vocals.py --project <folder> --out <report.json>
        [--lead "Lead vocal"] [--harmony "Harmonies"]

Reads the project's own source files (nothing is modified) and measures, for the lead and the
harmony stems and the instrumental backing (the other tracks summed):

- stereo: correlation of left and right and the lag between them (a model or effect that
  writes a voice a few ms apart in each channel sounds doubled);
- echo inside one stem: peaks of the autocorrelation of the stem's own waveform and of its
  energy envelope at 20-600 ms (a discrete echo or a slap-back shows as a peak there), and the
  energy decay after phrase ends (reverb tail);
- lead against harmonies: where both are voiced, the interval between them (unison within half
  a semitone, octave, third, ...), the onset lag of the envelopes in 2 s windows (two voices
  singing the same line tens of ms apart is the classic flam/doubling sound), and the waveform
  correlation;
- bleed: how much of the backing is in each vocal stem (correlation, low-frequency energy);
- the track and clip layout (duplicated clips, effects, gains) from the manifest.

These are numbers, not a listening judgement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.generation import vocals


def mono16(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    stereo = audio.T
    return stereo, vocals.resample(stereo.mean(axis=0), rate, 16000).astype(np.float32), rate


def lag_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (samples, b later than a when positive) and normalised peak correlation."""
    n = len(a) + len(b)
    spec = np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n))
    cc = np.fft.irfft(spec, n)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    norm = float(np.sqrt(np.sum(a.astype(np.float64) ** 2) * np.sum(b.astype(np.float64) ** 2)))
    i = int(np.argmax(np.abs(cc)))
    return i - max_lag, float(cc[i] / norm) if norm else 0.0


def stereo(audio: np.ndarray, rate: int) -> dict[str, Any]:
    if audio.shape[0] < 2:
        return {"channels": 1}
    left, right = audio[0], audio[1]
    voiced = np.abs(audio.mean(axis=0)) > 1e-4
    lag, peak = lag_xcorr(left[voiced], right[voiced], int(0.05 * rate))
    side = float(np.sqrt(np.mean(((left - right) / 2) ** 2)))
    mid = float(np.sqrt(np.mean(((left + right) / 2) ** 2)))
    return {
        "lr_correlation_at_0": round(float(np.corrcoef(left[voiced], right[voiced])[0, 1]), 3),
        "lr_best_lag_ms": round(1000 * lag / rate, 2),
        "lr_best_correlation": round(peak, 3),
        "side_to_mid_db": round(20 * np.log10(max(side, 1e-9) / max(mid, 1e-9)), 1),
    }


def envelope(x: np.ndarray, rate: int, hop_s: float = 0.005) -> np.ndarray:
    hop = int(hop_s * rate)
    n = len(x) // hop
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))


def echo(x: np.ndarray, rate: int, ranges: list[tuple[float, float]]) -> dict[str, Any]:
    """Autocorrelation peaks at 20-600 ms inside the sung ranges, waveform and envelope."""
    seg = np.concatenate([x[int(a * rate) : int(b * rate)] for a, b in ranges])
    out: dict[str, Any] = {}
    # Waveform autocorrelation: a discrete echo gives a peak at its delay; pitch periods are
    # below 20 ms, so they do not count.
    n = 2 * len(seg)
    ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n)) ** 2, n)[: int(0.6 * rate)]
    ac /= ac[0]
    lo = int(0.02 * rate)
    i = int(np.argmax(ac[lo:])) + lo
    out["wave_ac_peak"] = {"lag_ms": round(1000 * i / rate, 1), "value": round(float(ac[i]), 3)}
    # Envelope (log energy, 5 ms hops) autocorrelation of its rises: repeated attacks.
    env = np.log1p(1000 * envelope(seg, rate))
    flux = np.maximum(0, np.diff(env))
    flux -= flux.mean()
    m = 2 * len(flux)
    fac = np.fft.irfft(np.abs(np.fft.rfft(flux, m)) ** 2, m)[: int(0.6 / 0.005)]
    fac /= fac[0]
    peaks = []
    for k in range(4, len(fac) - 1):
        if fac[k] > fac[k - 1] and fac[k] >= fac[k + 1] and fac[k] > 0.15:
            peaks.append({"lag_ms": k * 5, "value": round(float(fac[k]), 3)})
    out["attack_ac_peaks"] = sorted(peaks, key=lambda p: -p["value"])[:5]
    return out


def tails(x: np.ndarray, rate: int) -> dict[str, Any]:
    """After each phrase end (energy falls from voice to 20 dB below for >= 300 ms): how
    long the energy takes to drop 30 dB from its level at the end (a dry voice: < 0.2 s)."""
    env = 20 * np.log10(envelope(x, rate, 0.01) + 1e-9)
    loud = np.percentile(env[env > -80], 90) if np.any(env > -80) else -80
    decays = []
    i = 0
    while i < len(env) - 60:
        if env[i] > loud - 12 and env[i + 1] < env[i]:
            j = i
            while j < len(env) - 1 and env[j + 1] <= env[j] + 1.0 and env[j] > env[i] - 30:
                j += 1
            if env[j] <= env[i] - 30 and np.all(env[j : j + 30] < env[i] - 20):
                decays.append((j - i) * 0.01)
                i = j + 30
                continue
        i += 1
    return {
        "phrase_ends": len(decays),
        "median_30db_decay_s": round(float(np.median(decays)), 2) if decays else None,
        "max_30db_decay_s": round(float(np.max(decays)), 2) if decays else None,
    }


def pitch(x16: np.ndarray) -> np.ndarray:
    f0 = vocals.yin(x16, 16000)
    out = np.full(len(f0), np.nan)
    out[f0 > 0] = 69 + 12 * np.log2(f0[f0 > 0] / 440)
    return out


def intervals(lead: np.ndarray, harm: np.ndarray) -> dict[str, Any]:
    n = min(len(lead), len(harm))
    both = np.isfinite(lead[:n]) & np.isfinite(harm[:n])
    if both.sum() < 20:
        return {"both_voiced_s": round(both.sum() * 0.01, 2)}
    d = harm[:n][both] - lead[:n][both]
    r = np.round(d)
    names = {0: "unison", 12: "octave above", -12: "octave below", 3: "minor 3rd above",
             4: "major 3rd above", -3: "minor 3rd below", -4: "major 3rd below",
             7: "5th above", -5: "4th below", 5: "4th above", -7: "5th below"}  # fmt: skip
    counts: dict[str, float] = {}
    for v in np.unique(r):
        counts[names.get(int(v), f"{int(v):+d} st")] = round(float((r == v).mean()), 3)
    return {
        "both_voiced_s": round(both.sum() * 0.01, 2),
        "lead_voiced_s": round(np.isfinite(lead).sum() * 0.01, 2),
        "harmony_voiced_s": round(np.isfinite(harm).sum() * 0.01, 2),
        "unison_within_half_semitone": round(float((np.abs(d) < 0.5).mean()), 3),
        "unison_or_octave": round(float((np.abs(d - 12 * np.round(d / 12)) < 0.5).mean()), 3),
        "median_abs_cents_when_unison": round(float(np.median(np.abs(d[np.abs(d) < 0.5]) * 100)), 1)
        if np.any(np.abs(d) < 0.5)
        else None,
        "intervals": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:8]),
    }


def onset_lags(a: np.ndarray, b: np.ndarray, rate: int, ranges: list[tuple[float, float]]
               ) -> dict[str, Any]:  # fmt: skip
    """Envelope lag of b after a in 2 s windows where both are active (5 ms resolution)."""
    ea, eb = np.log1p(1000 * envelope(a, rate)), np.log1p(1000 * envelope(b, rate))
    fa, fb = np.maximum(0, np.diff(ea)), np.maximum(0, np.diff(eb))
    lags, corrs = [], []
    for start, end in ranges:
        t = start
        while t + 2 <= end:
            i, j = int(t / 0.005), int((t + 2) / 0.005)
            x, y = fa[i:j] - fa[i:j].mean(), fb[i:j] - fb[i:j].mean()
            if x.std() > 0 and y.std() > 0:
                lag, c = lag_xcorr(x, y, 40)
                if c > 0.3:
                    lags.append(lag * 5)
                    corrs.append(c)
            t += 1.0
    if not lags:
        return {"windows": 0}
    arr = np.array(lags)
    return {
        "windows_with_shared_attacks": len(lags),
        "median_lag_ms": float(np.median(arr)),
        "abs_lag_ms_p25_p50_p75": [float(v) for v in np.percentile(np.abs(arr), [25, 50, 75])],
        "lags_between_10_and_80_ms": round(
            float(((np.abs(arr) >= 10) & (np.abs(arr) <= 80)).mean()), 3
        ),
        "median_attack_correlation": round(float(np.median(corrs)), 3),
    }


def bleed(voice: np.ndarray, back: np.ndarray, rate: int,
          ranges: list[tuple[float, float]]) -> dict[str, Any]:  # fmt: skip
    seg_v = np.concatenate([voice[int(a * rate) : int(b * rate)] for a, b in ranges])
    seg_b = np.concatenate([back[int(a * rate) : int(b * rate)] for a, b in ranges])
    n = min(len(seg_v), len(seg_b))
    seg_v, seg_b = seg_v[:n], seg_b[:n]
    spec = np.abs(np.fft.rfft(seg_v)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / rate)
    low = float(spec[freqs < 100].sum() / max(spec.sum(), 1e-12))
    _, c = lag_xcorr(seg_b, seg_v, int(0.05 * rate))
    return {"correlation_with_backing": round(c, 3), "energy_below_100hz": round(low, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lead", default="Lead vocal")
    ap.add_argument("--harmony", default="Harmonies")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more stems (raw takes)")
    args = ap.parse_args()
    manifest = json.loads((args.project / "project.json").read_text("utf-8"))
    sources = {s["id"]: args.project / s["stored_path"] for s in manifest["sources"]}
    tracks = {t["id"]: t for t in manifest["tracks"]}
    layout = []
    by_name: dict[str, list[Path]] = {}
    for c in manifest["clips"]:
        t = tracks[c["track_id"]]
        layout.append({"track": t["name"], "clip": c["id"], "start": c["timeline_start"],
                       "duration": c["duration"], "gain": c["gain"], "track_gain": t["gain"],
                       "muted": t["muted"], "effects": t["effects"]})  # fmt: skip
        by_name.setdefault(t["name"], []).append(sources[c["source_id"]])
    counts = {k: len(v) for k, v in by_name.items()}
    report: dict[str, Any] = {"layout": layout, "clips_per_track": counts}

    lead_path, harm_path = by_name[args.lead][0], by_name.get(args.harmony, [None])[0]
    ranges = [(8.957, 45.583)]
    lyr = manifest.get("lyrics")
    report["lyrics_present"] = bool(lyr)
    backing = None
    rate = 48000
    for name, paths in by_name.items():
        if name in (args.lead, args.harmony):
            continue
        a, r = sf.read(paths[0], dtype="float32", always_2d=True)
        rate = r
        backing = a.T if backing is None else backing + a.T
    assert backing is not None
    back_mono = backing.mean(axis=0)

    stems: dict[str, Path] = {"lead": lead_path}
    if harm_path is not None:
        stems["harmony"] = harm_path
    for p in args.extra:
        stems[p.stem if p.stem != "take" else p.parent.name] = p
    per: dict[str, Any] = {}
    pitches: dict[str, np.ndarray] = {}
    monos: dict[str, np.ndarray] = {}
    for key, path in stems.items():
        audio, x16, r = mono16(path)
        m = audio.mean(axis=0)
        monos[key] = m
        pitches[key] = pitch(x16)
        per[key] = {
            "file": str(path),
            "peak_dbfs": round(20 * np.log10(float(np.abs(audio).max()) + 1e-12), 1),
            "stereo": stereo(audio, r),
            "echo": echo(m, r, ranges),
            "tails": tails(m, r),
            "bleed": bleed(m, back_mono, r, ranges),
        }
    per["backing"] = {"echo": echo(back_mono, rate, ranges), "stereo": stereo(backing, rate)}
    report["stems"] = per
    if "harmony" in stems:
        lag, corr = lag_xcorr(monos["lead"], monos["harmony"], int(0.1 * rate))
        report["lead_vs_harmony"] = {
            "pitch": intervals(pitches["lead"], pitches["harmony"]),
            "attacks": onset_lags(monos["lead"], monos["harmony"], rate, ranges),
            "waveform": {"lag_ms": round(1000 * lag / rate, 2), "correlation": round(corr, 3)},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "layout"}, indent=1))


if __name__ == "__main__":
    main()
