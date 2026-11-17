"""Vocal-first mix and its measurements (Phase 5C, ADR-0034).

`step_back` gives an instrument stem a smooth, phrase-following automation while the singer
sings: a small broadband dip and a deeper dip of the presence band (1.5-4.5 kHz, where the
words' consonants and the voice's brightness are heard), each ramping in over 0.25 s from
just before the phrase and out after it. Outside the phrases the stem is untouched. It is not
compression: the amount is fixed per phrase, only the phrase map moves it. Processed block by
block with a linear-phase band filter (memory does not grow with the length of the piece).

`masking` and `collisions` are indicators, not a verdict: how often, during sung phrases, the
accompaniment's energy in a band is at or above the voice's (from the stems), and how many
instrument notes sit in the voice's register or double a sung pitch (from the notes). They
locate competition; listening decides whether it is heard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.generation.phrase_map import PhraseMap

BAND_HZ = (1500.0, 4500.0)
TAPS = 511
RAMP_S = 0.25
LEAD_S = 0.15  # the dip starts this much before the singer
RELEASE_S = 0.2
BLOCK_S = 10.0


def _bandpass(rate: int) -> np.ndarray:
    lo, hi = BAND_HZ[0] / rate, BAND_HZ[1] / rate
    n = np.arange(TAPS) - (TAPS - 1) / 2
    h = 2 * hi * np.sinc(2 * hi * n) - 2 * lo * np.sinc(2 * lo * n)
    out: np.ndarray = h * np.blackman(TAPS)
    return out


def envelope(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """0 outside phrases, 1 inside, raised-cosine ramps of RAMP_S around each phrase."""
    env = np.zeros(len(t))
    for a, b in spans:
        a0, b0 = a - LEAD_S - RAMP_S, b + RELEASE_S
        inside = (t >= a0 + RAMP_S) & (t <= b0)
        env[inside] = 1.0
        up = (t >= a0) & (t < a0 + RAMP_S)
        env[up] = np.maximum(env[up], 0.5 - 0.5 * np.cos(np.pi * (t[up] - a0) / RAMP_S))
        down = (t > b0) & (t < b0 + RAMP_S)
        env[down] = np.maximum(env[down], 0.5 + 0.5 * np.cos(np.pi * (t[down] - b0) / RAMP_S))
    return env


def step_back(src: Path, dst: Path, spans: list[tuple[float, float]], broadband_db: float,
              presence_db: float) -> dict[str, Any]:  # fmt: skip
    """Write `src` with the phrase-following dips; returns the settings used."""
    info = sf.info(src)
    rate, n = info.samplerate, info.frames
    kernel = _bandpass(rate)
    half = (TAPS - 1) // 2
    block = int(BLOCK_S * rate)
    g_floor = 10 ** (-broadband_db / 20)
    p_floor = 10 ** (-presence_db / 20)
    with sf.SoundFile(dst, "w", rate, info.channels, subtype="FLOAT") as out:
        for s in range(0, n, block):
            e = min(n, s + block)
            a, b = max(0, s - half), min(n, e + half)
            x, _ = sf.read(src, start=a, stop=b, dtype="float64", always_2d=True)
            x = np.vstack([np.zeros((half - (s - a), x.shape[1])), x,
                           np.zeros((half - (b - e), x.shape[1]))])  # fmt: skip
            band = np.stack([np.convolve(x[:, c], kernel, mode="valid")
                             for c in range(x.shape[1])], axis=1)  # fmt: skip
            dry = x[half : half + (e - s)]
            t = (np.arange(s, e) + 0.5) / rate
            env = envelope(t, spans)[:, None]
            presence = 1.0 - env * (1.0 - p_floor)  # gain of the band
            y = (dry - band * (1.0 - presence)) * (1.0 - env * (1.0 - g_floor))
            out.write(y.astype(np.float32))
    return {"broadband_db": -broadband_db, "presence_db": -presence_db,
            "band_hz": list(BAND_HZ), "ramp_s": RAMP_S}  # fmt: skip


def masking(vocal: Path, accompaniment: list[Path], pmap: PhraseMap) -> dict[str, Any]:
    """Per band, while the singer sings: the median vocal-to-accompaniment ratio (dB) and the
    fraction of frames where the accompaniment is at least as strong as the voice."""
    info = sf.info(vocal)
    rate = info.samplerate
    size, hop = 2048, 1024
    freqs = np.fft.rfftfreq(size, 1 / rate)
    bands = {"body_300_1000_hz": (300, 1000), "presence_1500_4500_hz": BAND_HZ}
    spans = pmap.spans()
    ratios: dict[str, list[float]] = {k: [] for k in bands}
    window = np.hanning(size)
    block = int(BLOCK_S * rate) // hop * hop
    for s in range(0, info.frames, block):
        stop = min(info.frames, s + block + size)
        v, _ = sf.read(vocal, start=s, stop=stop, dtype="float64", always_2d=True)
        acc = np.zeros_like(v)
        for path in accompaniment:
            x, _ = sf.read(path, start=s, stop=stop, dtype="float64", always_2d=True)
            n = min(len(x), len(acc))
            acc[:n, : x.shape[1]] += x[:n, : acc.shape[1]]
        vm, am = v.mean(axis=1), acc.mean(axis=1)
        for i in range(0, max(0, len(vm) - size), hop):
            if s + i >= s + block:
                break
            t = (s + i + size / 2) / rate
            if not any(a <= t <= b for a, b in spans):
                continue
            vs = np.abs(np.fft.rfft(vm[i : i + size] * window)) ** 2
            if vs.sum() < 1e-10:
                continue
            ac = np.abs(np.fft.rfft(am[i : i + size] * window)) ** 2
            for name, (lo, hi) in bands.items():
                sel = (freqs >= lo) & (freqs < hi)
                ev, ea = float(vs[sel].sum()), float(ac[sel].sum())
                if ev > 1e-12:
                    ratios[name].append(10 * np.log10(ev / max(ea, 1e-12)))
    out: dict[str, Any] = {}
    for name, values in ratios.items():
        arr = np.array(values)
        some = len(arr) > 0
        out[name] = {
            "frames": len(arr),
            "median_vocal_to_accompaniment_db": round(float(np.median(arr)), 1) if some else None,
            "accompaniment_at_or_over_vocal": round(float(np.mean(arr <= 0)), 3) if some else None,
        }
    return out


def collisions(parts: dict[str, list[Any]], pmap: PhraseMap) -> dict[str, Any]:
    """From played notes (seconds): per part, while the singer sings, the share of note time in
    the voice's register (its phrase's sung range), notes on a sung pitch (unison) or an octave
    from it, overlapping in time, and melodic onsets: single notes above middle C that start
    while the voice sings, shorter than a second (a tune, not a chord or a held pad; notes
    within 40 ms are one rolled chord)."""
    out: dict[str, Any] = {}
    for slug, notes in parts.items():
        in_register = total = 0.0
        unison = octave = melodic = 0
        starts = sorted(n.start for n in notes)
        for n in notes:
            a, b = n.start, n.start + n.duration
            for p in pmap.phrases:
                lo_t, hi_t = max(a, p.start_s), min(b, p.end_s)
                if hi_t <= lo_t:
                    continue
                pitches = [x.midi for x in p.notes if x.confidence >= 0.5]
                if len(pitches) >= 4:
                    lo, hi = np.percentile(pitches, 15), np.percentile(pitches, 85)
                    total += hi_t - lo_t
                    if lo - 1 <= n.pitch <= hi + 1:
                        in_register += hi_t - lo_t
                sung = [x.midi for x in p.notes if x.confidence >= 0.5
                        and x.start_s < hi_t and x.end_s > lo_t]  # fmt: skip
                unison += any(n.pitch == m for m in sung)
                octave += any(abs(n.pitch - m) == 12 for m in sung)
                neighbours = sum(1 for t in starts if abs(t - a) <= 0.04)
                short = n.duration < 1.0  # a held pad note is not a competing tune
                if neighbours == 1 and short and n.pitch >= 60 and p.start_s <= a <= p.end_s:
                    melodic += 1
        out[slug] = {
            "note_seconds_while_singing": round(total, 2),
            "share_in_vocal_register": round(in_register / total, 3) if total else None,
            "notes_on_a_sung_pitch": unison,
            "notes_an_octave_from_a_sung_pitch": octave,
            "melodic_onsets_while_singing": melodic,
        }
    return out
