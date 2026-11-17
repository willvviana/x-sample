"""Harmony from the lead vocal (Phase 4B): a diatonic third written from the lead's own notes.

Why not ACE-Step: its `backing_vocals` stem, sung over the band and the lead, sang the same
words as the lead in near-unison (22 % of the time within half a semitone, 24 % a semitone or
two away), in a stereo image wider than its centre (left/right correlation -0.2) and through the
instrumental sections (docs/V030.md, Phase 4B). Two voices on the same line a few cents and
tens of milliseconds apart is what doubling and slap-back echo sound like.

What this does: the lead's pitch is tracked (YIN); each held note gets the scale tone a third
above (or below) in the key of the piece, so the interval is a major or minor third as the key
asks, never a unison; the lead is re-pitched to it by TD-PSOLA (pitch-synchronous overlap-add:
the formants, the timing, the consonants and the vibrato stay the lead's, the pitch moves).
Unvoiced sounds (consonants, breaths) are kept quieter, so the two parts do not stack
sibilants. Only the asked sections get the part; it is mono and set under the lead.

This is signal processing on the user's own lead take, not a model: it sounds like the same
singer singing a harmony, which is closer to a studio double-track than to a second singer.
It is experimental and measured (intervals, level, timing), not judged by ear here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from xsample.generation import vocals

SCALE = vocals.SCALE
HOP_S = 0.01
UNVOICED_GAIN = 0.3  # consonants and breaths of the harmony, relative to the lead's
LEVEL_DB = -9.0  # harmony RMS under the lead's, where both sound


def _scale_pcs(tonic: int, mode: str) -> list[int]:
    return [(tonic + s) % 12 for s in SCALE[mode]]


def target_interval(midi: float, tonic: int, mode: str, above: bool = True) -> int:
    """Semitones from a sung note to the scale tone two degrees above (or below) it."""
    pcs = _scale_pcs(tonic, mode)
    note = round(midi)
    # The note's own scale degree, or the nearest one for a chromatic note.
    cand = sorted(range(note - 2, note + 3), key=lambda n: (abs(n - midi), n))
    base = next((n for n in cand if n % 12 in pcs), note)
    steps = 0
    n = base
    while steps < 2:
        n += 1 if above else -1
        if n % 12 in pcs:
            steps += 1
    return n - note


def notes(midi: np.ndarray, min_frames: int = 3) -> list[tuple[int, int, float]]:
    """(first frame, end frame, median MIDI) of runs whose rounded pitch stays the same."""
    out: list[tuple[int, int, float]] = []
    i = 0
    n = len(midi)
    while i < n:
        if not np.isfinite(midi[i]):
            i += 1
            continue
        j = i
        ref = midi[i]
        while j < n and np.isfinite(midi[j]) and abs(midi[j] - ref) < 0.6:
            ref = 0.8 * ref + 0.2 * midi[j]  # follows vibrato and glides, not a jump
            j += 1
        if j - i >= min_frames:
            out.append((i, j, float(np.median(midi[i:j]))))
        i = j
    return out


def ratio_track(f0: np.ndarray, tonic: int, mode: str, above: bool) -> np.ndarray:
    """Pitch ratio per hop (1.0 where unvoiced or too short to be a note)."""
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1.0) / 440.0), np.nan)
    ratio = np.ones(len(f0))
    for a, b, m in notes(midi):
        ratio[a:b] = 2 ** (target_interval(m, tonic, mode, above) / 12)
    return ratio


def _marks(x: np.ndarray, period: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Analysis pitch marks: one per period inside voiced stretches, on the waveform's peaks."""
    marks: list[int] = []
    n = len(x)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        p = period[i]
        lo, hi = max(0, i - int(p / 3)), min(n, i + int(p / 3) + 1)
        k = lo + int(np.argmax(x[lo:hi])) if hi > lo else i
        if marks and k <= marks[-1]:
            k = marks[-1] + max(1, int(p / 2))
        marks.append(k)
        i = k + int(p)
    return np.array(marks, dtype=np.int64)


def psola(x: np.ndarray, rate: int, f0: np.ndarray, ratio: np.ndarray,
          hop_s: float = HOP_S) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """`x` (mono) re-pitched by `ratio` where `f0` > 0 (both per hop). Returns the voiced
    output and the per-sample voicing weight (0-1)."""
    n = len(x)
    t_hop = np.arange(len(f0)) * hop_s * rate
    t = np.arange(n)
    f0_s = np.interp(t, t_hop, np.where(f0 > 0, f0, 0.0))
    voiced_hop = (f0 > 0).astype(np.float64)
    weight = np.clip(np.interp(t, t_hop, voiced_hop), 0, 1)
    voiced = weight > 0.5
    f0_s = np.where(voiced & (f0_s > 0), f0_s, 0.0)
    filled = f0_s.copy()
    if voiced.any():
        idx = np.where(f0_s > 0)[0]
        filled = np.interp(t, idx, f0_s[idx])
    period = rate / np.maximum(filled, 50.0)
    ratio_s = np.interp(t, t_hop, ratio)
    # Low-passed copy to place marks on the fundamental's peaks.
    k = max(1, int(rate / 1200))
    smooth = np.convolve(x, np.ones(k) / k, mode="same")
    marks = _marks(smooth, period, voiced)
    out = np.zeros(n, np.float64)
    norm = np.zeros(n, np.float64)
    if len(marks) < 2:
        return out.astype(np.float32), weight.astype(np.float32)
    ts = float(marks[0])
    while ts < n:
        i = int(ts)
        if not voiced[min(i, n - 1)]:
            # jump to the next voiced stretch
            nxt = marks[marks > i]
            if not len(nxt):
                break
            ts = float(nxt[0])
            continue
        j = int(np.searchsorted(marks, ts))
        j = min(max(j, 0), len(marks) - 1)
        if j > 0 and abs(marks[j - 1] - ts) < abs(marks[j] - ts):
            j -= 1
        a = int(marks[j])
        p = int(period[a])
        if p < 8:
            ts += 8
            continue
        win = np.hanning(2 * p + 1)
        lo, hi = a - p, a + p + 1
        s_lo = i - p
        src_lo, src_hi = max(0, lo), min(n, hi)
        seg = x[src_lo:src_hi] * win[src_lo - lo : src_lo - lo + (src_hi - src_lo)]
        d_lo = s_lo + (src_lo - lo)
        d_hi = d_lo + len(seg)
        c_lo, c_hi = max(0, d_lo), min(n, d_hi)
        if c_hi > c_lo:
            out[c_lo:c_hi] += seg[c_lo - d_lo : c_hi - d_lo]
            norm[c_lo:c_hi] += win[src_lo - lo + (c_lo - d_lo) : src_lo - lo + (c_hi - d_lo)]
        ts += p / max(ratio_s[min(i, n - 1)], 0.25)
    # Overlap of windows grows with the ratio; dividing by their sum keeps the level.
    out = np.where(norm > 0.1, out / np.maximum(norm, 1e-9), 0.0)
    return out.astype(np.float32), weight.astype(np.float32)


def harmonize(lead: np.ndarray, rate: int, tonic: int, mode: str,
              ranges: list[tuple[float, float]], above: bool = True,
              level_db: float = LEVEL_DB) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    """A harmony part (2, samples) from a lead stem (channels, samples), sounding only in
    `ranges` (seconds), `level_db` under the lead there. Also returns what was done."""
    mono = lead.mean(axis=0).astype(np.float32)
    x16 = vocals.resample(mono, rate, 16000)
    f0 = vocals.yin(x16, 16000, hop_s=HOP_S)
    ratio = ratio_track(f0, tonic, mode, above)
    voiced_out, weight = psola(mono, rate, f0, ratio)
    part = voiced_out * weight + mono * (1.0 - weight) * UNVOICED_GAIN
    part = vocals.gate(part[None, :], rate, ranges, fade_s=0.15, tail_s=0.6)[0]
    inside = vocals.gate(mono[None, :], rate, ranges, fade_s=0.15, tail_s=0.6)[0]
    lead_rms = float(np.sqrt(np.mean(inside.astype(np.float64) ** 2)))
    part_rms = float(np.sqrt(np.mean(part.astype(np.float64) ** 2)))
    gain = (lead_rms * 10 ** (level_db / 20)) / part_rms if part_rms > 1e-7 else 0.0
    part = (part * gain).astype(np.float32)
    shifts = 12 * np.log2(ratio[(f0 > 0) & (ratio != 1.0)])
    info = {
        "method": "diatonic third " + ("above" if above else "below") + " the lead, TD-PSOLA",
        "level_db_under_lead": level_db,
        "sections_s": [[round(a, 2), round(b, 2)] for a, b in ranges],
        "intervals_semitones": {
            str(int(v)): round(float((np.round(shifts) == v).mean()), 3)
            for v in np.unique(np.round(shifts))
        }
        if len(shifts)
        else {},
    }
    return np.stack([part, part]), info
