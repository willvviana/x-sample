"""Real-audio evaluation of the v0.2.0 DSP analyzers on locally fetched, licensed subsets.

Datasets live outside the repository in %LOCALAPPDATA%\\X-Sample\\eval-datasets (fetched with
per-file SHA-256 manifests; see docs/EVALUATION.md). Results go to
test-reports/real_audio_eval.json and are kept separate from the synthetic benchmark.

    uv run python tools/eval_real_audio.py [--limit N] [--beat-model [--backend B]]

With --beat-model, beats and downbeats from the installed Beat This! small exports (pinned
SHA-256, run through the engine's BeatTracker) are scored next to the DSP tracker as nn_*
fields. Beat This! was trained on GuitarSet, so its GuitarSet scores are not a held-out
measurement; MusicNet and Slakh were not in its training data.

With --chord-model, the installed CREMA export (chord_model.py, CPU) runs on the NumPy HCQT of
a 44.1 kHz decode, and every decoding/key variant in CHORD_VARIANTS is scored on the same beat
grid as the production harmony (cm_* fields). Variants are chosen on development data only
(synthetic + GuitarSet player 00); GuitarSet player 03 and Winterreise are held out.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import struct
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from tests.analysis_fixtures import (  # noqa: E402
    chord_overlap,
    f_measure,
    melody_note_accuracy,
    mirex_key_score,
)

from xsample.analysis import beat_dbn, beat_model, chord_model, hcqt  # noqa: E402
from xsample.analysis.dsp import ANALYSIS_RATE, FeatureExtractor  # noqa: E402
from xsample.analysis.harmony import (  # noqa: E402
    CHORD_LABELS,
    ChordSegment,
    analyze_harmony,
    chord_emissions,
    estimate_keys,
    model_chords,
    model_chroma,
)
from xsample.analysis.rhythm import analyze_rhythm, apply_tracked_beats  # noqa: E402
from xsample.audio.ffmpeg import decode_f32  # noqa: E402

DATA = Path(os.environ["LOCALAPPDATA"]) / "X-Sample" / "eval-datasets"
REPORT = ENGINE / "test-reports" / "real_audio_eval.json"
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MELODY_MIN_MIDI = 48  # the DSP melody tracker searches from C3 upwards
BEAT_MODEL: Any = None  # beat_model.BeatTracker when --beat-model is given
# Whether the model's training data contains the dataset (beat_this_annotations repository).
TRAINING_OVERLAP = {"GuitarSet": True, "MusicNet": False, "BabySlakh": False}
NEURAL: dict[str, Any] = {}  # beats/downbeats/timing of the last analysed file
CHORD_MODEL: Any = None  # chord_model.ChordRecognizer when --chord-model is given
CHORDS: dict[str, Any] = {}  # model output, grid and timing of the last analysed file
CHORD_VARIANTS = {
    "frame": ("frame", 0.0),
    "beat": ("beat", 0.0),
    "vit50": ("beat-viterbi", 0.5),
    "vit70": ("beat-viterbi", 0.7),
    "vit85": ("beat-viterbi", 0.85),
    "vit95": ("beat-viterbi", 0.95),
    # Fixed before evaluation, not tuned: geometric mean of the model's and the DSP
    # recognizer's per-beat probabilities, argmax.
    "hybrid": ("hybrid", 0.0),
}


def pitch_class(name: str) -> int:
    pc = PC[name[0]]
    for ch in name[1:]:
        pc += 1 if ch == "#" else -1 if ch == "b" else 0
    return pc % 12


# Harte shorthands as semitone sets (Harte et al. 2005), for the majmin reduction below.
HARTE_QUALITIES: dict[str, set[int]] = {
    "maj": {0, 4, 7},
    "min": {0, 3, 7},
    "dim": {0, 3, 6},
    "aug": {0, 4, 8},
    "maj7": {0, 4, 7, 11},
    "min7": {0, 3, 7, 10},
    "7": {0, 4, 7, 10},
    "dim7": {0, 3, 6, 9},
    "hdim7": {0, 3, 6, 10},
    "minmaj7": {0, 3, 7, 11},
    "maj6": {0, 4, 7, 9},
    "min6": {0, 3, 7, 9},
    # Upper extensions (9, 11, 13) lie above the octave and are not part of the reduction.
    "9": {0, 4, 7, 10},
    "maj9": {0, 4, 7, 11},
    "min9": {0, 3, 7, 10},
    "11": {0, 4, 7, 10},
    "min11": {0, 3, 7, 10},
    "13": {0, 4, 7, 10, 9},
    "maj13": {0, 4, 7, 11, 9},
    "min13": {0, 3, 7, 10, 9},
    "sus2": {0, 2, 7},
    "sus4": {0, 5, 7},
    "5": {0, 7},
    "1": {0},
}
_DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}


def _degree(token: str) -> int | None:
    """Semitone of a scale degree within the octave; None for 9, 11, 13 (ignored, as
    mir_eval with reduce_extended_chords=False)."""
    number = int(token.strip("b#"))
    if number not in _DEGREE:
        return None
    return (_DEGREE[number] - token.count("b") + token.count("#")) % 12


def harte(label: str) -> tuple[int, str] | None:
    """Harte label -> (root, "maj" | "min" | "7" | "maj7" | "min7"), or None when the chord is
    not a major or minor triad (excluded), following mir_eval `majmin`: the semitones 0-7 of
    the chord after extensions and omissions must be exactly a major or minor triad. So
    "B:7(#9)" is major, while "D:(5,2,b7,4)" (no third, added 2nd/4th), "A:7(*5)" (fifth
    omitted), sus, power, dim and aug chords are excluded.
    """
    if label in ("N", "X"):
        return None
    root, _, rest = label.partition(":")
    rest = rest.split("/")[0] or "maj"
    quality, _, ext = rest.partition("(")
    if quality == "" and ext:
        tones: set[int] = {0}
    elif quality in HARTE_QUALITIES:
        tones = set(HARTE_QUALITIES[quality])
    else:
        return None
    for token in filter(None, ext.rstrip(")").split(",")):
        token = token.strip()
        semitone = _degree(token.lstrip("*"))
        if semitone is None:
            continue
        if token.startswith("*"):
            tones.discard(semitone)
        else:
            tones.add(semitone)
    triad = {t for t in tones if t < 8}
    if triad == {0, 4, 7}:
        q = {"7": "7", "9": "7", "11": "7", "13": "7", "maj7": "maj7", "maj9": "maj7"}
        return pitch_class(root), q.get(quality, "maj")
    if triad == {0, 3, 7}:
        q = {"min7": "min7", "min9": "min7", "min11": "min7", "min13": "min7"}
        return pitch_class(root), q.get(quality, "min")
    return None


def analyse(path: Path) -> tuple[Any, Any, float, float]:
    t0 = time.perf_counter()
    fx = FeatureExtractor()
    mel = beat_model.LogMelStream()
    spect = []
    for chunk in decode_f32(path, out_channels=1, sample_rate=ANALYSIS_RATE):
        mono = np.ascontiguousarray(chunk[:, 0])
        fx.push(mono)
        if BEAT_MODEL is not None:
            spect.append(mel.push(mono))
    features = fx.finish()
    rhythm = analyze_rhythm(features)
    harmony = analyze_harmony(features, rhythm.beats, rhythm.downbeats, rhythm.onsets)
    secs = time.perf_counter() - t0
    NEURAL.clear()
    if BEAT_MODEL is not None:
        t1 = time.perf_counter()
        spect.append(mel.finish())
        beat, down, report = BEAT_MODEL.infer(np.concatenate(spect))
        beats, downs = beat_model.postprocess(beat, down)
        NEURAL.update(
            beats=beats, downs=downs, secs=time.perf_counter() - t1, backend=report.backend
        )
        # Harmony as the analysis job computes it when the model is installed (run.py):
        # beat-synchronous on the model's grid. The DSP-grid result stays as dspgrid_*.
        tracked = apply_tracked_beats(rhythm, features, beats, downs, beat_model.DISPLAY_NAME)
        NEURAL["dspgrid_harmony"] = harmony
        harmony = analyze_harmony(features, tracked.beats, tracked.downbeats, tracked.onsets)
        t2 = time.perf_counter()
        dbn = beat_dbn.decode(beat, down)
        NEURAL.update(dbn_beats=dbn.beats, dbn_downs=dbn.downbeats, dbn_s=time.perf_counter() - t2)
    CHORDS.clear()
    if CHORD_MODEL is not None:
        model_output(path)
        grid = (tracked.beats, tracked.downbeats) if BEAT_MODEL is not None else None
        CHORDS.update(features=features, grid=grid or (rhythm.beats, rhythm.downbeats))
    return rhythm, harmony, secs, features.duration_samples / ANALYSIS_RATE


def model_output(path: Path) -> None:
    """CREMA output for a file, as the analysis job computes it (FFmpeg at 44.1 kHz)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    stream = hcqt.HCQTStream()
    for chunk in decode_f32(path, out_channels=1, sample_rate=hcqt.SAMPLE_RATE):
        stream.push(np.ascontiguousarray(chunk[:, 0]))
    x = stream.finish()
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out = CHORD_MODEL.predict(x)
    CHORDS.update(
        output=out,
        hcqt_s=t1 - t0,
        model_s=time.perf_counter() - t1,
        hcqt_peak_mib=peak / 2**20,
    )


def hybrid_chords(out_model: Any, features: Any, beats: Any, duration: float) -> list[Any]:
    bounds = chord_model.segment_bounds(beats, duration)
    _, p_model = chord_model.segment_probs(out_model, bounds)
    dsp_logp, _ = chord_emissions(features, bounds)
    p_dsp = np.full_like(p_model, 1.0 / p_model.shape[1])  # segments past the last DSP frame
    e = np.exp(dsp_logp - dsp_logp.max(axis=1, keepdims=True))
    p_dsp[: len(e)] = e / e.sum(axis=1, keepdims=True)
    states = np.argmax(0.5 * np.log(p_model + 1e-9) + 0.5 * np.log(p_dsp + 1e-9), axis=1)
    out: list[Any] = []
    for i, s in enumerate(states):
        label = CHORD_LABELS[s] if s < len(CHORD_LABELS) else (None, None)
        if out and (out[-1].root, out[-1].quality) == label:
            out[-1].end = float(bounds[i + 1])
        else:
            out.append(ChordSegment(float(bounds[i]), float(bounds[i + 1]), *label, None, 1.0))
    return out


def chord_model_fields(ref_key: Any, chords: Any) -> dict[str, Any]:
    """Chord and key scores of every model variant (only with --chord-model)."""
    if not CHORDS:
        return {}
    features, (beats, downbeats) = CHORDS["features"], CHORDS["grid"]
    out_model = CHORDS["output"]
    beats_arr = np.asarray(beats, np.float64)
    downs_arr = np.asarray(downbeats, np.float64)
    duration = features.duration_samples / ANALYSIS_RATE
    pitch = model_chroma(out_model, len(features.chroma), features.chroma_fps)
    out: dict[str, Any] = {
        "cm_hcqt_s": round(CHORDS["hcqt_s"], 2),
        "cm_model_s": round(CHORDS["model_s"], 2),
        "cm_hcqt_peak_mib": round(CHORDS["hcqt_peak_mib"], 1),
    }
    # The production configuration (chord_model.DECODING, harmony.MODEL_KEY_EVIDENCE).
    prod = analyze_harmony(features, beats, downbeats, [], model=out_model)
    if chords:
        out["cm_production_majmin"] = round(chord_overlap(est_chords(prod), chords, True), 3)
        out["cm_production_full"] = round(chord_overlap(est_chords(prod), chords, False), 3)
    if ref_key is not None:
        k = prod.key_candidates[0]
        out["cm_production_key"] = k.label
        out["cm_production_key_mirex"] = mirex_key_score((k.tonic, k.mode), ref_key)
    for name, (method, stay) in CHORD_VARIANTS.items():
        if method == "hybrid":
            est = hybrid_chords(out_model, features, beats_arr, duration)
        else:
            est = model_chords(out_model, beats_arr, duration, method, stay)
        est_t = [(c.start, c.end, c.root, c.quality) for c in est]
        if chords:
            out[f"cm_{name}_majmin"] = round(chord_overlap(est_t, chords, True), 3)
            out[f"cm_{name}_full"] = round(chord_overlap(est_t, chords, False), 3)
        if ref_key is not None:
            for kname, prof in (("key1", None), ("key2", pitch)):
                cands, _, _ = estimate_keys(features, est, downs_arr, pitch_profile=prof)
                k = cands[0]
                out[f"cm_{name}_{kname}_mirex"] = mirex_key_score((k.tonic, k.mode), ref_key)
    return out


def dspgrid_fields(ref_key: Any, chords: Any) -> dict[str, Any]:
    """Key/chord scores of harmony computed on the DSP beat grid (only with --beat-model), to
    show what the beat grid alone changes."""
    h = NEURAL.get("dspgrid_harmony")
    if h is None:
        return {}
    out: dict[str, Any] = {}
    if ref_key is not None:
        k = h.key_candidates[0]
        out["dspgrid_key_mirex"] = mirex_key_score((k.tonic, k.mode), ref_key)
    if chords:
        out["dspgrid_chord_majmin"] = round(chord_overlap(est_chords(h), chords, True), 3)
    return out


def any_level_f(est: Any, ref: Any) -> float:
    """Best beat F over the reference at half, same and double metrical level.

    Reference beat levels follow the notation (MusicNet scores in eighths or halves), so a
    tracker at a neighbouring, equally valid level scores ~0 on plain F. Secondary metric.
    """
    ref = np.asarray(ref, np.float64)
    levels = [ref, ref[0::2], ref[1::2]]
    if len(ref) > 1:
        levels.append(np.sort(np.concatenate([ref, (ref[:-1] + ref[1:]) / 2])))
    return max(f_measure(list(est), list(lv)) for lv in levels)


def neural_fields(ref_beats: Any, ref_downs: Any, ref_bpm: float) -> dict[str, Any]:
    if not NEURAL:
        return {}
    beats, downs = NEURAL["beats"], NEURAL["downs"]
    bpm = 60.0 / float(np.median(np.diff(beats))) if len(beats) > 2 else 0.0
    out: dict[str, Any] = {
        "nn_bpm_est": round(bpm, 1),
        **{f"nn_{k}": v for k, v in tempo_scores(bpm, ref_bpm).items()},
        "nn_beat_f": round(f_measure(list(beats), list(ref_beats)), 3),
        "nn_beat_f_any": round(any_level_f(beats, ref_beats), 3),
    }
    if ref_downs is not None:
        out["nn_downbeat_f"] = round(f_measure(list(downs), list(ref_downs)), 3)
    dbeats = NEURAL["dbn_beats"]
    dbpm = 60.0 / float(np.median(np.diff(dbeats))) if len(dbeats) > 2 else 0.0
    out.update(
        dbn_bpm_est=round(dbpm, 1),
        **{f"dbn_{k}": v for k, v in tempo_scores(dbpm, ref_bpm).items()},
        dbn_beat_f=round(f_measure(list(dbeats), list(ref_beats)), 3),
        dbn_beat_f_any=round(any_level_f(dbeats, ref_beats), 3),
        dbn_s=round(NEURAL["dbn_s"], 2),
    )
    if ref_downs is not None:
        out["dbn_downbeat_f"] = round(f_measure(list(NEURAL["dbn_downs"]), list(ref_downs)), 3)
    out["nn_s"] = round(NEURAL["secs"], 2)
    out["nn_backend"] = NEURAL["backend"]
    return out


def tempo_scores(est: float, ref: float) -> dict[str, bool]:
    ratio = est / ref if ref else 0
    return {
        "acc1": abs(ratio - 1) < 0.04,
        "acc2": any(abs(ratio - f) < 0.04 * f for f in (0.5, 1, 2, 1 / 3, 3)),
    }


def est_chords(h: Any) -> list[tuple[float, float, int | None, str | None]]:
    return [(c.start, c.end, c.root, c.quality) for c in h.chords]


def est_notes(h: Any) -> list[tuple[float, float, float]]:
    return [(n.start, n.end, n.midi) for n in h.melody_notes]


# --- GuitarSet ----------------------------------------------------------------------------


def guitarset(limit: int | None) -> list[dict[str, Any]]:
    root = DATA / "guitarset"
    out = []
    for wav in sorted((root / "audio_mono-mic").glob("*.wav"))[:limit]:
        title = wav.stem.removesuffix("_mic")
        jams = json.loads((root / "annotation" / f"{title}.jams").read_text("utf-8"))
        ann: dict[str, list[Any]] = {}
        for a in jams["annotations"]:
            ann.setdefault(a["namespace"], []).append(a)
        beats = [d["time"] for d in ann["beat_position"][0]["data"]]
        downs = [d["time"] for d in ann["beat_position"][0]["data"] if d["value"]["position"] == 1]
        ref_bpm = float(ann["tempo"][0]["data"][0]["value"])
        tonic, mode = ann["key_mode"][0]["data"][0]["value"].split(":")
        ref_key = (pitch_class(tonic), mode)
        # The first chord annotation is the instructed lead sheet; the second is what was played.
        chords = []
        for d in ann["chord"][1]["data"]:
            h = harte(d["value"])
            if h is not None:
                chords.append((d["time"], d["time"] + d["duration"], h[0], h[1], h[0]))
        notes = sorted(
            (d["time"], d["time"] + d["duration"], round(d["value"]), "")
            for a in ann["note_midi"]
            for d in a["data"]
            if d["value"] >= MELODY_MIN_MIDI
        )
        rhythm, harmony, secs, dur = analyse(wav)
        key = harmony.key_candidates[0]
        row: dict[str, Any] = {
            "dataset": "GuitarSet",
            "item": title,
            "style": re.sub(r"\d.*", "", title.split("_")[1]),
            "part": title.rsplit("_", 1)[1],
            "duration_s": round(dur, 1),
            "bpm_ref": ref_bpm,
            "bpm_est": round(rhythm.bpm, 1),
            **tempo_scores(rhythm.bpm, ref_bpm),
            "beat_f": round(f_measure(rhythm.beats, beats), 3),
            "beat_f_any": round(any_level_f(rhythm.beats, beats), 3),
            "downbeat_f": round(f_measure(rhythm.downbeats, downs), 3),
            **neural_fields(beats, downs, ref_bpm),
            "key_ref": f"{tonic} {mode}",
            "key_est": key.label,
            "key_mirex": mirex_key_score((key.tonic, key.mode), ref_key),
            "analysis_s": round(secs, 2),
        }
        row.update(dspgrid_fields(ref_key, chords if row["part"] == "comp" else None))
        row.update(chord_model_fields(ref_key, chords if row["part"] == "comp" else None))
        if row["part"] == "comp" and chords:
            row["chord_majmin"] = round(chord_overlap(est_chords(harmony), chords, True), 3)
            row["chord_full"] = round(chord_overlap(est_chords(harmony), chords, False), 3)
        if row["part"] == "solo" and notes:
            row["melody_note_acc"] = round(melody_note_accuracy(est_notes(harmony), notes), 3)
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


# --- MusicNet ---------------------------------------------------------------------------------

# Key of the movement (not only the work title); only movements whose key is unambiguous and
# stays in the title key are scored. Others are reported without a key score.
MUSICNET_KEYS = {
    "1759": ("C", "minor"),  # Schubert D.958 iii Menuetto
    "2191": ("E", "major"),  # Bach BWV 1006 Bourree
    "2210": ("C#", "minor"),  # WTC I Prelude 4
    "2303": ("D", "major"),  # WTC I Prelude 5
    "2390": ("D", "minor"),  # Beethoven Op. 31/2 iii
    "2633": ("G", "major"),  # Beethoven Op. 14/2 iii
    "2678": ("G", "major"),  # Beethoven Op. 14/2 i
}
VIOLIN = 41


def musicnet(limit: int | None) -> list[dict[str, Any]]:
    root = DATA / "musicnet"
    manifest = json.loads((root / "MANIFEST.json").read_text("utf-8"))
    out = []
    for rid, meta in list(sorted(manifest["recordings"].items()))[:limit]:
        wav = next(root.glob(f"musicnet/*_data/{rid}.wav"))
        labels = list(csv.DictReader(next(root.glob(f"musicnet/*_labels/{rid}.csv")).open()))
        sr = 44100
        t = np.array([int(r["start_time"]) / sr for r in labels])
        b = np.array([float(r["start_beat"]) for r in labels])
        order = np.argsort(b)
        b, t = b[order], t[order]
        b, idx = np.unique(b, return_index=True)
        t = t[idx]
        ref_beats = list(np.interp(np.arange(np.ceil(b[0]), np.floor(b[-1]) + 1), b, t))
        ref_bpm = 60.0 / float(np.median(np.diff(ref_beats))) if len(ref_beats) > 2 else 0.0
        rhythm, harmony, secs, dur = analyse(wav)
        key = harmony.key_candidates[0]
        row: dict[str, Any] = {
            "dataset": "MusicNet",
            "item": rid,
            "work": f"{meta['composer']}: {meta['composition']} - {meta['movement']}",
            "ensemble": meta["ensemble"],
            "duration_s": round(dur, 1),
            "bpm_ref_median": round(ref_bpm, 1),
            "bpm_est": round(rhythm.bpm, 1),
            **tempo_scores(rhythm.bpm, ref_bpm),
            "beat_f": round(f_measure(rhythm.beats, ref_beats), 3),
            "beat_f_any": round(any_level_f(rhythm.beats, ref_beats), 3),
            **neural_fields(ref_beats, None, ref_bpm),
            "key_est": key.label,
            "analysis_s": round(secs, 2),
        }
        if rid in MUSICNET_KEYS:
            tonic, mode = MUSICNET_KEYS[rid]
            row["key_ref"] = f"{tonic} {mode}"
            row["key_mirex"] = mirex_key_score((key.tonic, key.mode), (pitch_class(tonic), mode))
            row.update(dspgrid_fields((pitch_class(tonic), mode), None))
            row.update(chord_model_fields((pitch_class(tonic), mode), None))
        violin = [
            (int(r["start_time"]) / sr, int(r["end_time"]) / sr, int(r["note"]))
            for r in labels
            if int(r["instrument"]) == VIOLIN
        ]
        if violin:
            # Skyline: where double stops overlap, the top note is the melody.
            ref = []
            for a, z, m in violin:
                mid = (a + z) / 2
                top = max(mm for aa, zz, mm in violin if aa <= mid < zz)
                if m == top and m >= MELODY_MIN_MIDI:
                    ref.append((a, z, m, ""))
            row["violin_melody_note_acc"] = round(melody_note_accuracy(est_notes(harmony), ref), 3)
            row["violin_notes"] = len(ref)
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


# --- BabySlakh (MIDI tempo map) ---------------------------------------------------------------


def _varlen(data: bytes, i: int) -> tuple[int, int]:
    value = 0
    while True:
        byte = data[i]
        i += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, i


def midi_tempo_map(
    path: Path,
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, int]], int]:
    """(ticks per beat, [(tick, us per beat)], [(tick, numerator, denominator)], last tick)."""
    data = path.read_bytes()
    assert data[:4] == b"MThd"
    _, ntracks, division = struct.unpack(">HHH", data[8:14])
    i, tempos, sigs, last = 14, [], [], 0
    for _ in range(ntracks):
        assert data[i : i + 4] == b"MTrk"
        length = struct.unpack(">I", data[i + 4 : i + 8])[0]
        j, end, tick, status = i + 8, i + 8 + length, 0, 0
        while j < end:
            delta, j = _varlen(data, j)
            tick += delta
            if data[j] == 0xFF:
                kind = data[j + 1]
                size, j = _varlen(data, j + 2)
                if kind == 0x51:
                    tempos.append((tick, int.from_bytes(data[j : j + 3], "big")))
                elif kind == 0x58:
                    sigs.append((tick, data[j], 2 ** data[j + 1]))
                j += size
            elif data[j] in (0xF0, 0xF7):
                size, j = _varlen(data, j + 1)
                j += size
            else:
                if data[j] & 0x80:
                    status = data[j]
                    j += 1
                j += 1 if status & 0xF0 in (0xC0, 0xD0) else 2
            last = max(last, tick)
        i = end
    return division, sorted(tempos) or [(0, 500000)], sorted(sigs), last


# --- Schubert Winterreise (HU33) --------------------------------------------------------------


def _swd_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def winterreise(limit: int | None) -> list[dict[str, Any]]:
    """Baritone + piano (Huesch 1933, public domain): global key, chords and downbeats (the
    measure annotation). No beat or tempo annotation exists, so only downbeat F is scored."""
    root = DATA / "winterreise"
    if not root.exists():
        return []
    ann = root / "02_Annotations"
    keys = {
        (r["WorkID"], r["PerformanceID"]): r["key"]
        for r in _swd_rows(ann / "ann_audio_globalkey.csv")
    }
    out = []
    for wav in sorted((root / "01_RawData" / "audio_wav").glob("*_HU33.wav"))[:limit]:
        song, performance = wav.stem.rsplit("_", 1)
        tonic, mode = keys[(song, performance)].split(":")
        ref_key = (pitch_class(tonic), "minor" if mode == "min" else "major")
        chords = []
        for r in _swd_rows(ann / "ann_audio_chord" / f"{wav.stem}.csv"):
            h = harte(r["shorthand"])
            if h is not None:
                chords.append((float(r["start"]), float(r["end"]), h[0], h[1], h[0]))
        # The last measure entry marks the end of the last note, not a downbeat.
        downs = [
            float(r["start"]) for r in _swd_rows(ann / "ann_audio_measure" / f"{wav.stem}.csv")
        ][:-1]
        rhythm, harmony, secs, dur = analyse(wav)
        key = harmony.key_candidates[0]
        row: dict[str, Any] = {
            "dataset": "Winterreise",
            "item": wav.stem,
            "duration_s": round(dur, 1),
            "bpm_est": round(rhythm.bpm, 1),
            "downbeat_f": round(f_measure(rhythm.downbeats, downs), 3),
            "key_ref": f"{tonic} {ref_key[1]}",
            "key_est": key.label,
            "key_mirex": mirex_key_score((key.tonic, key.mode), ref_key),
            "chord_majmin": round(chord_overlap(est_chords(harmony), chords, True), 3),
            "chord_full": round(chord_overlap(est_chords(harmony), chords, False), 3),
            "analysis_s": round(secs, 2),
        }
        if NEURAL:
            row["nn_downbeat_f"] = round(f_measure(list(NEURAL["downs"]), downs), 3)
            row["nn_backend"] = NEURAL["backend"]
        row.update(dspgrid_fields(ref_key, chords))
        row.update(chord_model_fields(ref_key, chords))
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


def babyslakh(limit: int | None) -> list[dict[str, Any]]:
    root = DATA / "babyslakh" / "babyslakh_16k"
    out = []
    for track in sorted(p for p in root.iterdir() if (p / "mix.wav").exists())[:limit]:
        division, tempos, sigs, last = midi_tempo_map(track / "all_src.mid")

        def seconds(
            tick: float, tempos: list[tuple[int, int]] = tempos, division: int = division
        ) -> float:
            t, prev_tick, us = 0.0, 0, tempos[0][1]
            for tt, uu in tempos:
                if tt >= tick:
                    break
                t += (tt - prev_tick) * us / division / 1e6
                prev_tick, us = tt, uu
            return t + (tick - prev_tick) * us / division / 1e6

        beats = [seconds(k * division) for k in range(int(last / division) + 1)]
        num, den = (sigs[0][1], sigs[0][2]) if sigs else (4, 4)
        downs = beats[::num] if den == 4 else []
        meta = (track / "metadata.yaml").read_text("utf-8")
        instruments = sorted(set(re.findall(r"inst_class: (.+)", meta)))
        rhythm, _, secs, dur = analyse(track / "mix.wav")
        beats = [b for b in beats if b < dur]
        ref_bpm = 60e6 / tempos[0][1]
        row = {
            "dataset": "BabySlakh",
            "item": track.name,
            "duration_s": round(dur, 1),
            "meter_ref": f"{num}/{den}",
            "tempo_changes_ref": len({u for _, u in tempos}) - 1,
            "bpm_ref": round(ref_bpm, 1),
            "bpm_est": round(rhythm.bpm, 1),
            **tempo_scores(rhythm.bpm, ref_bpm),
            "beat_f": round(f_measure(rhythm.beats, beats), 3),
            "beat_f_any": round(any_level_f(rhythm.beats, beats), 3),
            "downbeat_f": round(f_measure(rhythm.downbeats, [d for d in downs if d < dur]), 3)
            if downs
            else None,
            **neural_fields(beats, [d for d in downs if d < dur] if downs else None, ref_bpm),
            "instruments_ref": instruments,
            "instrument_recognition": "not evaluated: needs a model (not yet approved)",
            "analysis_s": round(secs, 2),
        }
        out.append(row)
        print(json.dumps(row), flush=True)
    return out


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, subset: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in subset if r.get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["dataset"], []).append(r)
        if r["dataset"] == "GuitarSet":
            groups.setdefault(f"GuitarSet {r['style']} {r['part']}", []).append(r)
            # Player 00 is development data for model decoding choices; 03 is held out.
            groups.setdefault(f"GuitarSet player {r['item'][:2]}", []).append(r)
        if r["dataset"] == "MusicNet":
            groups.setdefault(f"MusicNet {r['ensemble']}", []).append(r)
    keys = (
        "acc1",
        "acc2",
        "beat_f",
        "beat_f_any",
        "downbeat_f",
        "nn_acc1",
        "nn_acc2",
        "nn_beat_f",
        "nn_beat_f_any",
        "dbn_acc1",
        "dbn_acc2",
        "dbn_beat_f",
        "dbn_beat_f_any",
        "dbn_downbeat_f",
        "nn_downbeat_f",
        "key_mirex",
        "dspgrid_key_mirex",
        "chord_majmin",
        "dspgrid_chord_majmin",
        "chord_full",
        "melody_note_acc",
        "violin_melody_note_acc",
        "cm_hcqt_s",
        "cm_model_s",
        *(
            f"cm_{v}_{m}"
            for v in CHORD_VARIANTS
            for m in ("majmin", "full", "key1_mirex", "key2_mirex")
        ),
        "cm_production_key_mirex",
        "cm_production_majmin",
        "cm_production_full",
    )
    for name, subset in sorted(groups.items()):
        out[name] = {
            "n": len(subset),
            **{k: mean(k, subset) for k in keys if mean(k, subset) is not None},
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--beat-model", action="store_true")
    ap.add_argument("--backend", default="directml", choices=("cpu", "directml"))
    ap.add_argument(
        "--datasets", nargs="+", default=["guitarset", "musicnet", "babyslakh", "winterreise"]
    )
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--chord-model", action="store_true")
    args = ap.parse_args()
    from xsample.config import default_data_dir

    if args.beat_model:
        BEAT_MODEL = beat_model.BeatTracker(default_data_dir() / "models", args.backend)
    if args.chord_model:
        CHORD_MODEL = chord_model.ChordRecognizer(default_data_dir() / "models")
    parts = {
        "guitarset": guitarset,
        "musicnet": musicnet,
        "babyslakh": babyslakh,
        "winterreise": winterreise,
    }
    rows = [r for name in args.datasets for r in parts[name](args.limit)]
    report = {
        "kind": "real audio (licensed subsets); not comparable with the synthetic benchmark",
        "analyzer": "xsample.analysis.dsp (CPU)",
        "beat_model": None
        if not args.beat_model
        else {
            "model": f"{beat_model.DISPLAY_NAME} (MIT), ONNX, minimal postprocessing",
            "sha256": [
                beat_model.PINNED[f][0] for f in (beat_model.FULL_FILE, beat_model.SHORT_FILE)
            ],
            "requested_backend": args.backend,
            "training_overlap": TRAINING_OVERLAP,
        },
        "chord_model": None
        if not args.chord_model
        else {
            "model": f"{chord_model.DISPLAY_NAME} (BSD-2-Clause), ONNX, CPU",
            "sha256": chord_model.PINNED[0],
            "variants": CHORD_VARIANTS,
            "development": "synthetic + GuitarSet player 00; held out: player 03, Winterreise",
        },
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summarise(rows),
        "items": rows,
    }
    args.report.parent.mkdir(exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), "utf-8")
    print("SUMMARY", json.dumps(report["summary"], indent=1))
