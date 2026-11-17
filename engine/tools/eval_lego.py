"""Phase 4B: sung stems over a fixed backing, with the raw model output kept and measured.

    uv run python tools/eval_lego.py --out <folder> --composition <generated/<id> folder>
        --lyrics <file> [--seeds 104,105] [--variant name='{"guidance_scale": 7}' ...]
        [--voice female] [--kind lead|backing] [--device vulkan]

The composition folder is a Structured Composition take (`score.json` + `take.wav`), e.g. the
one a project's vocals were sung over. Each variant is a set of request overrides on top of
what the engine sends (`job._run_acestep` for a composition's vocal: lego on the base model,
guidance `vocals.GUIDANCE`, the caption from `vocals.caption`). Special keys, not sent to the
model: `caption_extra` (appended to the caption), `caption` (replaces it), `lyrics_mode`
("engine" = `vocals.ace_lyrics`, "sung_only" = no instrumental tags).

For every run the raw ace-synth output is kept (`raw-<variant>-<seed>.wav`) next to the stem
the engine would make of it (`<variant>-<seed>.wav`: gated by `vocals.gate`, peak <= -1 dBFS).
Measured (numbers, no listening judgement):

- pitch and placement (`vocals.measure`), the sung register, voiced time per section;
- pauses: share of the sung span more than 25 dB under the stem's loud level, and the number
  of gaps of at least 150 ms (breaths and rests; a voice that never stops is one of the
  things that sounds machine-made);
- singing in the instrumental sections of the raw output (what the gate has to remove);
- phrase starts: the first voiced moment of each lyric section, in beats from its start;
- onsets against the eighth-note grid;
- stereo (left/right correlation and the side level: a wide, decorrelated voice sounds
  doubled), and the PANNs singing/speech scores when the tagger is installed.

`report.json` uses the `eval_vocals.py` layout, so `eval_asr.py --stem <folder>` transcribes
the stems. Models run in this tool's own process tree (evaluation only).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.config import default_data_dir
from xsample.generation import acestep, post, runtime, vocals

try:  # tools/ is not a package; these are siblings when run as scripts
    from diagnose_vocals import stereo
    from eval_vocals import onsets, tag_scores, timing
except ImportError:  # pragma: no cover
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from diagnose_vocals import stereo
    from eval_vocals import onsets, tag_scores, timing


def pauses(mono: np.ndarray, rate: int, ranges: list[tuple[float, float]]) -> dict[str, Any]:
    hop = int(0.01 * rate)
    seg = np.concatenate([mono[int(a * rate) : int(b * rate)] for a, b in ranges])
    n = len(seg) // hop
    env = 20 * np.log10(np.sqrt(np.mean(seg[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
    quiet = env < np.percentile(env, 95) - 25
    gaps, run = 0, 0
    for q in quiet:
        run = run + 1 if q else 0
        if run == 15:
            gaps += 1
    return {"quiet_fraction": round(float(quiet.mean()), 3), "gaps_150ms": gaps,
            "gaps_per_10s": round(gaps / (n * 0.01 / 10), 2)}  # fmt: skip


def aperiodicity(x: np.ndarray, rate: int = 16000, hop_s: float = 0.01) -> np.ndarray:
    """YIN's cumulative-mean-normalised difference minimum per frame (80-1000 Hz lags): near 0
    for one clean periodic voice, higher for breath, noise or several voices that beat."""
    frame, hop = int(0.04 * rate), int(hop_s * rate)
    lag_max, lag_min = int(rate / 80), int(rate / 1000)
    win = frame + lag_max
    n = 1 + max(0, (len(x) - win) // hop)
    out = np.full(n, np.nan)
    lags = np.arange(lag_max + 1)
    for i in range(n):
        seg = x[i * hop : i * hop + win].astype(np.float64)
        if len(seg) < win or np.sqrt(np.mean(seg[:frame] ** 2)) < 1e-3:
            continue
        head = np.fft.rfft(seg[:frame], 2 * win)
        acf = np.fft.irfft(np.conj(head) * np.fft.rfft(seg, 2 * win))[: lag_max + 1]
        energy = np.concatenate([[0.0], np.cumsum(seg**2)])
        d = energy[frame] + (energy[lags + frame] - energy[lags]) - 2 * acf
        d[0] = 0.0
        cmnd = d * lags / np.maximum(np.cumsum(d), 1e-12)
        out[i] = float(cmnd[lag_min:].min())
    return out


def voice_quality(mono: np.ndarray, rate: int, ranges: list[tuple[float, float]]
                  ) -> dict[str, Any]:  # fmt: skip
    """Periodicity, pitch flatness and vibrato inside the sung span (numbers only)."""
    seg = np.concatenate([mono[int(a * rate) : int(b * rate)] for a, b in ranges])
    x = vocals.resample(seg, rate, 16000)
    ap = aperiodicity(x)
    f0 = vocals.yin(x, 16000)
    loud = np.isfinite(ap)
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1.0) / 440), np.nan)
    # Notes: voiced runs of >= 300 ms whose pitch stays within 1.5 semitones of their median.
    vib_rates, vib_cents, flat = [], [], []
    i = 0
    while i < len(midi):
        if not np.isfinite(midi[i]):
            i += 1
            continue
        j = i
        while (
            j < len(midi)
            and np.isfinite(midi[j])
            and abs(midi[j] - np.nanmedian(midi[i : j + 1])) < 1.5
        ):
            j += 1
        if j - i >= 30:
            seg_m = midi[i:j] - np.polyval(
                np.polyfit(np.arange(j - i), midi[i:j], 1), np.arange(j - i)
            )
            flat.append(float(np.std(seg_m) * 100))
            spec = np.abs(np.fft.rfft(seg_m * np.hanning(len(seg_m)), 512))
            freqs = np.fft.rfftfreq(512, 0.01)
            band = (freqs >= 3.5) & (freqs <= 8.0)
            k = int(np.argmax(spec[band]))
            if spec[band][k] > 2.5 * np.median(spec[1:]) and np.std(seg_m) * 100 > 15:
                vib_rates.append(float(freqs[band][k]))
                vib_cents.append(float(np.std(seg_m) * 100 * np.sqrt(2)))
        i = max(j, i + 1)
    return {
        "aperiodicity_median": round(float(np.nanmedian(ap[loud & (f0 > 0)])), 3)
        if np.any(loud & (f0 > 0))
        else None,
        "notes_300ms": len(flat),
        "note_pitch_wobble_cents_median": round(float(np.median(flat)), 1) if flat else None,
        "notes_with_vibrato": round(len(vib_rates) / len(flat), 2) if flat else None,
        "vibrato_rate_hz_median": round(float(np.median(vib_rates)), 2) if vib_rates else None,
        "vibrato_extent_cents_median": round(float(np.median(vib_cents)), 1) if vib_cents else None,
    }


def phrase_starts(mono: np.ndarray, rate: int, placed: list[vocals.Placed], bpm: float
                  ) -> dict[str, Any]:  # fmt: skip
    """First voiced moment in each lyric section (from 1 s before it), in beats after its start."""
    x = vocals.resample(mono, rate, 16000)
    f0 = vocals.yin(x, 16000)
    beat = 60.0 / bpm
    out = {}
    for p in placed:
        if not p.lines:
            continue
        i0 = max(0, int((p.start_s - 1.0) / 0.01))
        i1 = min(len(f0), int(p.end_s / 0.01))
        v = np.where(f0[i0:i1] > 0)[0]
        # the first run of at least 100 ms voiced
        first = None
        for k in v:
            if np.all(f0[i0 + k : i0 + k + 10] > 0):
                first = (i0 + k) * 0.01
                break
        out[p.name] = None if first is None else round((first - p.start_s) / beat, 2)
    return out


def outside(mono: np.ndarray, rate: int, placed: list[vocals.Placed]) -> dict[str, float]:
    x = vocals.resample(mono, rate, 16000)
    f0 = vocals.yin(x, 16000)
    t = np.arange(len(f0)) * 0.01
    out = {}
    for p in placed:
        if p.lines:
            continue
        inside = (t >= p.start_s) & (t < p.end_s)
        out[p.name] = round(float((f0[inside] > 0).mean()), 3) if inside.any() else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--composition", type=Path, required=True)
    ap.add_argument("--lyrics", type=Path, required=True)
    ap.add_argument("--seeds", default="104")
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--voice", default="female")
    ap.add_argument("--kind", default="lead", choices=("lead", "backing"))
    ap.add_argument("--prompt", default="")
    ap.add_argument("--device", default="vulkan")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = default_data_dir()
    paths = runtime.Paths(data)
    models = data / "models"
    score = json.loads((args.composition / "score.json").read_text("utf-8"))
    backing = out / "backing.wav"
    if not backing.is_file():
        shutil.copyfile(args.composition / "take.wav", backing)
    placed = vocals.place(args.lyrics.read_text("utf-8"), score["sections"])
    ranges = vocals.sung_ranges(placed)
    bpm = float(score["bpm"])
    spec = score["spec"]
    report_path = out / "report.json"
    report: dict[str, Any] = (
        json.loads(report_path.read_text("utf-8")) if report_path.is_file() else {"runs": []}
    )
    report["composition"] = {
        "bpm": bpm, "key": score["key"], "sung_ranges": ranges,
        "sections": [{k: s[k] for k in ("name", "role", "start_s", "end_s")}
                     for s in score["sections"]],
    }  # fmt: skip
    # eval_asr maps [Verse] to the theme and [Chorus] to the peak (its eval_vocals layout).
    (out / "lyrics.txt").write_text(vocals.ace_lyrics(placed), "utf-8")
    back_mono = sf.read(backing, dtype="float32")[0].mean(axis=1)
    report.setdefault("backing", {"pauses": pauses(back_mono, 48000, ranges)})
    variants = [tuple(v.split("=", 1)) for v in args.variant] or [("engine", "{}")]
    for seed in [int(s) for s in args.seeds.split(",")]:
        for name, raw_overrides in variants:
            overrides: dict[str, Any] = json.loads(raw_overrides)
            tag = f"{args.kind}_{name}" if name != "engine" else args.kind
            label = f"{tag}-{seed}"
            work = out / f"work-{label}"
            work.mkdir(exist_ok=True)
            cap = overrides.pop("caption", None) or vocals.caption(
                args.kind, args.voice, str(spec["style"]), bpm, score["key"], args.prompt
            )
            if extra := overrides.pop("caption_extra", ""):
                cap += f", {extra}"
            lyr = vocals.ace_lyrics(placed)
            if overrides.pop("lyrics_mode", "engine") == "sung_only":
                lyr = vocals.ace_lyrics([q for q in placed if q.lines])
            req = {"seed": seed, "bpm": round(bpm), "keyscale": score["key"],
                   "timesignature": "4", "vocal_language": "en", "lyrics": lyr,
                   "guidance_scale": vocals.GUIDANCE, "task_type": "lego",
                   "track": "backing_vocals" if args.kind == "backing" else "vocals",
                   "caption": cap, "synth_model": runtime.DIT_BASE, **overrides}  # fmt: skip
            src = work / "source.wav"
            if not src.is_file():  # as the engine prepares it (job._run_acestep)
                post.ffmpeg_convert(backing, src, 48000, "pcm_s16le", lambda: False)
            started = time.monotonic()
            entry: dict[str, Any] = {"variant": tag, "seed": seed, "request": req}
            try:
                wav, used, _ = acestep.run_synth(
                    paths, work, req, args.device, lambda f, m: None, lambda: False, src
                )
            except Exception as exc:  # recorded; the next run goes on
                entry["error"] = str(exc)
                report["runs"].append(entry)
                continue
            entry["wall_s"] = round(time.monotonic() - started, 1)
            entry["device"] = used
            raw = out / f"raw-{label}.wav"
            shutil.copyfile(wav, raw)
            audio, rate = sf.read(raw, dtype="float32", always_2d=True)
            stem = vocals.gate(audio.T, rate, ranges)
            peak = float(np.abs(stem).max())
            if peak > 0.89:
                stem = stem * (0.89 / peak)
            dst = out / f"{label}.wav"
            sf.write(dst, stem.T, rate, subtype="PCM_24")
            mono_raw = audio.mean(axis=1)
            mono = stem.mean(axis=0)
            entry.update({
                "file": dst.name, "raw": raw.name,
                "pitch": vocals.measure(stem, rate, int(spec["tonic"]), str(spec["mode"]), placed),
                "pauses": pauses(mono, rate, ranges),
                "voice": voice_quality(mono, rate, ranges),
                "raw_voiced_outside_lyrics": outside(mono_raw, rate, placed),
                "phrase_start_beats": phrase_starts(mono_raw, rate, placed, bpm),
                "timing": timing(onsets(mono, rate), bpm, float(score["bar_starts_s"][0])),
                "stereo": stereo(audio.T, rate),
                "tagger": tag_scores(mono, rate, models),
            })  # fmt: skip
            shutil.rmtree(work, ignore_errors=True)
            report["runs"] = [r for r in report["runs"]
                              if not (r["variant"] == tag and r["seed"] == seed)]  # fmt: skip
            report["runs"].append(entry)
            report_path.write_text(json.dumps(report, indent=1), "utf-8")
            keys = ("variant", "seed", "wall_s", "pauses", "raw_voiced_outside_lyrics",
                    "phrase_start_beats")  # fmt: skip
            brief = {k: entry[k] for k in keys}
            brief["median_note"] = entry["pitch"].get("median_note")
            brief["voice"] = entry["voice"]
            brief["stereo"] = entry["stereo"]
            brief["tagger"] = entry["tagger"]
            print(json.dumps(brief), flush=True)
    report_path.write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
