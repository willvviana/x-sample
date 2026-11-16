"""Phase 4: sung vocals over a short Structured Composition, measured (ADR-0029).

    uv run python tools/eval_vocals.py --out <folder> [--seeds 3,4,5] [--seconds 50]
        [--device vulkan] [--variants lead,backing,lead_nogate,cover_extract,text_extract]

Writes a composition (rule-based, FluidSynth) with a verse and a chorus, then has the installed
ACE-Step 1.5 (acestep.cpp) sing fixed test lyrics over it, and measures each vocal stem:

- level: peak, clipped samples;
- singing or speech: PANNs tagger mean scores (an indication, not a verdict);
- pitch (YIN, `generation/vocals.measure`): voiced fraction, distance from the nearest
  semitone, fraction of voiced time on the key's scale, fraction of held notes, range;
- placement: voiced fraction inside each section (sections with lyrics against the others);
- timing: onsets against the eighth-note grid (a random onset lands 1/4 eighth away);
- the backing alone through the same measurements, as the floor.

Variants: `lead` and `backing` are what the engine does (lego on the base model, then the
stem silenced outside the sections with lyrics); `lead_nogate` is lego without that; the
`*_extract` variants make a whole song with vocals and pull the vocal out with ACE-Step's
`extract` (the 2026-11-17 baseline showed them far weaker; kept for comparison).

Intelligibility (do the sung words match the lyrics) needs a speech recogniser and is not
measured here. Nothing here is a listening judgement. Models run in this tool's own process.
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
from xsample.generation import acestep, compose_job, runtime, vocals

LYRICS = """[Verse]
Morning light on the window
Coffee cooling in my hand
Every road I never wandered
Brings me back to where I stand

[Chorus]
Hold on, hold on
The night is almost gone
Hold on, hold on
We sing until the dawn"""


def crop_spans(
    placed: list[vocals.Placed], per_section: bool
) -> list[tuple[float, float, list[vocals.Placed]]]:
    """Stretches of the piece to sing over (lead_crop variants; rejected 2026-11-17: the
    words got worse), each with the sections whose lines it carries."""
    sung = [p for p in placed if p.lines]
    groups = [[p] for p in sung] if per_section else ([sung] if sung else [])
    end = max((p.end_s for p in placed), default=0.0)
    return [(max(0.0, g[0].start_s - 0.7), min(end, g[-1].end_s + 2.0), g) for g in groups]


def onsets(x: np.ndarray, rate: int) -> np.ndarray:
    """Onset times (s) from rises of a log-energy envelope (10 ms hops, 80 ms apart)."""
    hop = int(0.01 * rate)
    n = len(x) // hop
    env = np.log1p(1000 * np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)))
    flux = np.maximum(0, np.diff(env, prepend=env[0]))
    thr = np.median(flux) + 2.0 * np.std(flux)
    out: list[int] = []
    for i in range(1, n - 1):
        peak = flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]
        if peak and (not out or i - out[-1] >= 8):
            out.append(i)
    return np.array(out) * 0.01


def timing(times: np.ndarray, bpm: float, offset: float) -> dict[str, Any]:
    if len(times) < 4:
        return {"onsets": len(times)}
    eighth = 30.0 / bpm
    phase = ((times - offset) / eighth) % 1.0
    dist = np.minimum(phase, 1 - phase) * eighth
    return {
        "onsets": len(times),
        "mean_ms_from_eighth_grid": round(1000 * float(dist.mean()), 1),
        "random_expectation_ms": round(1000 * eighth / 4, 1),
    }


def tag_scores(mono: np.ndarray, rate: int, models: Path) -> dict[str, float]:
    from xsample.analysis import tagger

    if not tagger.installed(models):
        return {}
    y = vocals.resample(mono, rate, 32000).astype(np.float32)
    stream = tagger.LogMelStream()
    mel = np.concatenate([stream.push(y), stream.finish()])
    t = tagger.Tagger(models, "cpu")
    try:
        _starts, scores, _ = t.tag(mel)
    finally:
        t.close()
    names = [label.name for label in tagger.LABELS]
    mean = scores.mean(axis=0)
    return {k: round(float(mean[names.index(k)]), 3) for k in ("Singing", "Speech")}


def measure(
    path: Path, score: dict[str, Any], placed: list[vocals.Placed], models: Path
) -> dict[str, Any]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    data = audio.T
    mono = data.mean(axis=0)
    peak = float(np.abs(data).max())
    spec = score["spec"]
    first = float(score["bar_starts_s"][0])
    return {
        "peak_dbfs": round(20 * np.log10(peak), 2) if peak > 0 else None,
        "clipped_samples": int((np.abs(data) >= 0.9999).sum()),
        "tagger": tag_scores(mono, rate, models),
        "pitch": vocals.measure(data, rate, int(spec["tonic"]), str(spec["mode"]), placed),
        "timing": timing(onsets(mono, rate), float(score["bpm"]), first),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", default="lead,backing")
    ap.add_argument("--seeds", default="3")
    ap.add_argument("--seconds", type=float, default=50.0)
    ap.add_argument("--device", default="vulkan")
    ap.add_argument("--voice", default="female")
    ap.add_argument("--caption-voice", default="", help="replaces the voice words of the caption")
    ap.add_argument("--guidance", type=float, default=0.0, help="DiT guidance (0 = default)")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = default_data_dir()
    paths = runtime.Paths(data)
    models = data / "models"
    report: dict[str, Any] = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}

    project = out / "project"
    project.mkdir(exist_ok=True)
    run_id = "0" * 32
    params = {
        "title": "Vocal baseline", "style": "pop", "bpm": 128.0, "tonic": 9, "mode": "minor",
        "duration_s": args.seconds, "seed": 3, "instruments": ["piano", "bass", "drums"],
        "project_dir": str(project), "data_dir": str(data), "sample_rate": 48000,
        "run_id": run_id,
    }  # fmt: skip
    t0 = time.monotonic()
    shutil.rmtree(compose_job.take_dir(project, run_id), ignore_errors=True)
    compose_job.run_composition(params, lambda f, m: None, lambda: False)
    folder = compose_job.take_dir(project, run_id)
    score = json.loads((folder / compose_job.SCORE).read_text("utf-8"))
    backing = out / "backing.wav"
    shutil.copyfile(folder / compose_job.TAKE_AUDIO, backing)
    placed = vocals.place(LYRICS, score["sections"])
    ace = vocals.ace_lyrics(placed)
    ranges = vocals.sung_ranges(placed)
    (out / "lyrics.txt").write_text(ace, "utf-8")
    report["composition"] = {
        "seconds": score["total_s"], "bpm": score["bpm"], "key": score["key"],
        "sections": [{k: s[k] for k in ("name", "role", "start_s", "end_s")}
                     for s in score["sections"]],
        "render_s": round(time.monotonic() - t0, 1), "lyrics_sent": ace, "sung_ranges": ranges,
    }  # fmt: skip
    report["backing_measurements"] = measure(backing, score, placed, models)
    print("backing", json.dumps(report["backing_measurements"])[:600], flush=True)

    for seed in [int(s) for s in args.seeds.split(",")]:
        for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
            entry: dict[str, Any] = {"variant": variant, "seed": seed}
            name = f"{variant}-{seed}"
            work = out / f"work-{name}"
            work.mkdir(exist_ok=True)
            started = time.monotonic()

            def synth(
                req: dict[str, Any], src: Path | None, ref: Path | None = None, w: Path = work
            ) -> tuple[Path, str]:
                wav, used, _ = acestep.run_synth(
                    paths, w, req, args.device, lambda f, m: None, lambda: False, src, ref
                )
                return wav, used

            try:
                kind = "backing" if variant == "backing" else "lead"
                cap = vocals.caption(kind, args.voice, "pop", score["bpm"], score["key"], "")
                if args.caption_voice:
                    cap = args.caption_voice + cap[cap.index(",") :]
                common = {
                    "seed": seed, "bpm": round(score["bpm"]), "keyscale": score["key"],
                    "timesignature": "4", "vocal_language": "en", "lyrics": ace,
                }  # fmt: skip
                if args.guidance > 0:
                    common["guidance_scale"] = args.guidance
                if variant in ("lead", "backing", "lead_nogate", "lead_plain"):
                    track = "backing_vocals" if kind == "backing" else "vocals"
                    req = {**common, "task_type": "lego", "track": track, "caption": cap,
                           "synth_model": runtime.DIT_BASE}  # fmt: skip
                    if variant == "lead_plain":  # only the sung parts, no [Intro]/[Outro] tags
                        req["lyrics"] = vocals.ace_lyrics([q for q in placed if q.lines])
                    wav, used = synth(req, backing)
                elif variant in ("lead_crop", "lead_crop_sections"):
                    # lego over the backing cut to the sung span (or to each sung section):
                    # the model hears only the music it should sing over, then the result
                    # is put back at its place. (lego regions do not work in the pinned
                    # acestep.cpp: the region's frames are never set for lego.)
                    full, r = sf.read(backing, dtype="float32", always_2d=True)
                    total = np.zeros((full.shape[1], full.shape[0]), np.float32)
                    for gi, (a, b, group) in enumerate(
                        crop_spans(placed, variant == "lead_crop_sections")
                    ):
                        w = work / f"g{gi}"
                        w.mkdir(exist_ok=True)
                        i, j = int(a * r), min(len(full), int(b * r))
                        sf.write(w / "crop.wav", full[i:j], r, subtype="FLOAT")
                        req = {**common, "lyrics": vocals.ace_lyrics(group), "task_type": "lego",
                               "track": "vocals", "caption": cap,
                               "synth_model": runtime.DIT_BASE}  # fmt: skip
                        part_wav, used = synth(req, w / "crop.wav", None, w)
                        y, _ = sf.read(part_wav, dtype="float32", always_2d=True)
                        n = min(len(y), j - i)
                        placed_y = np.zeros_like(total)
                        placed_y[:, i : i + n] = y[:n].T
                        total += vocals.gate(placed_y, r, vocals.sung_ranges(group))
                    wav = work / "joined.wav"
                    sf.write(wav, total.T, r, subtype="FLOAT")
                else:
                    if variant == "cover_extract":
                        song_req = {**common, "task_type": "cover-nofsq",
                                    "audio_cover_strength": 0.4, "caption": f"pop song, {cap}",
                                    "synth_model": runtime.DIT_BASE}  # fmt: skip
                        song, used = synth(song_req, backing, backing)
                    else:
                        song_req = {**common, "task_type": "text2music",
                                    "duration": score["total_s"], "caption": f"pop song, {cap}",
                                    "synth_model": runtime.DIT_TURBO}  # fmt: skip
                        song, used = synth(song_req, None)
                    keep = work / "song.wav"
                    shutil.copyfile(song, keep)
                    ex = {"seed": seed, "task_type": "extract", "track": "vocals",
                          "caption": "vocals", "lyrics": ace,
                          "synth_model": runtime.DIT_BASE}  # fmt: skip
                    wav, _ = synth(ex, keep)
                audio, rate = sf.read(wav, dtype="float32", always_2d=True)
                stem = audio.T
                if variant in ("lead", "backing", "lead_plain"):
                    stem = vocals.gate(stem, rate, ranges)
                peak = float(np.abs(stem).max())
                if peak > 0.89:  # the engine's take limit (-1 dBFS)
                    stem = stem * (0.89 / peak)
                dst = out / f"{name}.wav"
                sf.write(dst, stem.T, rate, subtype="PCM_24")
                entry.update({
                    "seconds": round(time.monotonic() - started, 1), "device": used,
                    "file": dst.name, "raw_peak_dbfs": round(20 * np.log10(peak), 2),
                })  # fmt: skip
                entry["measurements"] = measure(dst, score, placed, models)
                # The vocal with the backing, for listening.
                mix_b, _ = sf.read(backing, dtype="float32", always_2d=True)
                n = min(len(mix_b), stem.shape[1])
                both = mix_b[:n] * 0.8 + stem.T[:n] * 0.9
                both = both / max(1.0, float(np.abs(both).max()) / 0.89)
                sf.write(out / f"{name}-with-backing.wav", both, rate, subtype="PCM_24")
            except Exception as exc:  # one variant failing must not stop the others
                entry["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                shutil.rmtree(work, ignore_errors=True)
            report["runs"].append(entry)
            (out / "report.json").write_text(json.dumps(report, indent=1), "utf-8")
            print(json.dumps(entry)[:1400], flush=True)


if __name__ == "__main__":
    main()
