"""Phase 5B: GeneralUser GS piano vs Salamander Grand Piano, same score, same performance.

    uv run python tools/piano_comparison.py --out <folder>

One written score ("Still Waters" acoustic instrumental: D major, 70 bpm, piano + violin,
seed 51) is played two ways (the composer's current playing; the phrase-based performance
layer) and rendered by two renderers (FluidSynth + GeneralUser GS; sfizz + Salamander V3).

Fairness: both renderers render dry (FluidSynth's own reverb and chorus off), then every file
gets the same high-pass and the same X-Sample reverb (`compose_job.room`, deterministic) at the
same settings; no EQ, compression or limiting. Every file is loudness-matched to -23 LUFS
integrated (gain only). The violin in files 5 and 6 is the same rendered file.

Measured per render: wall time, CPU time, peak working set of the renderer process (Windows
GetProcessTimes / GetProcessMemoryInfo on the exited process), real-time factor, the dry
render's sample peak and clipped samples, output format. Per file: loudness, LRA, true peak,
sample peak, the quietest short-term level, spectral centroid. Per renderer: a velocity ladder
(one note at ten velocities) — level and brightness against velocity, which shows whether the
timbre follows the playing (velocity layers) or only the volume.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import ctypes.wintypes as wt
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from xsample.audio import mastering
from xsample.audio.ffmpeg import find_tool
from xsample.config import default_data_dir
from xsample.generation import compose_job, composer, instruments, midi, runtime

RATE = 48000
TARGET = -23.0
SPEC = composer.Spec(
    title="Still Waters - Acoustic Instrumental", style="ballad", bpm=70.0, tonic=2,
    mode="major", duration_s=40.0, instruments=("piano", "violin"), seed=51, form="auto",
)  # fmt: skip


class _Times(ctypes.Structure):
    _fields_ = [("low", wt.DWORD), ("high", wt.DWORD)]


class _Mem(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]  # fmt: skip


def run_measured(argv: list[str], cwd: Path) -> dict[str, float]:
    """Run a renderer and read its CPU time and peak memory from the exited process."""
    import time

    t0 = time.perf_counter()
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, err = proc.communicate()
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{Path(argv[0]).name} failed: {err.decode(errors='replace')[-400:]}")
    handle = int(proc._handle)  # type: ignore[attr-defined]
    c, e, k, u = _Times(), _Times(), _Times(), _Times()
    ctypes.windll.kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in (c, e, k, u)))
    mem = _Mem()
    mem.cb = ctypes.sizeof(_Mem)
    ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(mem), mem.cb)
    cpu = sum(((t.high << 32) | t.low) / 1e7 for t in (k, u))
    return {"wall_s": round(wall, 3), "cpu_s": round(cpu, 3),
            "peak_working_set_mib": round(mem.PeakWorkingSetSize / 2**20, 1)}  # fmt: skip


def render_dry(renderer: str, part: dict[str, Any], work: Path, name: str) -> tuple[Path, dict]:  # type: ignore[type-arg]
    data = default_data_dir()
    paths, ipaths = runtime.Paths(data), instruments.InstrumentPaths(data)
    mid, wav = work / f"{name}.mid", work / f"{name}.dry.wav"
    programs = {part["channel"]: part["program"]}
    controls = list(part["controls"])
    if renderer == "salamander":  # the same ring-out as the composition job gives sfizz
        last = max([c.time for c in controls] + [x.start + x.duration for x in part["notes"]])
        controls.append(midi.Control(last + compose_job.RING_OUT_S, 7, 100, part["channel"]))
    midi.write_midi(mid, part["notes"], programs, controls)
    if renderer == "salamander":
        argv = [str(ipaths.sfizz_render), "--sfz", str(ipaths.salamander_sfz), "--midi", str(mid),
                "--wav", str(wav), "-s", str(RATE), "--use-eot"]  # fmt: skip
    else:
        argv = [str(paths.fluidsynth), "-n", "-i", "-q", "-F", str(wav), "-T", "wav", "-O",
                "float", "-r", str(RATE), "-g", "0.6", "-o", "synth.chorus.active=0",
                "-o", "synth.reverb.active=0", str(paths.soundfont), str(mid)]  # fmt: skip
    stats = run_measured(argv, work)
    info = sf.info(wav)
    x, _ = sf.read(wav, dtype="float32", always_2d=True)
    stats.update({
        "format": f"{info.subtype}, {info.samplerate} Hz, {info.channels} ch",
        "audio_s": round(info.frames / info.samplerate, 2),
        "realtime_factor": round(info.frames / info.samplerate / max(stats["wall_s"], 1e-3), 1),
        "dry_sample_peak_dbfs": round(20 * np.log10(max(float(np.abs(x).max()), 1e-9)), 2),
        "dry_clipped_samples": int(np.sum(np.abs(x) >= 0.999)),
    })  # fmt: skip
    return wav, stats


def finish(dry: Path, out: Path, part: dict[str, Any], score: dict[str, Any]) -> Path:
    """Same high-pass and same X-Sample reverb for every renderer; float, unlevelled."""
    work = dry.parent
    roomy = work / f"{out.stem}.room.wav"
    reverb = score["reverb"]
    compose_job.room(dry, roomy, RATE, float(reverb["room-size"]),
                     compose_job.sfizz_reverb_mix(part, reverb))  # fmt: skip
    hp = work / f"{out.stem}.hp.wav"
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(roomy), "-ac", "2",
         "-af", f"highpass=f={part['highpass_hz']}:poles=2", "-c:a", "pcm_f32le", str(hp)],
        check=True,
    )  # fmt: skip
    roomy.unlink()
    return hp


def matched(src: Path, dst: Path, seconds: float) -> dict[str, Any]:
    """Same length and the same 1 s fade-out for every file, then a gain-only match."""
    cut = src.with_suffix(".cut.wav")
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src),
         "-af", f"apad,atrim=0:{seconds:.3f},afade=t=out:st={seconds - 1:.3f}:d=1",
         "-c:a", "pcm_f32le", str(cut)],
        check=True,
    )  # fmt: skip
    loud = mastering.loudness(cut)["integrated_lufs"] or TARGET
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(cut),
         "-af", f"volume={TARGET - loud:.3f}dB", "-c:a", "pcm_s24le", str(dst)],
        check=True,
    )  # fmt: skip
    cut.unlink()
    m = mastering.ebur128(dst)
    x, sr = sf.read(dst, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    spec = np.abs(np.fft.rfft(mono[: sr * 30] * np.hanning(min(len(mono), sr * 30))))
    freqs = np.fft.rfftfreq(min(len(mono), sr * 30), 1 / sr)
    st = [v for v in m["short_term_lufs"] if v > -120]
    return {
        "file": dst.name, "gain_db": round(TARGET - loud, 2),
        "integrated_lufs": m["integrated_lufs"], "loudness_range_lu": m["loudness_range_lu"],
        "true_peak_dbtp": m["true_peak_dbtp"],
        "sample_peak_dbfs": round(20 * np.log10(max(float(np.abs(x).max()), 1e-9)), 2),
        "clipped_samples": int(np.sum(np.abs(x) >= 0.999)),
        "short_term_min_lufs": round(min(st), 1) if st else None,
        "spectral_centroid_hz": round(float((spec * freqs).sum() / spec.sum())),
    }  # fmt: skip


def ladder(renderer: str, work: Path) -> list[dict[str, float]]:
    """C4 at ten velocities, 1.5 s apart: level and brightness of each attack."""
    vels = [12, 24, 36, 48, 60, 72, 84, 96, 108, 120]
    part = {"channel": 0, "program": 0,
            "notes": [midi.Note(0.5 + 1.5 * i, 1.2, 60, v) for i, v in enumerate(vels)],
            "controls": [midi.Control(16.5, 7, 100)]}  # fmt: skip
    wav, _ = render_dry(renderer, part, work, f"ladder-{renderer}")
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    rows = []
    for i, v in enumerate(vels):
        s = int((0.5 + 1.5 * i) * sr)
        seg = mono[s : s + int(0.25 * sr)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1 / sr)
        rows.append({"velocity": v,
                     "rms_dbfs": round(20 * np.log10(float(np.sqrt(np.mean(seg**2))) + 1e-12), 1),
                     "centroid_hz": round(float((spec * freqs).sum() / spec.sum()))})  # fmt: skip
    wav.unlink()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out, work = args.out, args.out / "work"
    work.mkdir(parents=True, exist_ok=True)
    ipaths = instruments.InstrumentPaths(default_data_dir())
    instruments.verify(ipaths, "salamander", lambda: None)
    score = composer.compose(SPEC)
    phrased = copy.deepcopy(score)
    compose_job.apply_performance(phrased)
    piano = {"current": next(p for p in score["parts"] if p["slug"] == "piano"),
             "phrased": next(p for p in phrased["parts"] if p["slug"] == "piano")}  # fmt: skip
    report: dict[str, Any] = {
        "score": {"title": SPEC.title, "bpm": SPEC.bpm, "key": score["key"], "seed": SPEC.seed,
                  "total_s": score["total_s"], "piano_notes": len(piano["current"]["notes"])},
        "fairness": "dry renders; same high-pass and X-Sample reverb for both; no EQ, "
        "compression or limiting; gain-only match to -23 LUFS",
        "renders": {}, "files": {},
    }  # fmt: skip
    finished: dict[str, Path] = {}
    length = float(score["total_s"]) + compose_job.RING_OUT_S  # every file, faded the same way
    names = {
        ("soundfont", "current"): "1 GeneralUser GS piano - current performance",
        ("soundfont", "phrased"): "2 GeneralUser GS piano - phrase-based performance",
        ("salamander", "current"): "3 Salamander piano - current performance",
        ("salamander", "phrased"): "4 Salamander piano - phrase-based performance",
    }
    for (renderer, playing), name in names.items():
        dry, stats = render_dry(renderer, piano[playing], work, f"{renderer}-{playing}")
        report["renders"][name] = stats
        finished[name] = finish(dry, out / f"{name}.wav", piano[playing], phrased)
        report["files"][name] = matched(finished[name], out / f"{name}.wav", length)
        dry.unlink()
    violin_part = next(p for p in phrased["parts"] if p["slug"] == "violin")
    vdry, vstats = render_dry("soundfont", violin_part, work, "violin-phrased")
    report["renders"]["violin (GeneralUser GS, phrased)"] = vstats
    violin = finish(vdry, work / "violin.wav", violin_part, phrased)
    vdry.unlink()
    # Each instrument at its composition level (target_lufs), as the composition job does.
    for label, src in (("5 Still Waters acoustic instrumental - Salamander piano + existing violin",
                        finished[names[("salamander", "phrased")]]),
                       ("6 Still Waters acoustic instrumental - existing piano and violin",
                        finished[names[("soundfont", "phrased")]])):  # fmt: skip
        frames = round(length * RATE)
        mix = np.zeros((frames, 2), np.float32)
        for path, part in ((src, piano["phrased"]), (violin, violin_part)):
            loud = mastering.loudness(path)["integrated_lufs"] or -30.0
            x, _ = sf.read(path, dtype="float32", always_2d=True)
            n = min(frames, len(x))
            mix[:n] += x[:n] * 10 ** ((float(part["target_lufs"]) - loud) / 20)
        tmp = work / f"{label}.mix.wav"
        sf.write(tmp, mix, RATE, subtype="FLOAT")
        report["files"][label] = matched(tmp, out / f"{label}.wav", length)
        report["files"][label]["unlevelled_mix_sample_peak_dbfs"] = round(
            20 * np.log10(max(float(np.abs(mix).max()), 1e-9)), 2
        )
        tmp.unlink()
    report["velocity_ladder"] = {r: ladder(r, work) for r in ("soundfont", "salamander")}
    for path in work.iterdir():
        path.unlink()
    work.rmdir()
    (out / "comparison.json").write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
