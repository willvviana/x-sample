"""HTDemucs research evaluation (docs/SEPARATION_EVAL_PROTOCOL.md). RESEARCH ONLY.

    uv run python tools/eval_htdemucs.py parity   [--backend cpu|directml]
    uv run python tools/eval_htdemucs.py bench    --seconds 60 [--backend ...]
    uv run python tools/eval_htdemucs.py directml
    uv run python tools/eval_htdemucs.py babyslakh --root <babyslakh_16k> --tracks 1-5 --out r.json

Each command prints one JSON document. Metrics are the NumPy SDR/SI-SDR of
xsample.separation.metrics: not museval BSS-Eval, not comparable to published numbers.
BabySlakh is 16 kHz, mono and MIDI-rendered: its results say nothing about real recordings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

from xsample.audio.ffmpeg import find_tool
from xsample.runtime import win_gpu
from xsample.separation import htdemucs, metrics
from xsample.separation.engine import ArraySource, CollectingSink, plan, separate_stream

SR = htdemucs.SAMPLE_RATE
SEG = htdemucs.SEGMENT
DATA_RATE = 16000
MAX_LAG = SR // 20  # 50 ms


def reference() -> tuple[np.ndarray, np.ndarray]:
    with np.load(htdemucs.model_path().with_name("reference.npz")) as ref:
        return ref["mix"], ref["stems"]


class MemoryWatch:
    """Peak RSS and peak dedicated GPU memory of this process, sampled in the background."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.rss = 0
        self.vram: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        self.rss = max(self.rss, self.process.memory_info().rss)
        for usage in win_gpu.process_gpu_memory(os.getpid()):
            key = f"{usage.luid[0]:x}:{usage.luid[1]:x}"
            self.vram[key] = max(self.vram.get(key, 0), usage.dedicated_bytes)

    def _run(self) -> None:
        while not self._stop.wait(0.25):
            self._sample()

    def __enter__(self) -> MemoryWatch:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def report(self) -> dict[str, Any]:
        names = {f"{a.luid[0]:x}:{a.luid[1]:x}": a.name for a in win_gpu.dxgi_adapters()}
        return {
            "peak_rss_mib": round(self.rss / 2**20, 1),
            "peak_wset_mib": round(self.process.memory_info().peak_wset / 2**20, 1),
            "peak_dedicated_vram_mib": {
                names.get(k, k): round(v / 2**20, 1) for k, v in self.vram.items() if v
            },
        }


class GeneratedSource:
    """Deterministic stereo test audio computed from the sample index: nothing is stored."""

    def __init__(self, seconds: float) -> None:
        self.length = round(seconds * SR)

    def read(self, start: int, count: int) -> np.ndarray:
        n = np.arange(start, start + count, dtype=np.float64)
        t = n / SR
        beat = np.exp(-((t * 2.0) % 1.0) * 25.0)
        noise = np.sin(n * 12.9898 + np.sin(n * 0.37) * 43758.5453)  # cheap, index-determined
        left = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 55 * t)
        right = 0.2 * np.sin(2 * np.pi * 277.2 * t) + 0.2 * np.sin(2 * np.pi * 55 * t)
        out = np.stack([left + 0.3 * beat * noise, right + 0.25 * beat * noise])
        out[:, n >= self.length] = 0.0
        return out.astype(np.float32)


class CountingSink:
    """Checks what the engine promises (in order, finite) and keeps nothing."""

    def __init__(self) -> None:
        self.samples: dict[str, int] = {}

    def write(self, stem: str, samples: np.ndarray) -> None:
        self.samples[stem] = self.samples.get(stem, 0) + samples.shape[1]


class TimedSeparator:
    def __init__(self, inner: htdemucs.HTDemucsSeparator) -> None:
        self.inner = inner
        self.info = inner.info
        self.times: list[float] = []

    def separate(self, segment: np.ndarray) -> dict[str, np.ndarray]:
        started = time.perf_counter()
        out = self.inner.separate(segment)
        self.times.append(time.perf_counter() - started)
        return out


def timing(times: list[float], audio_seconds: float, wall: float) -> dict[str, Any]:
    return {
        "segments": len(times),
        "first_segment_s": round(times[0], 3),
        "median_segment_s": round(float(np.median(times[1:] or times)), 3),
        "max_segment_s": round(max(times), 3),
        "wall_s": round(wall, 2),
        "real_time_factor": round(wall / audio_seconds, 3),  # wall / audio; below 1 is faster
    }


def cmd_parity(args: argparse.Namespace) -> dict[str, Any]:
    mix, stems = reference()
    started = time.perf_counter()
    separator = htdemucs.HTDemucsSeparator(args.backend)
    load_s = time.perf_counter() - started
    first = separator.separate(mix)
    second = separator.separate(mix)
    return {
        "backend": args.backend,
        "load_s": round(load_s, 2),
        "snr_db_vs_pytorch": {
            name: round(metrics.sdr(stems[i], first[name]), 2)
            for i, name in enumerate(htdemucs.SOURCES)
        },
        "deterministic": all(np.array_equal(first[n], second[n]) for n in htdemucs.SOURCES),
        "max_abs_difference_between_runs": float(
            max(np.max(np.abs(first[n] - second[n])) for n in htdemucs.SOURCES)
        ),
    }


def cmd_bench(args: argparse.Namespace) -> dict[str, Any]:
    source = GeneratedSource(args.seconds)
    sink = CountingSink()
    with MemoryWatch() as watch:
        started = time.perf_counter()
        separator = TimedSeparator(htdemucs.HTDemucsSeparator(args.backend))
        load_s = time.perf_counter() - started
        report = separate_stream(separator, source, sink, overlap=args.overlap)
        wall = time.perf_counter() - started
    return {
        "backend": args.backend,
        "audio_s": args.seconds,
        "overlap": report.overlap,
        "load_s": round(load_s, 2),
        **timing(separator.times, args.seconds, wall),
        "output_length_equals_input": all(v == source.length for v in sink.samples.values()),
        "resum_error_db": None
        if report.resum_error_db is None
        else round(report.resum_error_db, 2),
        **watch.report(),
    }


def cmd_directml(args: argparse.Namespace) -> dict[str, Any]:
    """The separator's own gate: strict, profiled first segment, parity with CPU."""
    del args
    mix, stems = reference()
    with MemoryWatch() as watch:
        started = time.perf_counter()
        separator = htdemucs.HTDemucsSeparator("directml")
        first = separator.separate(mix)
        verify_s = time.perf_counter() - started
        times = []
        for _ in range(3):
            started = time.perf_counter()
            again = separator.separate(mix)
            times.append(round(time.perf_counter() - started, 3))
    return {
        "backend_report": separator.backend_report,
        "load_and_verify_s": round(verify_s, 2),
        "segment_s": times,
        "snr_db_vs_pytorch": {
            n: round(metrics.sdr(stems[i], again[n]), 2) for i, n in enumerate(htdemucs.SOURCES)
        },
        "repeatable": all(np.array_equal(first[n], again[n]) for n in htdemucs.SOURCES),
        "finite": all(bool(np.isfinite(again[n]).all()) for n in htdemucs.SOURCES),
        **watch.report(),
    }


# --- BabySlakh ------------------------------------------------------------------------------


def resample(audio: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """(channels, samples) through FFmpeg's soxr resampler; length is rounded to the ratio."""
    want = round(audio.shape[1] * rate_out / rate_in)
    with tempfile.TemporaryDirectory(prefix="xsample-eval-") as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        sf.write(src, audio.T, rate_in, subtype="FLOAT")
        subprocess.run(
            [
                find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src),
                "-af", "aresample=resampler=soxr:precision=28", "-ar", str(rate_out),
                "-c:a", "pcm_f32le", str(dst),
            ],
            check=True,
        )  # fmt: skip
        out = sf.read(dst, dtype="float32", always_2d=True)[0].T
    fixed = np.zeros((audio.shape[0], want), dtype=np.float32)
    fixed[:, : min(want, out.shape[1])] = out[:, :want]
    return fixed


def stem_groups(track: Path) -> dict[str, list[Path]]:
    """Slakh stems mapped to the model's sources. Slakh has no vocals."""
    meta = (track / "metadata.yaml").read_text("utf-8")
    groups: dict[str, list[Path]] = {"drums": [], "bass": [], "other": []}
    # Anchored per line: a pattern that consumed the newline before "  Sxx:" skipped every
    # second stem (the previous block had already eaten it).
    for block in re.finditer(r"(?m)^  (S\d\d):\n((?:    .*\n?)+)", meta):
        path = track / "stems" / f"{block.group(1)}.wav"
        if not path.is_file():
            continue  # not rendered
        body = block.group(2)
        if re.search(r"is_drum: true", body):
            groups["drums"].append(path)
        elif re.search(r"inst_class: Bass\s*\n", body):
            groups["bass"].append(path)
        else:
            groups["other"].append(path)
    return groups


def mono(path: Path) -> np.ndarray:
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    assert rate == DATA_RATE, (path, rate)
    return data.mean(axis=1)


def db(ratio: float) -> float | None:
    return None if ratio <= 0 or not math.isfinite(ratio) else round(10 * math.log10(ratio), 2)


def num(value: float) -> float | None:
    return None if math.isnan(value) else (value if math.isinf(value) else round(value, 2))


def score(ref: np.ndarray, est: np.ndarray) -> dict[str, Any]:
    r, e = ref[None], est[None]
    median, used, skipped = metrics.windowed_median(metrics.sdr, r, e, DATA_RATE)
    return {
        "sdr_db": num(metrics.sdr(r, e)),
        "si_sdr_db": num(metrics.si_sdr(r, e)),
        "sdr_median_1s_db": num(median),
        "windows_used": used,
        "windows_silent": skipped,
    }


def join_ratio(stem: np.ndarray, hop: int) -> dict[str, float] | None:
    """Sample-to-sample steps at segment joins against the stem's 99th percentile step.

    `joins` is the protocol's criterion (largest step at a join / 99th percentile; pass at
    1.0 or less). `control` is the same number at points half a hop away from every join:
    the largest of a few dozen ordinary samples often exceeds a 99th percentile by itself, so
    a join is only suspect when it stands out from the control.
    """
    steps = np.abs(np.diff(stem.mean(axis=0)))
    joins = np.arange(hop, steps.size, hop)
    typical = float(np.percentile(steps, 99.0))
    if joins.size == 0 or typical <= 0:
        return None
    return {
        "joins": round(float(steps[joins - 1].max()) / typical, 3),
        "control": round(float(steps[joins - 1 - hop // 2].max()) / typical, 3),
    }


def evaluate_track(track: Path, separator: TimedSeparator, overlap: float) -> dict[str, Any]:
    groups = stem_groups(track)
    length = sf.info(track / "mix.wav").frames
    refs = {
        name: (np.sum([mono(p) for p in paths], axis=0) if paths else np.zeros(length, np.float32))
        for name, paths in groups.items()
    }
    mix16 = refs["drums"] + refs["bass"] + refs["other"]
    rendered = len(list((track / "stems").glob("S*.wav")))
    if sum(len(v) for v in groups.values()) != rendered:
        raise RuntimeError(f"{track.name}: mapped stems do not cover the {rendered} stem files")
    file_mix = mono(track / "mix.wav")
    energy = float(mix16 @ mix16)
    out: dict[str, Any] = {
        "track": track.name,
        "seconds": round(length / DATA_RATE, 1),
        "stems_in_group": {k: len(v) for k, v in groups.items()},
        "stem_sum_vs_mix_wav_db": db(float((mix16 - file_mix) @ (mix16 - file_mix)) / energy),
    }

    mix44 = resample(mix16[None], DATA_RATE, SR)
    stereo = np.repeat(mix44, 2, axis=0)
    separator.times.clear()
    sink = CollectingSink()
    started = time.perf_counter()
    report = separate_stream(separator, ArraySource(stereo), sink, overlap=overlap)
    wall = time.perf_counter() - started
    estimates = sink.stems()
    out.update(timing(separator.times, length / DATA_RATE, wall))
    out["output_length_equals_input"] = all(v.shape == stereo.shape for v in estimates.values())
    out["resum_error_db"] = report.resum_error_db and round(report.resum_error_db, 2)
    out["peak_abs"] = {k: round(float(np.abs(v).max()), 3) for k, v in estimates.items()}
    out["channel_difference_db"] = {
        # The input is dual mono, so the two output channels should agree.
        k: db(float(np.sum((v[0] - v[1]) ** 2)) / max(float(np.sum(v**2)), 1e-30))
        for k, v in estimates.items()
    }
    out["join_step_ratio"] = {k: join_ratio(v, report.hop_samples) for k, v in estimates.items()}

    out["stems"] = {}
    for name, ref in refs.items():
        ref44 = resample(ref[None], DATA_RATE, SR)
        est44 = estimates[name].mean(axis=0, keepdims=True)
        est16 = resample(est44, SR, DATA_RATE)[0]
        entry = score(ref, est16)
        entry["lag_samples_44k"] = metrics.best_lag(ref44, est44, MAX_LAG) if ref.any() else None
        entry["baseline_mix_as_estimate"] = score(ref, mix16)
        entry["resampler_ceiling_sdr_db"] = num(
            metrics.sdr(ref[None], resample(ref44, SR, DATA_RATE))
        )
        out["stems"][name] = entry
    vocals16 = resample(estimates["vocals"].mean(axis=0, keepdims=True), SR, DATA_RATE)[0]
    out["vocals_leak_db_re_mix"] = db(float(vocals16 @ vocals16) / energy)
    return out


def summarize(tracks: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for stem in ("drums", "bass", "other"):
        for key in ("sdr_db", "si_sdr_db", "sdr_median_1s_db"):
            values = [
                (t["stems"][stem][key], t["track"])
                for t in tracks
                if t["stems"][stem][key] is not None
            ]
            if not values:
                continue
            numbers = [v for v, _ in values]
            worst = min(values)
            summary[f"{stem}.{key}"] = {
                "median": round(float(np.median(numbers)), 2),
                "worst": worst[0],
                "worst_track": worst[1],
                "tracks": len(values),
            }
        base = [t["stems"][stem]["baseline_mix_as_estimate"]["sdr_db"] for t in tracks]
        base = [b for b in base if b is not None]
        if base:
            summary[f"{stem}.baseline_sdr_db_median"] = round(float(np.median(base)), 2)
    leaks = [t["vocals_leak_db_re_mix"] for t in tracks if t["vocals_leak_db_re_mix"] is not None]
    summary["vocals_leak_db_re_mix"] = {"median": float(np.median(leaks)), "worst": max(leaks)}
    lags = [
        s["lag_samples_44k"]
        for t in tracks
        for s in t["stems"].values()
        if s["lag_samples_44k"] is not None
    ]
    summary["lags_all_zero"] = all(lag == 0 for lag in lags)
    summary["lags_nonzero"] = sorted({lag for lag in lags if lag != 0})
    summary["real_time_factor_median"] = float(np.median([t["real_time_factor"] for t in tracks]))
    summary["output_length_equals_input"] = all(t["output_length_equals_input"] for t in tracks)
    summary["worst_resum_error_db"] = max(t["resum_error_db"] for t in tracks)
    return summary


def cmd_babyslakh(args: argparse.Namespace) -> dict[str, Any]:
    first, last = (int(v) for v in args.tracks.split("-"))
    separator = TimedSeparator(htdemucs.HTDemucsSeparator(args.backend))
    tracks = []
    with MemoryWatch() as watch:
        for index in range(first, last + 1):
            result = evaluate_track(Path(args.root) / f"Track{index:05d}", separator, args.overlap)
            tracks.append(result)
            print(f"{result['track']} done, rtf {result['real_time_factor']}", file=sys.stderr)
    hop, _ = plan(SEG * 4, SEG, args.overlap)
    return {
        "dataset": "BabySlakh 16 kHz mono, MIDI-rendered; no vocals; not real recordings",
        "metric": "NumPy SDR / SI-SDR (xsample.separation.metrics); not museval",
        "model": htdemucs.identity(),
        "backend": args.backend,
        "tracks_range": args.tracks,
        "overlap": args.overlap,
        "hop_samples": hop,
        "summary": summarize(tracks),
        **watch.report(),
        "tracks": tracks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (
        ("parity", cmd_parity),
        ("bench", cmd_bench),
        ("directml", cmd_directml),
        ("babyslakh", cmd_babyslakh),
    ):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--backend", default="cpu", choices=["cpu", "directml"])
        p.add_argument("--overlap", type=float, default=htdemucs.OVERLAP)
        p.add_argument("--out", type=Path)
        if name == "bench":
            p.add_argument("--seconds", type=float, default=60.0)
        if name == "babyslakh":
            p.add_argument("--root", required=True)
            p.add_argument("--tracks", default="1-5")
    args = parser.parse_args()
    result = args.func(args)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        result.pop("tracks", None)
        text = json.dumps(result, indent=2)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
