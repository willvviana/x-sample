"""Measure how long the engine takes to render a preview of N audible tracks.

Not a pass/fail test: it records render+encode time, preview size and clipping for 2, 8 and 16
tracks of 60 s and 120 s (the preview limit), with every track in its own float32 stereo file like
the stems the editor places. Results go to the report file, never to Git. It covers the engine's
mix and 16-bit encode only; the browser's decode and the HTTP transfer are not included.

    uv run python tools/bench_mix.py --report test-reports/mix_latency.json
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from xsample.audio.render import RenderPlan, Segment, render_preview

RATE = 44100
TRACKS = (2, 8, 16)
SECONDS = (60, 120)
REPEATS = 3


def make_files(folder: Path, count: int, seconds: int) -> list[Path]:
    rng = np.random.default_rng(7)
    paths = []
    for n in range(count):
        path = folder / f"t{n}.wav"
        with sf.SoundFile(path, "w", RATE, 2, subtype="FLOAT") as out:
            for _ in range(seconds):  # one second at a time: bounded memory
                out.write((rng.standard_normal((RATE, 2)) * 0.05).astype(np.float32))
        paths.append(path)
    return paths


def measure(paths: list[Path], seconds: int, gain: float) -> dict[str, float | int]:
    frames = seconds * RATE
    plan = RenderPlan(RATE, tuple(Segment(str(p), 2, 0, 0, frames, gain) for p in paths))
    times = []
    last = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        last = render_preview(plan, 0, frames)
        times.append(time.perf_counter() - t0)
    assert last is not None
    return {
        "tracks": len(paths),
        "seconds": seconds,
        "render_seconds_best": round(min(times), 3),
        "render_seconds_worst": round(max(times), 3),
        "preview_megabytes": round(len(last.wav) / 1e6, 1),
        "peak": round(last.peak, 4),
        "clipped_samples": last.clipped_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("test-reports/mix_latency.json"))
    args = parser.parse_args()
    rows: list[dict[str, float | int]] = []
    for seconds in SECONDS:
        folder = Path(tempfile.mkdtemp(prefix="xsample-bench-"))
        try:
            files = make_files(folder, max(TRACKS), seconds)
            for count in TRACKS:
                for gain in (1.0, 4.0):  # unity, and the engine's maximum (clipping case)
                    row = measure(files[:count], seconds, gain)
                    row["gain"] = gain
                    rows.append(row)
                    print(row, flush=True)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {"machine": platform.processor(), "python": platform.python_version(), "rows": rows},
            indent=2,
        ),
        "utf-8",
    )


if __name__ == "__main__":
    main()
