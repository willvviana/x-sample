"""Phase 5, stage 1: isolated piano and violin examples that separate performance from samples.

    uv run python tools/instrument_examples.py --out <folder> [--v4-score <score.json>]

The same written score is played three ways through the installed renderer (FluidSynth +
GeneralUser GS): mechanical (quantised, written velocities, no pedal or expression), as the
composer plays it now (seeded random timing and velocity variation plus its own shaping), and
by the performance layer (phrase dynamics, voicing, rubato, pedal, legato, late vibrato; no
randomness). Every file is loudness-matched to -23 LUFS so that louder never sounds "better".
What stays the same in all three is the sample set: what all three share is its limit.

Piano: Still Waters v4 (same spec and seed; the notes are checked against v4's score.json).
Violin: a piano + violin piece where the violin plays the theme (v4's violin only holds a few
chord tones).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path
from typing import Any

from xsample.audio import mastering
from xsample.audio.ffmpeg import find_tool
from xsample.config import default_data_dir
from xsample.generation import compose_job, composer, performance, runtime

RATE = 48000
TARGET = -23.0
V4 = composer.Spec(
    title="Still Waters - Worship Vocal Test v4", style="ballad", bpm=72.0, tonic=2, mode="minor",
    duration_s=52.0, instruments=("piano", "violin", "bass", "drums"), seed=41, form="song",
)  # fmt: skip
VIOLIN = composer.Spec(
    title="Violin theme", style="ballad", bpm=72.0, tonic=2, mode="minor", duration_s=40.0,
    instruments=("piano", "violin"), seed=41, roles=("piano", "violin", None), form="auto",
)  # fmt: skip


def render(
    part: dict[str, Any], score: dict[str, Any], out: Path, seconds: float
) -> dict[str, Any]:
    paths = runtime.Paths(default_data_dir())
    work = out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    file, _gain = compose_job.render_part(
        part, score, paths, RATE, work / f"{out.stem}.mid", work, lambda: False
    )
    cut = work / f"{out.stem}.cut.wav"
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(file), "-t", f"{seconds}",
         "-af", "afade=t=out:st=%.2f:d=1.5" % (seconds - 1.5), "-c:a", "pcm_f32le", str(cut)],
        check=True,
    )  # fmt: skip
    loud = mastering.loudness(cut)["integrated_lufs"] or TARGET
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(cut),
         "-af", f"volume={TARGET - loud:.2f}dB", "-c:a", "pcm_s24le", str(out)],
        check=True,
    )  # fmt: skip
    file.unlink(missing_ok=True)
    cut.unlink(missing_ok=True)
    return {"file": out.name, **mastering.loudness(out)}


def versions(score: dict[str, Any], slug: str) -> dict[str, dict[str, Any]]:
    part = next(p for p in score["parts"] if p["slug"] == slug)
    firsts = [int(s["first_bar"]) for s in score["sections"]]
    setup = [c for c in part["controls"] if c.time <= 0.0 and c.controller in (7, 10, 91, 93)]
    out = {"2 composer (current)": part}
    for label, settings in (("1 mechanical", performance.Settings.mechanical()),
                            ("3 phrased (performance layer)", performance.Settings())):  # fmt: skip
        notes, controls = performance.perform(
            part, score["bar_starts_s"], float(score["bpm"]), firsts, settings
        )
        if label.startswith("1"):
            controls = [c for c in controls if c.controller != 64]
        played = copy.copy(part)
        played["notes"], played["controls"] = notes, [*setup, *controls]
        out[label] = played
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v4-score", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"target_lufs": TARGET, "renderer": "FluidSynth + GeneralUser GS"}
    v4 = composer.compose(V4)
    if args.v4_score is not None:
        saved = json.loads(args.v4_score.read_text("utf-8"))
        ours = next(p for p in v4["parts"] if p["slug"] == "piano")["notes"]
        theirs = next(p for p in saved["parts"] if p["slug"] == "piano")["notes"]
        report["v4_piano_identical"] = len(ours) == len(theirs) and all(
            abs(a.start - b[0]) < 1e-3 and a.pitch == b[2] and a.velocity == b[3]
            for a, b in zip(ours, theirs, strict=True)
        )
    files = {}
    for label, part in versions(v4, "piano").items():
        files[f"piano {label}"] = render(part, v4, args.out / f"piano {label}.wav", 28.0)
    violin = composer.compose(VIOLIN)
    for label, part in versions(violin, "violin").items():
        files[f"violin {label}"] = render(part, violin, args.out / f"violin {label}.wav", 28.0)
    report["files"] = files
    (args.out / "examples.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
