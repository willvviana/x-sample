"""Phase 5C listening benchmark: the Still Waters acoustic benchmark, arranged vocal-first.

    uv run python tools/vocal_first_benchmark.py --out <folder> [--port 8779]

Works on a copy of "Still Waters - Acoustic Worship Benchmark" (the original project is only
read): "... (vocal-first)" in the projects folder. Through the engine's own routes:

1. the instrumental arrangement as written, with the approved sound (Salamander piano and
   the phrase-based performance; the violin as before), accepted in place of the old parts;
2. exports with the existing lead vocal (unchanged: same take, gain and effects);
3. the vocal-first arrangement (default settings), accepted in place of those parts;
4. exports again, the project closed and reopened, one export repeated and compared;
5. the comparison files, loudness-matched where they are A/B pairs, and the report.

Nothing here listens: files are measured; the owner decides by ear.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from accept_generation import Run
from produce_vocal_test import _export, _solo, start_engine, wait_ready

from xsample.audio import mastering, reference
from xsample.audio.ffmpeg import find_tool
from xsample.config import default_projects_dir

SOURCE = "Still Waters - Acoustic Worship Benchmark"
COPY = SOURCE + " (vocal-first)"
BAND = {"Piano", "Violin"}
TARGET = -23.0


def copy_project(out: Path) -> Path:
    src, dst = default_projects_dir() / SOURCE, default_projects_dir() / COPY
    if dst.exists():
        # Only a copy this tool made is replaced (never the source project).
        made = json.loads((dst / "project.json").read_text("utf-8")).get("name") == COPY
        if not made or dst == src:
            raise SystemExit(f"{dst} exists and was not made by this tool")
        # Imported sources are read-only on disk (ADR-0006).
        shutil.rmtree(dst, onexc=lambda _f, path, _e: (os.chmod(path, stat.S_IWRITE),
                                                      os.unlink(path)))  # fmt: skip
    shutil.copytree(src, dst)
    manifest = json.loads((dst / "project.json").read_text("utf-8"))
    manifest["id"], manifest["name"] = uuid.uuid4().hex, COPY
    (dst / "project.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    for leftover in ("project.json.bak", "project.json.undo"):
        (dst / leftover).unlink(missing_ok=True)
    (out / "copied-from.txt").write_text(str(src), "utf-8")
    return dst


def arrange(run: Run, body: dict[str, Any]) -> dict[str, Any]:
    comp = run.call("GET", "/project/compositions")[0]
    job = run.call("POST", "/project/compositions/arrange",
                   json={"source_id": comp["parts"][0]["source_id"], **body})  # fmt: skip
    done = run.wait_job(job["id"], "/generation/jobs/{}")
    if done["state"] != "succeeded":
        raise RuntimeError(f"arranging failed: {done['error']}")
    take = dict(done["take"])
    run.accept(take)
    # Chained imports, one per part: wait until no replaced part is on the timeline.
    replaced = set(take["revision"]["replaces"].values())
    for _ in range(400):
        if not replaced & {c["source_id"] for c in run.call("GET", "/project")["clips"]}:
            break
        time.sleep(0.3)
    else:
        raise RuntimeError("the arrangement's parts did not all reach the timeline")
    run.call("POST", "/project/save")
    return take


def matched(src: Path, dst: Path) -> dict[str, Any]:
    loud = mastering.loudness(src)["integrated_lufs"] or TARGET
    subprocess.run([find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src),
                    "-af", f"volume={TARGET - loud:.3f}dB", "-c:a", "pcm_s24le", str(dst)],
                   check=True)  # fmt: skip
    return mastering.analyze(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8779)
    args = ap.parse_args()
    out = args.out
    listening = out / "listening"
    listening.mkdir(parents=True, exist_ok=True)
    root = copy_project(out)
    engine = start_engine(out, args.port)
    run = Run(f"http://127.0.0.1:{args.port}", out)
    report: dict[str, Any] = {"project": str(root), "source_project": SOURCE}
    try:
        wait_ready(run)
        run.call("POST", "/projects/open", json={"path": str(root)})
        report["lead_track"] = next(t for t in run.call("GET", "/project")["tracks"]
                                    if t["name"] == "Lead vocal")  # fmt: skip
        before = arrange(run, {"mode": "instrumental", "renderers": {"piano": "salamander"}})
        report["instrumental_take"] = before["id"]
        exp: dict[str, Path] = {}
        _solo(run, BAND)
        exp["01"] = _export(run, "01 instrumental before")
        _solo(run, BAND | {"Lead vocal"})
        exp["03"] = _export(run, "03 vocal with original arrangement")
        _solo(run, {"Piano"})
        exp["piano_before"] = _export(run, "piano before")
        _solo(run, {"Violin"})
        exp["violin_before"] = _export(run, "violin before")
        _solo(run, {"Lead vocal"})
        exp["09"] = _export(run, "09 lead vocal")
        vocal = arrange(run, {"mode": "vocal", "renderers": {"piano": "salamander"}})
        report["vocal_first_take"] = vocal["id"]
        report["arrangement"] = vocal["arrangement"]
        report["take_notes"] = vocal["notes"]
        _solo(run, BAND)
        exp["02"] = _export(run, "02 instrumental vocal-aware")
        _solo(run, BAND | {"Lead vocal"})
        exp["04"] = _export(run, "04 vocal with vocal-aware arrangement")
        exp["06"] = _export(run, "06 final mastered", master=-14.0)
        _solo(run, {"Piano"})
        exp["07"] = _export(run, "07 piano")
        _solo(run, {"Violin"})
        exp["08"] = _export(run, "08 violin")
        _solo(run, BAND | {"Lead vocal"})
        run.call("POST", "/project/save")
        # Close and reopen: the same project must export the same mix.
        run.call("POST", "/project/close")
        run.call("POST", "/projects/open", json={"path": str(root)})
        again = _export(run, "04 after reopening")
        a, _ = sf.read(exp["04"], dtype="float64")
        b, _ = sf.read(again, dtype="float64")
        report["reopen_export_max_difference"] = (
            float(np.abs(a - b).max()) if a.shape == b.shape else None
        )
        report["reopen_tracks"] = [t["name"] for t in run.call("GET", "/project")["tracks"]]
    finally:
        engine.terminate()
        engine.wait(30)
    files: dict[str, Any] = {}
    pairs = {"01": "01 instrumental - before vocal-aware changes",
             "02": "02 instrumental - vocal-aware phrasing",
             "03": "03 vocal with original instrumental arrangement",
             "04": "04 vocal with vocal-aware arrangement"}  # fmt: skip
    for key, name in pairs.items():
        files[f"{name} (-23 LUFS).wav"] = matched(exp[key], listening / f"{name} (-23 LUFS).wav")
    for key, name in (("04", "05 vocal-aware arrangement - dry mix (unmastered)"),
                      ("06", "06 vocal-aware arrangement - final mastered (-14 LUFS)"),
                      ("07", "07 piano isolated"), ("08", "08 violin isolated"),
                      ("09", "09 lead vocal isolated")):  # fmt: skip
        dst = listening / f"{name}.wav"
        shutil.copyfile(exp[key], dst)
        files[dst.name] = mastering.analyze(dst)
    report["files"] = {k: {"loudness": v["loudness"], "clipped": v.get("clipped_samples")}
                       for k, v in files.items()}  # fmt: skip
    # Lead-to-band balance while singing, from the exported stems (same lead, same gain).
    report["vocal_balance_before"] = reference.vocal_balance(exp["09"], exp["01"])
    report["vocal_balance_after"] = reference.vocal_balance(exp["09"], exp["02"])
    report["mix_measures"] = {
        "03": reference.measure(exp["03"])["dynamics"],
        "04": reference.measure(exp["04"])["dynamics"],
    }
    (listening / "10 comparison and measurement report.json").write_text(
        json.dumps(report, indent=1, default=str), "utf-8"
    )
    print(json.dumps(report, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
