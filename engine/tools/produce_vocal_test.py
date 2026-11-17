"""Phase 4B acceptance piece: a short sung song made through the engine's HTTP API.

    # 1. compose, write the lyrics, sing several lead takes (none accepted yet)
    uv run python tools/produce_vocal_test.py takes --out <folder> --lyrics <file> \
        --title "Still Waters - Worship Vocal Test v3" --seeds 401,402,403,404
    # 2. after comparing the takes (eval_asr.py on their folders + listening): accept one,
    #    write the chorus harmony from it, set the vocal chain, export every listening file
    uv run python tools/produce_vocal_test.py finish --out <folder> --lead <take id>
    # Phase 4C (v4): solo lead, no harmony, drums lowered and compressed, other exports
    uv run python tools/produce_vocal_test.py takes --variant v4 ...
    uv run python tools/produce_vocal_test.py finish --variant v4 --out <folder> --lead <id>

Everything goes through the same routes as the GUI (an engine is started on its own port);
the project is an ordinary project in the projects folder. Nobody listens here: the files are
measured (`xsample.audio.mastering.analyze`) and written for the owner's listening review.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from accept_generation import TOKEN, Run

from xsample.audio import mastering
from xsample.config import default_projects_dir
from xsample.generation import songwriting

COMPOSITION = {
    "description": "contemporary Christian worship ballad with R&B influences, peaceful, "
    "hopeful, intimate",
    "style": "ballad",
    "bpm": 72,
    "key": "D minor",
    "duration_s": 52,
    "instruments": ["piano", "violin", "bass", "drums"],
    "seed": 31,
    "form": "song",
}
V4_COMPOSITION = {
    **COMPOSITION,
    "description": "contemporary Christian worship ballad, piano, violin, bass and subtle "
    "drums, peaceful, hopeful, intimate",
    "seed": 41,
}
PROMPT = "contemporary worship, R&B influences, peaceful and intimate"
# Phase 4C: in v3 the mix's highest peaks were drum hits on piano attacks (drums PLR 19.6 dB,
# the highest of any track), which stopped the master at -16.3 LUFS. Subtle drums: -3 dB and a
# gentle compressor on them only (docs/V030.md, Phase 4C).
DRUMS = {"gain": 0.708,
         "effects": {"eq": {"low_db": 0.0, "mid_db": 0.0, "high_db": 0.0},
                     "compressor": {"enabled": True, "threshold_db": -30.0, "ratio": 2.0,
                                    "makeup_db": 0.0},
                     "delay": {"mix": 0.0, "time_ms": 350.0, "feedback": 0.35},
                     "reverb": {"mix": 0.0, "size": 0.5}}}  # fmt: skip
# The lead's chain (ADR-0027 effects): gentle, no time-based effect in the dry version.
DRY = {"eq": {"low_db": -2.0, "mid_db": 0.0, "high_db": 1.0},
       "compressor": {"enabled": True, "threshold_db": -20.0, "ratio": 2.0, "makeup_db": 1.0},
       "delay": {"mix": 0.0, "time_ms": 350.0, "feedback": 0.35},
       "reverb": {"mix": 0.0, "size": 0.5}}  # fmt: skip
WET = {**DRY, "reverb": {"mix": 0.14, "size": 0.45}}
OFF = {"eq": {"low_db": 0.0, "mid_db": 0.0, "high_db": 0.0},
       "compressor": {"enabled": False, "threshold_db": -18.0, "ratio": 3.0, "makeup_db": 0.0},
       "delay": {"mix": 0.0, "time_ms": 350.0, "feedback": 0.35},
       "reverb": {"mix": 0.0, "size": 0.5}}  # fmt: skip


def start_engine(out: Path, port: int) -> subprocess.Popen[bytes]:
    env = {**os.environ, "XSAMPLE_TOKEN": TOKEN}
    log = (out / "engine.log").open("a", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, "-m", "xsample.cli", "serve", "--port", str(port),
         "--projects-dir", str(default_projects_dir())],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip


def wait_ready(run: Run) -> None:
    for _ in range(200):
        try:
            run.call("GET", "/health")
            break
        except (httpx.HTTPError, RuntimeError):
            time.sleep(0.3)
    for _ in range(200):
        if run.call("GET", "/system")["detection"]["state"] in {"ready", "failed"}:
            return
        time.sleep(0.3)


def sing(run: Run, body: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    job = run.call("POST", "/project/compositions/vocals", json=body)
    done = run.wait_job(job["id"], "/generation/jobs/{}")
    if done["state"] != "succeeded":
        raise RuntimeError(f"singing failed: {done['error']}")
    take = dict(done["take"])
    run.step("take", "ok", kind=body["vocal_kind"], seed=take["seed"], take=take["id"],
             wall_s=round(time.monotonic() - started, 1), notes=take["notes"],
             vocal=take.get("vocal_measurements"),
             edges=(take.get("composition") or {}).get("gate_edges"))  # fmt: skip
    return take


def takes(run: Run, args: argparse.Namespace, log: dict[str, Any]) -> None:
    project = run.call("POST", "/projects", json={"name": args.title, "sample_rate": 48000})
    log["project"] = project["path"]
    composition = {"v4": V4_COMPOSITION, "benchmark": BENCH_COMPOSITION}.get(
        args.variant, COMPOSITION
    )
    job = run.call("POST", "/project/compositions", json={**composition, "title": args.title})
    done = run.wait_job(job["id"], "/generation/jobs/{}")
    if done["state"] != "succeeded":
        raise RuntimeError(done["error"])
    run.accept(done["take"])
    log["composition"] = done["take"]["id"]
    comp = run.call("GET", "/project/compositions")[0]
    log["sections"] = [(s["name"], s["start_s"], s["end_s"]) for s in comp["sections"]]
    lyrics = args.lyrics.read_text("utf-8").strip()
    run.call("PUT", "/project/lyrics", json={"text": lyrics})
    log["lyrics_check"] = songwriting.scripture_check(lyrics)
    log["takes"] = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        take = sing(run, {"source_id": comp["parts"][0]["source_id"], "lyrics": lyrics,
                          "vocal_kind": "lead", "voice": "female", "prompt": PROMPT,
                          "seed": seed, "backend": "auto"})  # fmt: skip
        log["takes"].append({"id": take["id"], "seed": take["seed"], "notes": take["notes"],
                             "vocal": take.get("vocal_measurements")})  # fmt: skip
    run.call("POST", "/project/save")


def _track(run: Run, name: str) -> dict[str, Any]:
    view = run.call("GET", "/project")
    return next(t for t in view["tracks"] if t["name"] == name)


def _export(run: Run, name: str, master: float | None = None, fmt: str = "wav") -> Path:
    view = run.call("GET", "/project")
    end = max(c["timeline_start"] + c["duration"] for c in view["clips"])
    body: dict[str, Any] = {"kind": "selection", "start": 0, "end": end, "name": name,
                            "format": fmt, "subtype": "MP3_320" if fmt == "mp3" else "PCM_24",
                            "master_lufs": master}  # fmt: skip
    job = run.call("POST", "/project/exports", json=body)
    done = run.wait_job(job["id"])
    if done["state"] != "succeeded":
        raise RuntimeError(done["error"])
    # The engine never overwrites an export: a second run writes "<name>-2", so use its name.
    return Path(view["path"]) / "exports" / done["result"]["filename"]


def _solo(run: Run, names: set[str]) -> None:
    view = run.call("GET", "/project")
    for t in view["tracks"]:
        body = {"solo": False, "muted": t["name"] not in names}
        run.call("PATCH", f"/project/tracks/{t['id']}", json=body)


def finish(run: Run, args: argparse.Namespace, log: dict[str, Any]) -> None:
    run.call("POST", "/projects/open", json={"path": log["project"]})
    root = Path(log["project"])
    run.accept({"id": args.lead, "title": "Lead vocal"})
    comp = run.call("GET", "/project/compositions")[0]
    lyrics = run.call("GET", "/project")["lyrics"]
    harm = sing(run, {"source_id": comp["parts"][0]["source_id"], "lyrics": lyrics,
                      "vocal_kind": "harmony", "harmony": "above", "sections": ["Chorus"],
                      "voice": "female", "backend": "auto"})  # fmt: skip
    run.accept(harm)
    log["harmony"] = {"id": harm["id"], "harmony": harm.get("harmony")}
    listening = args.out / "listening"
    listening.mkdir(parents=True, exist_ok=True)
    band = {"Piano", "Violin", "Bass", "Drums"}
    lead = _track(run, "Lead vocal")
    harmony = _track(run, "Harmony")
    shutil.copyfile(
        root / "generated" / args.lead / "raw.wav",
        listening / "01 raw lead vocal (ACE-Step output).wav",
    )
    files: dict[str, Path] = {}
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"effects": OFF})
    _solo(run, {"Lead vocal"})
    files["02 lead vocal, X-Sample processing only (gate + level)"] = _export(
        run, "lead processed no effects"
    )
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"effects": DRY})
    files["03 lead vocal, dry chain (EQ + compressor, no reverb or delay)"] = _export(
        run, "lead dry chain"
    )
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"effects": WET})
    files["04 lead vocal, final (dry chain + light reverb)"] = _export(run, "lead final")
    _solo(run, band)
    files["05 instrumental backing"] = _export(run, "instrumental")
    _solo(run, band | {"Lead vocal"})
    files["06 lead + instrumental"] = _export(run, "lead and instrumental")
    run.call("PATCH", f"/project/tracks/{harmony['id']}", json={"effects": WET, "pan": 0.0})
    _solo(run, band | {"Lead vocal", "Harmony"})
    files["07 lead + chorus harmony + instrumental (optional)"] = _export(
        run, "lead harmony and instrumental"
    )
    # The final mix is the solo lead: harmonies stay optional until the lead is approved.
    _solo(run, band | {"Lead vocal"})
    files["08 final mix, mastered -14 LUFS"] = _export(run, "final mastered", master=-14.0)
    files["09 final mix, mastered -14 LUFS (MP3 320)"] = _export(
        run, "final mastered mp3", master=-14.0, fmt="mp3"
    )
    run.call("POST", "/project/save")
    log["files"] = {}
    for name, path in files.items():
        dst = listening / f"{name}{path.suffix}"
        shutil.copyfile(path, dst)
        log["files"][dst.name] = mastering.analyze(dst)
        print(dst.name, json.dumps(log["files"][dst.name]["loudness"]))
    (listening / "lyrics.txt").write_text(
        lyrics + "\n\n" + json.dumps(songwriting.scripture_check(lyrics), indent=1), "utf-8"
    )


BENCH_COMPOSITION = {
    "description": "acoustic Christian worship, expressive piano and natural violin, intimate, "
    "hopeful",
    "style": "ballad",
    "bpm": 70,
    "key": "D major",
    "duration_s": 40,
    "instruments": ["piano", "violin"],
    "seed": 51,
    "form": "song",
    "performance": "phrased",
}


def _matched(src: Path, dst: Path, target: float = -23.0) -> dict[str, Any]:
    """A copy at `target` LUFS (gain only), so comparisons are not won by loudness."""
    import subprocess

    from xsample.audio.ffmpeg import find_tool

    loud = mastering.loudness(src)["integrated_lufs"] or target
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src),
         "-af", f"volume={target - loud:.2f}dB", "-c:a", "pcm_s24le", str(dst)],
        check=True,
    )  # fmt: skip
    return mastering.analyze(dst)


def finish_benchmark(run: Run, args: argparse.Namespace, log: dict[str, Any]) -> None:
    """Phase 5 benchmark with installed resources only: the current-engine column of the
    comparison (SoundFont piano and violin played by the performance layer, ACE-Step lead).
    Candidate engines fill the other column after approval."""
    run.call("POST", "/projects/open", json={"path": log["project"]})
    root = Path(log["project"])
    if not any(t["name"] == "Lead vocal" for t in run.call("GET", "/project")["tracks"]):
        run.accept({"id": args.lead, "title": "Lead vocal"})
    listening = args.out / "listening"
    listening.mkdir(parents=True, exist_ok=True)
    lead = _track(run, "Lead vocal")
    run.call("PATCH", f"/project/tracks/{lead['id']}",
             json={"gain": round(10 ** (args.lead_gain_db / 20), 3), "effects": WET})  # fmt: skip
    band = {"Piano", "Violin"}
    exported: dict[str, Path] = {}
    _solo(run, {"Piano"})
    exported["piano"] = _export(run, "piano")
    _solo(run, {"Violin"})
    exported["violin"] = _export(run, "violin")
    _solo(run, {"Lead vocal"})
    exported["lead"] = _export(run, "lead")
    _solo(run, band)
    exported["band"] = _export(run, "instrumental")
    _solo(run, band | {"Lead vocal"})
    exported["mix"] = _export(run, "lead and accompaniment")
    exported["master"] = _export(run, "final mastered", master=-14.0)
    run.call("POST", "/project/save")
    shutil.copyfile(
        root / "generated" / args.lead / "raw.wav", listening / "05b raw ACE-Step lead.wav"
    )
    log["files"] = {
        "01 current SoundFont piano (-23 LUFS).wav": _matched(
            exported["piano"], listening / "01 current SoundFont piano (-23 LUFS).wav"
        ),
        "03 current SoundFont violin (-23 LUFS).wav": _matched(
            exported["violin"], listening / "03 current SoundFont violin (-23 LUFS).wav"
        ),
        "05 current ACE-Step lead vocal (-23 LUFS).wav": _matched(
            exported["lead"], listening / "05 current ACE-Step lead vocal (-23 LUFS).wav"
        ),
    }
    mixes = (("07 instrumental-only mix", "band"), ("08 lead vocal with accompaniment", "mix"),
             ("09 final mastered preview (-14 LUFS)", "master"))  # fmt: skip
    for name, key in mixes:
        dst = listening / f"{name}.wav"
        shutil.copyfile(exported[key], dst)
        log["files"][dst.name] = mastering.analyze(dst)
    for name, m in log["files"].items():
        print(name, json.dumps(m["loudness"]))
    lyrics = run.call("GET", "/project")["lyrics"]
    (listening / "10 lyrics.txt").write_text(
        lyrics + 2 * chr(10) + json.dumps(songwriting.scripture_check(lyrics), indent=1), "utf-8"
    )


def finish_v4(run: Run, args: argparse.Namespace, log: dict[str, Any]) -> None:
    """Solo lead (harmonies are not made: the method the owner heard as artificial has not
    changed), drums made subtle, the lead ridden by the vocal job, mastered to -14 LUFS."""
    run.call("POST", "/projects/open", json={"path": log["project"]})
    root = Path(log["project"])
    if not any(t["name"] == "Lead vocal" for t in run.call("GET", "/project")["tracks"]):
        run.accept({"id": args.lead, "title": "Lead vocal"})
    listening = args.out / "listening"
    listening.mkdir(parents=True, exist_ok=True)
    band = {"Piano", "Violin", "Bass", "Drums"}
    lead = _track(run, "Lead vocal")
    # The reference comparison's lead-level suggestion, applied as a track gain (undoable).
    gain = round(10 ** (args.lead_gain_db / 20), 3)
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"gain": gain})
    log["lead_track_gain_db"] = args.lead_gain_db
    drums = _track(run, "Drums")
    run.call("PATCH", f"/project/tracks/{drums['id']}", json=DRUMS)
    shutil.copyfile(root / "generated" / args.lead / "raw.wav",
                    listening / "01 raw lead vocal (ACE-Step output).wav")  # fmt: skip
    files: dict[str, Path] = {}
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"effects": OFF})
    _solo(run, {"Lead vocal"})
    files["02 dry lead vocal (gate + phrase ride, no effects)"] = _export(run, "lead dry")
    run.call("PATCH", f"/project/tracks/{lead['id']}", json={"effects": WET})
    files["03 processed lead vocal (EQ, compressor 2-1, light reverb)"] = _export(
        run, "lead processed"
    )
    _solo(run, band)
    files["04 instrumental backing"] = _export(run, "instrumental")
    _solo(run, band | {"Lead vocal"})
    files["05 lead + backing (unmastered)"] = _export(run, "lead and backing")
    files["06 final mix, mastered -14 LUFS"] = _export(run, "final mastered", master=-14.0)
    files["07 final mix, mastered -14 LUFS (MP3 320)"] = _export(
        run, "final mastered mp3", master=-14.0, fmt="mp3"
    )
    run.call("POST", "/project/save")
    lyrics = run.call("GET", "/project")["lyrics"]
    log["files"] = {}
    for name, path in files.items():
        dst = listening / f"{name}{path.suffix}"
        shutil.copyfile(path, dst)
        log["files"][dst.name] = mastering.analyze(dst)
        print(dst.name, json.dumps(log["files"][dst.name]["loudness"]))
    (listening / "08 lyrics.txt").write_text(
        lyrics + 2 * chr(10) + json.dumps(songwriting.scripture_check(lyrics), indent=1), "utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("takes", "finish"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="Still Waters - Worship Vocal Test v3")
    ap.add_argument("--lyrics", type=Path)
    ap.add_argument("--seeds", default="401,402,403,404")
    ap.add_argument("--lead")
    ap.add_argument("--variant", choices=("v3", "v4", "benchmark"), default="v3")
    ap.add_argument("--lead-gain-db", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8772)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "log.json"
    log: dict[str, Any] = json.loads(log_path.read_text("utf-8")) if log_path.is_file() else {}
    engine = start_engine(args.out, args.port)
    run = Run(f"http://127.0.0.1:{args.port}", args.out)
    try:
        wait_ready(run)
        if args.phase == "takes":
            takes(run, args, log)
        else:
            finisher = {"v4": finish_v4, "benchmark": finish_benchmark}.get(args.variant, finish)
            finisher(run, args, log)
    finally:
        log.setdefault("steps", []).extend(run.steps)
        log_path.write_text(json.dumps(log, indent=1, default=str), "utf-8")
        engine.terminate()
        engine.wait(30)


if __name__ == "__main__":
    main()
