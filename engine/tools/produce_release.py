"""Produce a release candidate from a score: stems, an X-Sample project, mix, master, reports.

The score is a Python file outside the repository with a `build(until_bar=None)` function
returning the parts as notes and controller changes (see the first single's score for the
shape). Each part is rendered by itself with the pinned FluidSynth and SoundFont, so every
instrument is a genuine separate track. The tracks are put into a new X-Sample project
through the engine's own routes, the project's export is the mix, and the master is made
from that export. Every exported file is measured (`xsample.audio.mastering`).

Nothing here listens. The result is a candidate for a person to hear.

    uv run python tools/produce_release.py --score <score.py> --release <folder> --proof 12
    uv run python tools/produce_release.py --score <score.py> --release <folder> --version v1
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from accept_generation import TOKEN, Run, sha256, tags

from xsample.audio import mastering
from xsample.audio.ffmpeg import find_tool
from xsample.generation import midi, post, runtime

RATE = 48000
ENGINE_NAME = "X-Sample score renderer + FluidSynth"
HEADROOM_DBFS = -3.0  # sample peak of the unmastered mix


def _writable_then_retry(function: Any, path: str, _error: BaseException) -> None:
    """Stored source audio is read-only; a scratch project is removed all the same."""
    os.chmod(path, stat.S_IWRITE)
    function(path)


def ffmpeg(*args: str) -> None:
    subprocess.run(
        [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args],
        check=True,
    )


def load_score(path: Path, until_bar: int | None) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("release_score", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load the score {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    score: dict[str, Any] = module.build(until_bar)
    return score


def render_stems(
    score: dict[str, Any], paths: runtime.Paths, out: Path, work: Path
) -> list[dict[str, Any]]:
    """Render and level every part; all stems get the same length. Returns their records."""
    runtime.verify_file(paths.soundfont, runtime.SOUNDFONT_PINNED, lambda: None)
    frames = round(score["total_s"] * RATE)
    reverb = score.get("reverb", {})
    options = ["-o", "synth.chorus.active=0", "-o", "synth.reverb.active=1"]
    for key, value in reverb.items():
        options += ["-o", f"synth.reverb.{key}={value}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "midi").mkdir(exist_ok=True)
    records = []
    audio: list[Any] = []
    for part in score["parts"]:
        slug = part["slug"]
        mid = out / "midi" / f"{slug}.mid"
        programs = (
            {} if part["channel"] == midi.DRUM_CHANNEL else {part["channel"]: part["program"]}
        )
        midi.write_midi(mid, part["notes"], programs, part["controls"])
        raw, filtered = work / f"{slug}.raw.wav", work / f"{slug}.hp.wav"
        subprocess.run(
            [str(paths.fluidsynth), "-n", "-i", "-q", "-F", str(raw), "-T", "wav", "-O", "float",
             "-r", str(RATE), "-g", "0.6", *options, str(paths.soundfont), str(mid)],
            check=True, cwd=work,
        )  # fmt: skip
        ffmpeg("-i", str(raw), "-af", f"highpass=f={part['highpass_hz']}:poles=2",
               "-c:a", "pcm_f32le", str(filtered))  # fmt: skip
        loud = mastering.loudness(filtered)["integrated_lufs"]
        if not part["notes"]:
            gain_db = 0.0  # a part that does not play in this excerpt stays silent
        elif loud is None or loud < -60:
            raise SystemExit(f"The {part['name']} part rendered as silence")
        else:
            gain_db = part["target_lufs"] - loud
        data, _ = sf.read(filtered, dtype="float32", always_2d=True)
        data = data[:frames] * 10 ** (gain_db / 20)
        if len(data) < frames:
            data = np.vstack([data, np.zeros((frames - len(data), data.shape[1]), np.float32)])
        fade = RATE // 2  # the very end of the reverb tail goes to exact silence
        data[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        stem = out / f"{slug}.wav"
        audio.append(data)
        records.append({
            "name": part["name"], "slug": slug, "file": stem, "midi": mid,
            "notes": len(part["notes"]), "program": part["program"],
            "gain_db": round(gain_db, 2), "target_lufs": part["target_lufs"],
            "highpass_hz": part["highpass_hz"],
        })  # fmt: skip
        print(
            f"[stem] {part['name']}: {len(part['notes'])} notes, gain {gain_db:+.1f} dB", flush=True
        )
    # The parts are levelled against each other; one common trim then leaves the mix headroom.
    peak = float(np.abs(np.sum(audio, axis=0)).max())
    trim_db = min(0.0, HEADROOM_DBFS - 20 * float(np.log10(max(peak, 1e-9))))
    for record, data in zip(records, audio, strict=True):
        record["gain_db"] = round(record["gain_db"] + trim_db, 2)
        record["common_trim_db"] = round(trim_db, 2)
        sf.write(record["file"], data * 10 ** (trim_db / 20), RATE, subtype="PCM_24")
    print(f"[stems] common trim {trim_db:+.1f} dB for mix headroom", flush=True)
    return records


def numpy_mix(stems: list[dict[str, Any]], out: Path) -> float:
    """The plain sum of the stems as 24-bit PCM; returns its sample peak."""
    total = sum(sf.read(s["file"], dtype="float64", always_2d=True)[0] for s in stems)
    mix = np.asarray(total)
    sf.write(out, mix, RATE, subtype="PCM_24")
    return float(np.abs(mix).max())


def start_engine(projects: Path, port: int, log: Any) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "xsample.cli", "serve", "--port", str(port),
         "--projects-dir", str(projects), "--log-level", "warning"],
        env={**os.environ, "XSAMPLE_TOKEN": TOKEN}, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip


def wait_ready(run: Run) -> None:
    for _ in range(200):
        try:
            run.call("GET", "/health")
            break
        except Exception:
            time.sleep(0.3)
    for _ in range(200):
        if run.call("GET", "/system")["detection"]["state"] in {"ready", "failed"}:
            return
        time.sleep(0.3)


def import_file(run: Run, path: Path) -> str:
    job = run.call("POST", "/project/import", params={"filename": path.name},
                   content=path.read_bytes())  # fmt: skip
    if run.wait_job(job["id"])["state"] != "succeeded":
        raise RuntimeError(f"import of {path.name} failed")
    source_id: str = run.call("GET", "/project")["sources"][-1]["id"]
    return source_id


def analyze_music(run: Run, path: Path, name: str) -> tuple[dict[str, Any], Path]:
    """Tempo, key and chords of a file as the engine's own analysis hears them."""
    project = run.call("POST", "/projects", json={"name": name, "sample_rate": RATE})
    sid = import_file(run, path)
    analysis = run.call("POST", f"/project/sources/{sid}/analysis", json={})
    while analysis["status"] in {"queued", "running"}:
        time.sleep(1.0)
        analysis = run.call("GET", f"/project/sources/{sid}/analysis")
    eff = analysis.get("effective") or {}
    chords = eff.get("chords", [])
    result = {
        "status": analysis["status"],
        "bpm": eff.get("bpm"),
        "meter": eff.get("meter"),
        "beats": len(eff.get("beats", [])),
        "key": (eff.get("key") or {}).get("label"),
        "chords_detected": len(chords),
        "first_chords": [c.get("label") for c in chords[:12]],
    }
    return result, Path(project["path"])


def take_into_project(run: Run, root: Path, stem: dict[str, Any], score: dict[str, Any],
                      provenance: dict[str, Any]) -> None:  # fmt: skip
    """Register a rendered stem as a take and accept it: a generated source on its own track."""
    run_id = uuid.uuid4().hex
    folder = root / "generated" / run_id
    folder.mkdir(parents=True)
    shutil.copyfile(stem["file"], folder / "take.wav")
    meta = {
        "id": run_id, "task": "instrument", "engine": "score", "title": stem["name"],
        "prompt": score["prompt"], "lyrics": "", "instrument": stem["slug"], "vocal_kind": None,
        "fidelity": 1.0, "fidelity_mapping": "not used: rendered from a written score",
        "seed": 0, "source_id": None, "reference_source_id": None, "device": "cpu",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": [f"{stem['notes']} notes from the score; level {stem['gain_db']:+.1f} dB to "
                  f"{stem['target_lufs']} LUFS; high-pass {stem['highpass_hz']} Hz; pan and reverb "
                  "send set at the synthesizer."],
        "model": {"name": ENGINE_NAME, "kind": "written score rendered with a SoundFont (not a "
                  "neural model)", "fluidsynth": runtime.FLUIDSYNTH_VERSION,
                  "soundfont": runtime.SOUNDFONT,
                  "license": f"FluidSynth LGPL-2.1; {runtime.SOUNDFONT_LICENSE}",
                  "score_sha256": provenance["score_sha256"]},
        "measurements": post.measure(folder / "take.wav"),
        "timings": {"wall_s": 0.0, "audio_s": score["total_s"]}, "file": "take.wav",
    }  # fmt: skip
    (folder / "take.json").write_text(json.dumps(meta, indent=1), "utf-8")
    job = run.call("POST", f"/project/generations/{run_id}/accept", json={})
    if run.wait_job(job["id"])["state"] != "succeeded":
        raise RuntimeError(f"adding {stem['name']} to the project failed")
    run.call("DELETE", f"/project/generations/{run_id}")  # the take is in the project now


def export_mix(run: Run, root: Path, name: str) -> Path:
    length = run.call("GET", "/project")["length_samples"]
    job = run.call("POST", "/project/exports",
                   json={"kind": "selection", "start": 0, "end": length, "name": name})  # fmt: skip
    done = run.wait_job(job["id"])
    if done["state"] != "succeeded":
        raise RuntimeError(f"export failed: {done['error']}")
    return sorted((root / "exports").glob(f"{name}*.wav"))[-1]


def shape(view: dict[str, Any]) -> dict[str, Any]:
    """What must be identical after saving, closing and reopening."""
    return {
        "name": view["name"],
        "length": view["length_samples"],
        "tracks": [(t["id"], t["name"], t["gain"], t["muted"]) for t in view["tracks"]],
        "clips": sorted((c["id"], c["track_id"], c["source_id"], c["timeline_start"], c["duration"])
                        for c in view["clips"]),
        "sources": sorted((s["id"], s["origin"], (s.get("generation") or {}).get("id"))
                          for s in view["sources"]),
    }  # fmt: skip


def pcm_difference(a: Path, b: Path) -> dict[str, Any]:
    x, _ = sf.read(a, dtype="float64", always_2d=True)
    y, _ = sf.read(b, dtype="float64", always_2d=True)
    if x.shape != y.shape:
        return {"same_shape": False, "frames": [len(x), len(y)]}
    diff = float(np.abs(x - y).max())
    return {"same_shape": True, "max_abs_difference": diff,
            "max_difference_dbfs": round(20 * np.log10(diff), 1) if diff > 0 else None}  # fmt: skip


def repetition(score: dict[str, Any], master: Path, work: Path) -> dict[str, Any]:
    """How much of the piece repeats: identical bars in the score, similar sections in the audio."""
    starts = score["bar_starts_s"]
    melodic = [p for p in score["parts"] if p["slug"] in ("piano", "violin")]
    bars = []
    for i in range(len(starts) - 1):
        content = sorted(
            (p["slug"], round((n.start - starts[i]) / (starts[i + 1] - starts[i]), 2), n.pitch)
            for p in melodic
            for n in p["notes"]
            if starts[i] - 0.03 <= n.start < starts[i + 1] - 0.03
        )  # fmt: skip
        bars.append(json.dumps(content))
    repeated = sum(1 for i, b in enumerate(bars) if b != "[]" and b in bars[:i])
    sections = [s for s in score["sections"] if s["end_s"] - s["start_s"] > 6]
    files = []
    for i, s in enumerate(sections):
        cut = work / f"section{i}.wav"
        ffmpeg("-ss", str(s["start_s"]), "-t", str(s["end_s"] - s["start_s"]), "-i", str(master),
               "-c:a", "pcm_s16le", str(cut))  # fmt: skip
        files.append(cut)
    pairs = []
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            sim = post.similarity(files[i], files[j])
            if sim:
                pairs.append({"a": sections[i]["name"], "b": sections[j]["name"], **sim})
    pairs.sort(key=lambda x: -x["harmony"])
    return {
        "bars": len(bars),
        "bars_with_piano_or_violin_notes_identical_to_an_earlier_bar": repeated,
        "most_similar_sections": pairs[:5],
        "note": "Identical bars are the restatements of the theme. This compares the piece "
        "with itself only; nothing here compares it with other music.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--proof", type=int, metavar="BARS", help="render only the first bars")
    parser.add_argument("--version", default="v1", help="suffix of the project and file names")
    parser.add_argument("--alternate-prompt", help="also generate a full mix with ACE-Step")
    parser.add_argument("--target-lufs", type=float, default=-14.0)
    parser.add_argument("--max-limiting-db", type=float, default=3.0)
    parser.add_argument("--port", type=int, default=8773)
    args = parser.parse_args()

    release: Path = args.release
    paths = runtime.Paths(Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample")
    problem = runtime.arranger_problem(paths)
    if problem:
        raise SystemExit(problem)
    score = load_score(args.score, args.proof)
    slug = "".join(c if c.isalnum() else "-" for c in score["title"].lower()).strip("-")
    tag = f"{slug}_{args.version}" if args.proof is None else f"{slug}_proof"
    work = release / "project" / ".work"
    shutil.rmtree(work, ignore_errors=True)  # this tool's own scratch folder
    work.mkdir(parents=True)
    report: dict[str, Any] = {
        "title": score["title"], "version": args.version, "made_at": datetime.now(UTC).isoformat(),
        "status": "AWAITING HUMAN LISTENING APPROVAL", "bpm": score["bpm"], "key": score["key"],
        "meter": score["meter"], "duration_s": score["total_s"], "sections": score["sections"],
    }  # fmt: skip
    provenance = {
        "score_file": str(args.score), "score_sha256": sha256(args.score),
        "soundfont": runtime.SOUNDFONT, "soundfont_sha256": runtime.SOUNDFONT_PINNED[1],
        "fluidsynth": runtime.FLUIDSYNTH_VERSION,
        "fluidsynth_zip_sha256": runtime.FLUIDSYNTH_ZIP_SHA256,
        "tool_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,  # noqa: S607
                                      check=False, cwd=Path(__file__).parent).stdout.strip(),
        "prompt": score["prompt"], "decisions": score["decisions"],
    }  # fmt: skip

    stems_dir = release / ("previews/proof_of_concept" if args.proof else "stems")
    stems = render_stems(score, paths, stems_dir, work)
    boundaries = tuple(s["start_s"] for s in score["sections"])
    reference_mix = work / "sum_of_stems.wav"
    peak = numpy_mix(stems, reference_mix)
    report["sum_of_stems_peak_dbfs"] = round(20 * np.log10(peak), 2)
    if peak >= 1.0:
        raise SystemExit("The sum of the stems clips; lower the part levels in the score")

    log = (release / "reports" / f"engine_{tag}.log").open("w", encoding="utf-8")
    engine = start_engine(release / "project", args.port, log)
    run = Run(f"http://127.0.0.1:{args.port}", release / "reports")
    code = 1
    scratches: list[Path] = []
    try:
        wait_ready(run)
        models = paths.data_dir / "models"
        if args.proof:
            mix = stems_dir / f"{tag}_mix.wav"
            shutil.copyfile(reference_mix, mix)
            heard, scratch = analyze_music(run, mix, f"zz verification {uuid.uuid4().hex[:6]}")
            run.call("POST", "/project/close")
            scratches.append(scratch)
            report["engine_analysis"] = heard
            report["files"] = {p.name: mastering.analyze(p, boundaries)
                               for p in [mix, *[s["file"] for s in stems]]}  # fmt: skip
            report["tagger"] = tags([mix, *[s["file"] for s in stems]], models)
            code = 0
            return code

        # --- the editable project ---------------------------------------------------------
        name = f"{score['title']} {args.version}"
        if (release / "project" / name).exists():
            raise SystemExit(f"A project named '{name}' already exists; choose another --version")
        project = run.call("POST", "/projects", json={"name": name, "sample_rate": RATE})
        root = Path(project["path"])
        for stem in stems:
            take_into_project(run, root, stem, score, provenance)
        run.call("POST", "/project/save")
        view = run.call("GET", "/project")
        before = shape(view)
        report["project"] = {"path": str(root), "clips": len(view["clips"]),
                             "tracks": [t["name"] for t in view["tracks"]],
                             "format_version": view["format_version"]}  # fmt: skip
        exported = export_mix(run, root, f"{tag}_mix")
        premaster = release / "master" / f"{tag}_premaster_mix_48k_24bit.wav"
        shutil.copyfile(exported, premaster)
        report["export_vs_sum_of_stems"] = pcm_difference(exported, reference_mix)

        # Editing check on a real track: gain and mute change the export, undo restores it.
        violin = next(t for t in view["tracks"] if t["name"] == "Violin")
        run.call("PATCH", f"/project/tracks/{violin['id']}", json={"muted": True})
        without = export_mix(run, root, f"{tag}_check_violin_muted")
        sum_without = work / "sum_without_violin.wav"
        numpy_mix([s for s in stems if s["slug"] != "violin"], sum_without)
        report["mute_check"] = pcm_difference(without, sum_without)
        run.call("PATCH", f"/project/tracks/{violin['id']}", json={"muted": False})
        without.unlink()
        run.call("POST", "/project/save")

        run.call("POST", "/project/close")
        reopened = run.call("POST", "/projects/open", json={"path": str(root)})
        again = export_mix(run, root, f"{tag}_mix_after_reopen")
        report["reopen"] = {"identical_structure": shape(reopened) == before,
                            "issues": reopened.get("issues", []),
                            "export_after_reopen": pcm_difference(again, exported)}  # fmt: skip
        again.unlink()
        run.call("POST", "/project/close")

        # --- master, copies, preview ------------------------------------------------------
        master = release / "master" / f"{tag}_master_48k_24bit.wav"
        report["mastering"] = mastering.master(premaster, master, args.target_lufs, -1.0,
                                               args.max_limiting_db)  # fmt: skip
        mp3 = release / "master" / f"{tag}_master_320k.mp3"
        trim = 0.0
        for _ in range(4):  # a lossy encoder can raise peaks; keep the copy under -1 dBTP too
            ffmpeg("-i", str(master), "-af", f"volume={-trim:.2f}dB", "-c:a", "libmp3lame",
                   "-b:a", "320k", "-metadata", f"title={score['title']}", str(mp3))  # fmt: skip
            over = (mastering.loudness(mp3)["true_peak_dbtp"] or -99) + 1.0
            if over <= 0:
                break
            trim += over + 0.1
        report["mp3_trim_db"] = round(trim, 2)
        start, end = score["preview"]
        length = end - start
        fades = f"afade=t=in:d=1.0,afade=t=out:st={length - 2.5:.2f}:d=2.5"
        preview_wav = release / "previews" / f"{tag}_preview.wav"
        preview_mp3 = release / "previews" / f"{tag}_preview.mp3"
        ffmpeg("-ss", f"{start}", "-t", f"{length}", "-i", str(master), "-af", fades,
               "-c:a", "pcm_s24le", str(preview_wav))  # fmt: skip
        ffmpeg("-i", str(preview_wav), "-af", f"volume={-trim:.2f}dB", "-c:a", "libmp3lame",
               "-b:a", "320k", str(preview_mp3))  # fmt: skip

        # --- verification -----------------------------------------------------------------
        heard, scratch = analyze_music(run, master, f"zz verification {uuid.uuid4().hex[:6]}")
        report["engine_analysis_of_master"] = heard
        if args.alternate_prompt:
            started = time.monotonic()
            seconds = min(480.0, round(score["total_s"]))
            job = run.call("POST", "/project/generations",
                           json={"task": "music", "prompt": args.alternate_prompt,
                                 "duration_s": seconds, "seed": 76})  # fmt: skip
            done = run.wait_job(job["id"], "/generation/jobs/{}")
            if done["state"] == "succeeded":
                take = done["take"]
                alt_dir = release / "alternates"
                raw = alt_dir / "acestep_full_mix_48k_24bit.wav"
                shutil.copyfile(scratch / "generated" / take["id"] / "take.wav", raw)
                alt_master = alt_dir / "acestep_full_mix_loudness_matched.wav"
                alt_report = mastering.master(raw, alt_master, args.target_lufs, -1.0,
                                              args.max_limiting_db)  # fmt: skip
                report["alternate_acestep"] = {
                    "prompt": args.alternate_prompt, "seed": take["seed"], "device": take["device"],
                    "wall_s": round(time.monotonic() - started, 1), "model": take["model"],
                    "notes": take["notes"], "mastering": alt_report,
                    "files": {p.name: mastering.analyze(p) for p in (raw, alt_master)},
                    "tagger": tags([raw], models),
                    "status": "one stereo recording, not separable into instruments; "
                    "commercial use rests on the model authors' unverified statements",
                }  # fmt: skip
            else:
                report["alternate_acestep"] = {"status": "FAILED", "error": done["error"]}
        run.call("POST", "/project/close")
        scratches.append(scratch)

        deliverables = [
            master,
            mp3,
            premaster,
            preview_wav,
            preview_mp3,
            *[s["file"] for s in stems],
        ]
        report["files"] = {str(p.relative_to(release)).replace("\\", "/"):
                           mastering.analyze(p, boundaries if p in (master, premaster) else ())
                           for p in deliverables}  # fmt: skip
        report["sha256"] = {str(p.relative_to(release)).replace("\\", "/"): sha256(p)
                            for p in deliverables}  # fmt: skip
        report["master_vs_premaster"] = post.similarity(premaster, master)
        report["tagger"] = tags([master, *[s["file"] for s in stems]], models)
        report["repetition"] = repetition(score, master, work)
        report["stems"] = [{k: (str(v.name) if isinstance(v, Path) else v) for k, v in s.items()}
                           for s in stems]  # fmt: skip
        code = 0
    finally:
        with contextlib.suppress(Exception):
            run.call("POST", "/project/close")
        engine.terminate()
        try:
            engine.wait(timeout=20)
        except subprocess.TimeoutExpired:
            engine.kill()
        log.close()
        shutil.rmtree(work, ignore_errors=True)
        for scratch in scratches:  # verification projects made above; the engine has let go now
            if scratch.name.startswith("zz verification "):
                shutil.rmtree(scratch, onexc=_writable_then_retry)
        out = release / "reports" / f"technical_report_{tag}.json"
        out.write_text(json.dumps(report, indent=1, default=str), "utf-8")
        (release / "metadata" / f"provenance_{tag}.json").write_text(
            json.dumps({**provenance, "report": out.name,
                        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                       indent=1), "utf-8")  # fmt: skip
        print(f"report: {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
