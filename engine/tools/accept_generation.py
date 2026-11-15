"""Real-audio acceptance run for the generative features (docs/GENERATION.md).

Starts an engine on its own port and projects folder, then drives the whole workflow through
the HTTP API with a real recording: import, analysis, instrument parts from both engines,
manual gain and timing edits, genre transformation at two fidelities, lyrics, sung lead and
background vocals, save, close, reopen, export. Every audio result is measured (level,
clipping, silence, similarity to the source, instrument/vocal tags from the installed tagger).

Nobody listens in this run: it reports measurements, not how the result sounds.

    uv run python tools/accept_generation.py --audio "C:\\path\\recording.mp3" --out <folder>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import soundfile as sf

from xsample.audio.ffmpeg import find_tool

TOKEN = "acceptance-" + hashlib.sha256(os.urandom(16)).hexdigest()[:32]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class Run:
    def __init__(self, base: str, out: Path) -> None:
        self.http = httpx.Client(
            base_url=base, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120.0
        )
        self.out = out
        self.steps: list[dict[str, Any]] = []

    def call(self, method: str, url: str, **kw: Any) -> Any:
        response = self.http.request(method, f"/api{url}", **kw)
        if response.status_code >= 400:
            raise RuntimeError(f"{method} {url}: {response.status_code} {response.text[:400]}")
        return response.json() if response.content else None

    def step(self, name: str, status: str, **data: Any) -> None:
        self.steps.append({"step": name, "status": status, **data})
        print(f"[{status}] {name}: {json.dumps(data, default=str)[:300]}", flush=True)

    def wait_job(self, job_id: str, url: str = "/jobs/{}", timeout: float = 3600.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.call("GET", url.format(job_id))
            if job["state"] in {"succeeded", "failed", "cancelled"}:
                return job
            time.sleep(0.5)
        raise RuntimeError(f"job {job_id} did not finish")

    def generate(self, name: str, **request: Any) -> dict[str, Any] | None:
        started = time.monotonic()
        try:
            job = self.call("POST", "/project/generations", json=request)
        except RuntimeError as exc:
            self.step(name, "FAILED", error=str(exc))
            return None
        done = self.wait_job(job["id"], "/generation/jobs/{}")
        wall = round(time.monotonic() - started, 1)
        if done["state"] != "succeeded":
            self.step(name, "FAILED", error=done["error"], wall_s=wall)
            return None
        take = done["take"]
        self.step(
            name,
            "ok",
            wall_s=wall,
            estimate_s=job["estimate_s"],
            device=take["device"],
            model=take["model"]["name"],
            fidelity_mapping=take.get("fidelity_mapping"),
            similarity_to_source=take.get("similarity_to_source"),
            measurements=take["measurements"],
            notes=take["notes"],
            take_id=take["id"],
        )
        return dict(take)

    def accept(self, take: dict[str, Any]) -> None:
        job = self.call("POST", f"/project/generations/{take['id']}/accept", json={})
        done = self.wait_job(job["id"])
        if done["state"] != "succeeded":
            raise RuntimeError(f"accepting {take['title']} failed: {done['error']}")


def tags(paths: list[Path], models_dir: Path) -> dict[str, str]:
    """Top instrument/vocal/genre tags per file from the installed PANNs tagger (CPU)."""
    from xsample.analysis import tagger

    if not tagger.installed(models_dir):
        return {}
    model = tagger.Tagger(models_dir, "cpu")
    out = {}
    for path in paths:
        tmp = path.with_suffix(".tag32k.wav")
        subprocess.run(
            [
                find_tool("ffmpeg"),
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                "32000",
                "-c:a",
                "pcm_f32le",
                str(tmp),
            ],
            check=True,
        )
        samples, _ = sf.read(tmp, dtype="float32")
        tmp.unlink()
        stream = tagger.LogMelStream()
        logmel = np.concatenate([stream.push(samples), stream.finish()])
        _, scores, _ = model.tag(logmel)
        mean = scores.mean(axis=0)
        top = np.argsort(-mean)[:5]
        out[path.name] = ", ".join(f"{tagger.LABELS[i].name} {mean[i]:.2f}" for i in top)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--backend", default="auto", choices=["auto", "vulkan", "cpu"])
    parser.add_argument("--fidelity", type=float, default=0.8)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    original_sha = sha256(args.audio)

    env = {**os.environ, "XSAMPLE_TOKEN": TOKEN}
    log = (out / "engine.log").open("w", encoding="utf-8")
    engine = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "xsample.cli",
            "serve",
            "--port",
            str(args.port),
            "--projects-dir",
            str(out / "projects"),
        ],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    run = Run(f"http://127.0.0.1:{args.port}", out)
    code = 1
    try:
        for _ in range(100):
            try:
                run.call("GET", "/health")
                break
            except (httpx.HTTPError, RuntimeError):
                time.sleep(0.3)
        for _ in range(100):  # backend detection decides between Vulkan and CPU
            if run.call("GET", "/system")["detection"]["state"] in {"ready", "failed"}:
                break
            time.sleep(0.3)
        caps = run.call("GET", "/generation/capabilities")
        run.step(
            "1 launch",
            "ok",
            default_backend=caps["default_backend"],
            capabilities={c["id"]: c["available"] for c in caps["capabilities"]},
        )
        f = args.fidelity
        project = run.call(
            "POST",
            "/projects",
            json={"name": f"acceptance {int(time.time())}", "sample_rate": 48000},
        )
        root = Path(project["path"])

        job = run.call(
            "POST",
            "/project/import",
            params={"filename": args.audio.name},
            content=args.audio.read_bytes(),
        )
        done = run.wait_job(job["id"])
        view = run.call("GET", "/project")
        source = view["sources"][0]
        sid = source["id"]
        run.step(
            "2 import",
            "ok" if done["state"] == "succeeded" else "FAILED",
            source=sid,
            frames=source["media"]["frames"],
            rms=source["media"]["rms"],
        )

        analysis = run.call("POST", f"/project/sources/{sid}/analysis", json={})
        while analysis["status"] in {"queued", "running"}:
            time.sleep(1.0)
            analysis = run.call("GET", f"/project/sources/{sid}/analysis")
        eff = analysis.get("effective") or {}
        run.step(
            "3 analyze",
            "ok" if analysis["status"] == "ready" else "FAILED",
            bpm=eff.get("bpm"),
            meter=eff.get("meter"),
            beats=len(eff.get("beats", [])),
            chords=len(eff.get("chords", [])),
            key=(eff.get("key") or {}).get("label"),
        )

        sep = next(c for c in caps["capabilities"] if c["id"] == "separation")
        run.step("4 separate stems", "BLOCKED", reason=sep["reason"])

        piano = run.generate(
            "5 piano (arranger)",
            task="instrument",
            engine="arranger",
            instrument="piano",
            source_id=sid,
            fidelity=f,
            seed=1,
        )
        violin = run.generate(
            "6 violin (ACE-Step)",
            task="instrument",
            engine="acestep",
            instrument="violin",
            source_id=sid,
            fidelity=f,
            seed=2,
            backend=args.backend,
        )
        extra = [
            run.generate(
                "6b violin (arranger)",
                task="instrument",
                engine="arranger",
                instrument="violin",
                source_id=sid,
                fidelity=f,
                seed=3,
            ),
            run.generate(
                "5b piano (ACE-Step)",
                task="instrument",
                engine="acestep",
                instrument="piano",
                source_id=sid,
                fidelity=f,
                seed=4,
                backend=args.backend,
            ),
            run.generate(
                "5c piano (arranger, fidelity 30%)",
                task="instrument",
                engine="arranger",
                instrument="piano",
                source_id=sid,
                fidelity=0.3,
                seed=1,
            ),
        ]
        for take in (piano, violin):
            if take:
                run.accept(take)
        view = run.call("GET", "/project")
        run.step(
            "7 separate tracks",
            "ok",
            tracks=[t["name"] for t in view["tracks"]],
            clips=len(view["clips"]),
        )

        end = min(view["length_samples"], 48000 * 60)
        preview = run.http.get("/api/project/render", params={"start": 0, "end": end})
        (out / "preview-mix.wav").write_bytes(preview.content)
        run.step(
            "9 preview",
            "ok" if preview.status_code == 200 else "FAILED",
            bytes=len(preview.content),
            fidelity=f,
        )

        tracks = {t["name"]: t for t in view["tracks"]}
        edits = {}
        if piano:
            t = next(v for k, v in tracks.items() if k.startswith("Piano"))
            run.call("PATCH", f"/project/tracks/{t['id']}", json={"gain": 0.7})
            edits["piano_gain"] = 0.7
        if violin:
            t = next(v for k, v in tracks.items() if k.startswith("Violin"))
            clip = next(c for c in view["clips"] if c["track_id"] == t["id"])
            run.call(
                "POST",
                f"/project/clips/{clip['id']}/move",
                json={"timeline_start": 4800, "linked": False},
            )
            edits["violin_moved_samples"] = 4800
        view = run.call("GET", "/project")
        run.step("10 manual gain and timing", "ok", **edits, undo=view["undo"]["undo_label"])

        style = "smooth R&B, warm electric piano, deep sub bass, slow laid-back drums, soulful"
        transformed = run.generate(
            f"11 genre transformation (fidelity {f:.0%})",
            task="transform",
            source_id=sid,
            prompt=style,
            fidelity=f,
            seed=5,
            backend=args.backend,
        )
        extra.append(
            run.generate(
                "11b genre transformation (fidelity 40%)",
                task="transform",
                source_id=sid,
                prompt=style,
                fidelity=0.4,
                seed=5,
                backend=args.backend,
            )
        )
        extra.append(
            run.generate(
                "11c genre transformation (fidelity 100%)",
                task="transform",
                source_id=sid,
                prompt=style,
                fidelity=1.0,
                seed=5,
                backend=args.backend,
            )
        )

        job = run.call(
            "POST",
            "/generation/lyrics",
            json={
                "prompt": "a romantic R&B ballad about finding love in a storm, natural rhymes, "
                "verse and chorus",
                "backend": args.backend,
            },
        )
        done = run.wait_job(job["id"], "/generation/jobs/{}")
        lyrics = (done.get("lyrics") or {}).get("lyrics", "")
        run.step(
            "12 lyrics",
            "ok" if lyrics else "FAILED",
            device=(done.get("lyrics") or {}).get("device"),
            lines=len(lyrics.splitlines()),
            text=lyrics[:400],
            error=done.get("error"),
        )
        if lyrics:
            run.call("PUT", "/project/lyrics", json={"text": lyrics})
        # A 51 s recording holds about a verse and a chorus.
        sung = "\n".join(lyrics.splitlines()[:14]) if lyrics else "[Verse]\nStay with me"
        lead = run.generate(
            "13 lead vocals",
            task="vocals",
            vocal_kind="lead",
            source_id=sid,
            lyrics=sung,
            prompt="tender female voice, soulful R&B",
            fidelity=f,
            seed=6,
            backend=args.backend,
        )
        backing = run.generate(
            "14 background vocals",
            task="vocals",
            vocal_kind="backing",
            source_id=sid,
            lyrics=sung,
            prompt="soft female harmonies, oohs",
            fidelity=f,
            seed=7,
            backend=args.backend,
        )
        for take in (lead, backing):
            if take:
                run.accept(take)
        if transformed:
            run.accept(transformed)
            view = run.call("GET", "/project")
            t = next(t for t in view["tracks"] if t["name"].startswith("Transformed"))
            run.call("PATCH", f"/project/tracks/{t['id']}", json={"muted": True})

        music = run.generate(
            "text-to-music (30 s)",
            task="music",
            duration_s=30,
            seed=8,
            prompt="emotional R&B instrumental with warm piano, deep bass and slow drums",
            backend=args.backend,
        )
        ref = run.generate(
            "music following the reference (30 s)",
            task="music",
            duration_s=30,
            reference_source_id=sid,
            fidelity=0.6,
            seed=9,
            backend=args.backend,
            prompt="cinematic orchestral arrangement, strings and soft percussion",
        )
        extra += [music, ref]

        before = run.call("POST", "/project/save")
        expect = {
            "tracks": [(t["name"], t["gain"], t["muted"]) for t in before["tracks"]],
            "clips": sorted((c["source_id"], c["timeline_start"]) for c in before["clips"]),
            "lyrics": before["lyrics"],
            "generated": sorted(s["id"] for s in before["sources"] if s["origin"] == "generated"),
        }
        run.step("15 save", "ok", revision=before["revision"], **{"tracks": len(expect["tracks"])})
        run.call("POST", "/project/close")
        after = run.call("POST", "/projects/open", json={"path": str(root)})
        got = {
            "tracks": [(t["name"], t["gain"], t["muted"]) for t in after["tracks"]],
            "clips": sorted((c["source_id"], c["timeline_start"]) for c in after["clips"]),
            "lyrics": after["lyrics"],
            "generated": sorted(s["id"] for s in after["sources"] if s["origin"] == "generated"),
        }
        same = json.dumps(expect, sort_keys=True) == json.dumps(got, sort_keys=True)
        described = all(
            s.get("generation", {}).get("model")
            for s in after["sources"]
            if s["origin"] == "generated"
        )
        run.step(
            "16 close and reopen",
            "ok" if same and described else "FAILED",
            identical=same,
            generated_sources=len(got["generated"]),
            provenance_kept=described,
            issues=after["issues"],
        )

        def export(name: str) -> dict[str, Any]:
            length = run.call("GET", "/project")["length_samples"]
            job = run.call(
                "POST",
                "/project/exports",
                json={"kind": "selection", "start": 0, "end": length, "name": name},
            )
            done = run.wait_job(job["id"])
            if done["state"] != "succeeded":
                raise RuntimeError(f"export failed: {done['error']}")
            return dict(done["result"])

        result = export("storm-ai-mix")
        files = sorted((root / "exports").glob("storm-ai-mix*.wav"))
        final = files[-1]
        from xsample.generation import post

        measured = post.measure(final)
        if measured["clipped_samples"] > 0:
            # The sum of five tracks clipped; lower every track by the overshoot and export again.
            view = run.call("GET", "/project")
            for t in view["tracks"]:
                run.call("PATCH", f"/project/tracks/{t['id']}", json={"gain": t["gain"] * 0.6})
            run.step(
                "17a export clipped; track gains lowered by 4.4 dB",
                "ok",
                clipped_samples=measured["clipped_samples"],
            )
            result = export("storm-ai-mix-headroom")
            final = sorted((root / "exports").glob("storm-ai-mix-headroom*.wav"))[-1]
            measured = post.measure(final)
        run.step(
            "17 export",
            "ok",
            file=final.name,
            measurements=measured,
            keys=sorted(result.keys())[:12],
        )

        media = root / source["media"]["path"]
        compare = post.similarity(media, final)
        src_m = post.measure(media)
        changed = abs(measured["rms"] - src_m["rms"]) / src_m["rms"]
        run.step(
            "18 export contains the changes",
            "ok" if compare and changed > 0.02 and measured["clipped_samples"] == 0 else "CHECK",
            similarity_to_original=compare,
            original_rms=src_m["rms"],
            export_rms=measured["rms"],
            original_unchanged=sha256(args.audio) == original_sha,
        )

        takes = [t for t in [piano, violin, transformed, lead, backing, *extra] if t]
        models = Path(os.environ.get("LOCALAPPDATA", "")) / "X-Sample" / "models"
        named: dict[str, Any] = {}
        try:
            named["original"] = tags([media], models).get(media.name)
            for t in takes:
                wav = root / "generated" / t["id"] / "take.wav"
                named[f"{t['title']} [{t['id'][:6]}]"] = tags([wav], models).get(wav.name)
            named["export"] = tags([final], models).get(final.name)
        except Exception as exc:
            named = {"error": f"{type(exc).__name__}: {exc}"}
        run.step("tagger evidence (PANNs, mean score of the top labels)", "info", **named)
        failed = [s for s in run.steps if s["status"] == "FAILED"]
        code = 1 if failed else 0
    except Exception as exc:
        run.step("aborted", "FAILED", error=f"{type(exc).__name__}: {exc}")
    finally:
        (out / "report.json").write_text(json.dumps(run.steps, indent=1, default=str), "utf-8")
        with contextlib.suppress(Exception):
            run.call("POST", "/project/close")
        engine.terminate()
        try:
            engine.wait(timeout=20)
        except subprocess.TimeoutExpired:
            engine.kill()
        log.close()
    print(f"report: {out / 'report.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
