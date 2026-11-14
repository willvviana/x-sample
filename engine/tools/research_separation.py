"""Research-only separation of your own recordings, for listening comparisons. RESEARCH ONLY.

    uv run python tools/research_separation.py run MIX.wav [--backend cpu|directml]
        [--ref drums=D.wav --ref bass=B.wav --ref other=O.wav --ref vocals=V.wav]
        [--resample] [--name LABEL] [--out-root DIR]
    uv run python tools/research_separation.py listen RUN_DIR

`run` copies the recording into a new folder under `<data dir>/research/`, separates it with
the research-only HTDemucs export in a real worker process (memory limit, cancellable with
Ctrl+C), and writes the stems, `report.json` and `listen.html` there. Nothing is written to a
project, and the stems are registered so the editor refuses to import them.

Two modes:
- **Mix only**: the report holds processing performance and descriptive levels. It makes no
  statement about separation accuracy; that needs your ears (`listen`).
- **Mix plus isolated reference stems** (`--ref`): SDR / SI-SDR (NumPy, not museval), timing
  alignment and cross-stem leakage against your references, as well as listening.

The model needs 44.1 kHz. Other rates are refused unless `--resample` is given (FFmpeg soxr);
the report then says the audio was resampled. The original file is only read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import html
import http.server
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

from xsample.api.app import EngineState
from xsample.audio.ffmpeg import find_tool
from xsample.config import EngineSettings
from xsample.jobs.manager import JobManager
from xsample.project import layout
from xsample.runtime import win_gpu
from xsample.separation import htdemucs, metrics, research
from xsample.separation import job as separation_job

SR = htdemucs.SAMPLE_RATE
MAX_LAG = SR // 20  # 50 ms
BLOCK = 1 << 16
PREFIX = "research-only"


class Refused(Exception):
    """The input cannot be used as it is; the message says what to do."""


# --- input ----------------------------------------------------------------------------------


def to_working_copy(src: Path, dst: Path, resample: bool) -> dict[str, Any]:
    """Float32 WAV at 44.1 kHz in the run folder. Returns what was read and what was done."""
    try:
        info = sf.info(src)
    except (RuntimeError, OSError) as exc:
        raise Refused(f"{src.name} is not a readable audio file ({exc})") from exc
    if info.channels not in (1, 2):
        raise Refused(f"{src.name} has {info.channels} channels; mono or stereo is needed")
    if info.frames == 0:
        raise Refused(f"{src.name} is empty")
    done: dict[str, Any] = {
        "name": src.name,
        "sha256": research.file_sha256(src),
        "format": info.format,
        "subtype": info.subtype,
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "resampled": False,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    if info.samplerate == SR:
        with (
            sf.SoundFile(src) as fin,
            sf.SoundFile(dst, "w", samplerate=SR, channels=info.channels, subtype="FLOAT") as fout,
        ):
            while (block := fin.read(BLOCK, dtype="float32", always_2d=True)).size:
                fout.write(block)
    elif not resample:
        raise Refused(
            f"{src.name} is {info.samplerate} Hz and the model needs {SR} Hz. Export it at "
            f"{SR} Hz, or pass --resample to convert a copy (the report will say so)."
        )
    else:
        subprocess.run(
            [
                find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(src),
                "-af", "aresample=resampler=soxr:precision=28", "-ar", str(SR),
                "-c:a", "pcm_f32le", str(dst),
            ],
            check=True,
        )  # fmt: skip
        done["resampled"] = True
        done["resampler"] = "FFmpeg soxr, precision 28"
    done["working_frames"] = sf.info(dst).frames
    return done


def pcm_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with sf.SoundFile(path) as handle:
        while (block := handle.read(BLOCK, dtype="float32", always_2d=True)).size:
            digest.update(np.ascontiguousarray(block, dtype="<f4").tobytes())
    return digest.hexdigest()


def stereo(path: Path) -> np.ndarray:
    """(2, samples) float32; mono is duplicated, as the separator's input is."""
    data = sf.read(path, dtype="float32", always_2d=True)[0].T
    return np.repeat(data, 2, axis=0) if data.shape[0] == 1 else data


# --- the job --------------------------------------------------------------------------------


class WorkerWatch:
    """Samples the worker process while the job runs: CPU time, memory, dedicated VRAM."""

    def __init__(self) -> None:
        self.rss = 0
        self.cpu_s = 0.0
        self.vram: dict[str, int] = {}

    def sample(self, pid: int | None) -> None:
        if pid is None:
            return
        # The pid the job reports can be a launcher; the interpreter doing the work is then
        # its child, so the whole tree is measured.
        try:
            root = psutil.Process(pid)
            tree = [root, *root.children(recursive=True)]
        except (psutil.Error, OSError):
            return
        cpu, rss = 0.0, 0
        vram: dict[str, int] = {}
        for proc in tree:
            try:
                times = proc.cpu_times()
                cpu += times.user + times.system
                rss += proc.memory_info().rss
                for usage in win_gpu.process_gpu_memory(proc.pid):
                    key = f"{usage.luid[0]:x}:{usage.luid[1]:x}"
                    vram[key] = vram.get(key, 0) + usage.dedicated_bytes
            except (psutil.Error, OSError):
                continue
        self.cpu_s = max(self.cpu_s, cpu)
        self.rss = max(self.rss, rss)
        for key, value in vram.items():
            self.vram[key] = max(self.vram.get(key, 0), value)

    def report(self) -> dict[str, Any]:
        try:
            names = {f"{a.luid[0]:x}:{a.luid[1]:x}": a.name for a in win_gpu.dxgi_adapters()}
        except OSError:
            names = {}
        return {
            "worker_cpu_s": round(self.cpu_s, 1),
            "worker_peak_rss_mib": round(self.rss / 2**20, 1),
            "worker_peak_dedicated_vram_mib": {
                names.get(k, k): round(v / 2**20, 1) for k, v in self.vram.items() if v
            },
            "sampling": "every 0.25 s from outside the worker; short peaks can be missed",
        }


def run_job(run_dir: Path, media: str, frames: int, sha: str, backend: str) -> dict[str, Any]:
    os.environ[htdemucs.RESEARCH_ENV] = "1"  # inherited by the worker; this process only
    # No server is started here: the token only satisfies the settings type.
    settings = EngineSettings(token="unused", detect_on_startup=False)  # noqa: S106
    manager = JobManager(settings, on_finished=EngineState._clean_failed_separation)
    watch = WorkerWatch()
    try:
        job = manager.submit(
            "separate_audio",
            {
                "project_dir": str(run_dir),
                "run_id": uuid.uuid4().hex,
                "source_id": "src_" + sha[:12],
                "media_path": media,
                "media_sha256": sha,
                "sample_rate": SR,
                "frames": frames,
                "model_id": htdemucs.MODEL_ID,
                "purpose": "research_eval",
                "backend": backend,
                "overlap": None,
                "allow_test_double": False,
            },
        )
        started = time.monotonic()
        last = -1.0
        try:
            while True:
                snap = manager.get(job.id)
                watch.sample(snap.get("worker_pid"))
                if snap["state"] in {"succeeded", "failed", "cancelled"}:
                    break
                if snap["progress"] - last >= 0.1:
                    last = snap["progress"]
                    print(f"  {snap['progress']:4.0%} {snap['message'] or ''}", file=sys.stderr)
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("  cancelling (waits for the current segment)…", file=sys.stderr)
            manager.cancel(job.id)
            snap = manager.wait(job.id, timeout=120)
        snap["wall_s"] = round(time.monotonic() - started, 2)
        snap["watch"] = watch.report()
        return snap
    finally:
        manager.shutdown()


# --- measurements ---------------------------------------------------------------------------


def db10(ratio: float) -> float | None:
    return None if ratio <= 0 or not math.isfinite(ratio) else round(10 * math.log10(ratio), 2)


def num(value: float) -> float | None:
    return None if not math.isfinite(value) else round(value, 2)


def describe(mix: np.ndarray, stems: dict[str, Path]) -> dict[str, Any]:
    """Levels only. These describe the files; they do not say whether a stem is correct."""
    energy = float(np.sum(mix.astype(np.float64) ** 2))
    out: dict[str, Any] = {}
    total = np.zeros_like(mix, dtype=np.float64)
    for name, path in stems.items():
        est = stereo(path)
        total += est
        own = float(np.sum(est.astype(np.float64) ** 2))
        out[name] = {
            "frames": est.shape[1],
            "length_equals_input": est.shape == mix.shape,
            "peak": round(float(np.abs(est).max()), 4),
            "level_db_re_mix": db10(own / energy) if energy else None,
            "samples_over_full_scale": int((np.abs(est) > 1.0).sum()),
        }
    residual = float(np.sum((mix - total) ** 2))
    return {
        "stems": out,
        "sum_of_stems_vs_mix_db": db10(residual / energy) if energy else None,
        "meaning": "descriptive levels; no separation accuracy is measured without references",
    }


def score(refs: dict[str, np.ndarray], stems: dict[str, Path], mix: np.ndarray) -> dict[str, Any]:
    """SDR / SI-SDR, lag and leakage of each estimate against the user's reference stems."""
    out: dict[str, Any] = {"stems": {}}
    norms = {k: float(np.sum(r.astype(np.float64) ** 2)) for k, r in refs.items()}
    for name, ref in refs.items():
        est = stereo(stems[name])
        entry: dict[str, Any] = {"reference_silent": norms[name] == 0.0}
        if norms[name] > 0.0:
            median, used, skipped = metrics.windowed_median(metrics.sdr, ref, est, SR)
            entry.update(
                sdr_db=num(metrics.sdr(ref, est)),
                si_sdr_db=num(metrics.si_sdr(ref, est)),
                sdr_median_1s_db=num(median),
                windows_used=used,
                windows_silent=skipped,
                lag_samples=metrics.best_lag(ref, est, MAX_LAG),
                mix_as_estimate_sdr_db=num(metrics.sdr(ref, mix)),
            )
        e64 = est.astype(np.float64)
        own = float(np.sum(e64**2))
        # Share of the estimate's energy that lies along each OTHER reference (a projection,
        # not BSS-Eval SIR). Lower is better; references that resemble each other inflate it.
        entry["leakage_db"] = {
            other: db10(float(np.sum(e64 * r)) ** 2 / (norms[other] * own))
            for other, r in refs.items()
            if other != name and norms[other] > 0.0 and own > 0.0
        }
        out["stems"][name] = entry
    total = np.sum([r.astype(np.float64) for r in refs.values()], axis=0)
    energy = float(np.sum(mix.astype(np.float64) ** 2))
    out["references_sum_vs_mix_db"] = db10(float(np.sum((mix - total) ** 2)) / energy)
    out["references_cover_all_stems"] = set(refs) == set(htdemucs.SOURCES)
    out["metric"] = "NumPy SDR / SI-SDR (xsample.separation.metrics); not museval BSS-Eval"
    out["lag_window_ms"] = 50
    return out


# --- listening page -------------------------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research listening: __TITLE__</title>
<link rel="icon" href="data:,">
<style>
:root { color-scheme: light dark; --bg:#f6f6f8; --fg:#16161d; --card:#fff; --line:#d5d5de;
  --accent:#5b4bdb; --warn:#8a1c1c; --warnbg:#fde8e8; }
@media (prefers-color-scheme: dark) { :root { --bg:#15151a; --fg:#ececf2; --card:#1f1f27;
  --line:#3a3a47; --accent:#9d92ff; --warn:#ffb4b4; --warnbg:#402020; } }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg);
  font:15px/1.45 system-ui, sans-serif; }
main { max-width:860px; margin:0 auto; }
.warn { background:var(--warnbg); color:var(--warn); padding:10px 12px; border-radius:8px;
  font-weight:600; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
  padding:14px; margin-top:14px; }
button { font:inherit; padding:8px 12px; border-radius:8px; border:1px solid var(--line);
  background:var(--card); color:var(--fg); cursor:pointer; }
button[aria-pressed=true] { background:var(--accent); color:#fff; border-color:var(--accent); }
.row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
input[type=range] { flex:1; min-width:180px; }
table { border-collapse:collapse; width:100%; font-size:14px; }
td, th { text-align:left; padding:4px 8px; border-bottom:1px solid var(--line); }
pre { white-space:pre-wrap; font-size:12.5px; margin:0; }
small { opacity:.75; }
</style></head><body><main>
<p class="warn">__NOTICE__</p>
<h1>__TITLE__</h1>
<p><small>__SUBTITLE__</small></p>
<div class="card">
  <div class="row"><button id="play">Play</button><button id="stop">To start</button>
    <input id="pos" type="range" min="0" max="1" step="0.001" value="0" aria-label="Position">
    <span id="clock">0:00.0</span></div>
  <p><small>Choose what you hear. Everything stays in step, so switching compares the same
  moment. Keys: space plays or pauses, 1 to 9 choose a track.</small></p>
  <div class="row" id="tracks"></div>
</div>
<div class="card"><h2>What to listen for</h2><ul>
  <li><b>Artifacts:</b> watery or metallic sound, pumping, missing attacks, dull highs.</li>
  <li><b>Leakage:</b> other instruments audible in a stem; solo each stem in quiet passages.</li>
  <li><b>Timing:</b> switch between the original and a stem on sharp hits: no flam or echo.</li>
  <li><b>Completeness:</b> does anything from the original vanish from every stem?</li>
</ul><p><small>__MODE__</small></p></div>
<div class="card"><h2>Measurements</h2>__TABLE__</div>
<div class="card"><h2>Run</h2><pre>__RUN__</pre></div>
<script>
const tracks = __TRACKS__;
const box = document.getElementById("tracks"), pos = document.getElementById("pos");
const clock = document.getElementById("clock"), play = document.getElementById("play");
const audios = tracks.map((t) => {
  const a = new Audio(t.file); a.preload = "auto"; a.muted = true; return a; });
let current = 0, playing = false;
const fmt = (s) => Math.floor(s / 60) + ":" + (s % 60).toFixed(1).padStart(4, "0");
function choose(i) {
  if (i < 0 || i >= audios.length) return;
  current = i; audios.forEach((a, k) => { a.muted = k !== i; });
  [...box.children].forEach((b, k) => b.setAttribute("aria-pressed", String(k === i)));
}
tracks.forEach((t, i) => { const b = document.createElement("button");
  b.textContent = (i + 1) + " · " + t.label; b.onclick = () => choose(i); box.appendChild(b); });
function seek(t) { audios.forEach((a) => { a.currentTime = t; }); }
async function start() { const t = audios[current].currentTime; seek(t);
  await Promise.all(audios.map((a) => a.play())); playing = true; play.textContent = "Pause"; }
function pause() { audios.forEach((a) => a.pause()); seek(audios[current].currentTime);
  playing = false; play.textContent = "Play"; }
play.onclick = () => (playing ? pause() : start());
document.getElementById("stop").onclick = () => { pause(); seek(0); };
pos.oninput = () => { const d = audios[0].duration || 0; seek(pos.value * d); };
audios[0].onended = () => { pause(); seek(0); };
setInterval(() => { const a = audios[current], d = a.duration || 0;
  if (d) pos.value = a.currentTime / d; clock.textContent = fmt(a.currentTime);
  // Elements can drift apart by a few milliseconds; the silent ones follow the audible one.
  if (playing) audios.forEach((o) => {
    if (o !== a && Math.abs(o.currentTime - a.currentTime) > 0.03)
      o.currentTime = a.currentTime; });
}, 200);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space") {
    // A focused button already acts on space; handling it here too would toggle twice.
    if (e.target.tagName !== "BUTTON") { e.preventDefault(); play.click(); } }
  else if (/^[1-9]$/.test(e.key)) choose(Number(e.key) - 1); });
choose(0);
</script></main></body></html>
"""


def table(report: dict[str, Any]) -> str:
    rows = []
    scored = report.get("against_references")
    for name, d in report["descriptive"]["stems"].items():
        s = (scored or {}).get("stems", {}).get(name, {})
        cells = [
            name,
            d["level_db_re_mix"],
            d["peak"],
            s.get("sdr_db", "-"),
            s.get("si_sdr_db", "-"),
            s.get("lag_samples", "-"),
        ]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in cells) + "</tr>")
    head = (
        "<tr>"
        + "".join(
            f"<th>{h}</th>"
            for h in (
                "Stem",
                "Level re mix (dB)",
                "Peak",
                "SDR (dB)",
                "SI-SDR (dB)",
                "Lag (samples)",
            )
        )
        + "</tr>"
    )
    note = (
        "SDR, SI-SDR and lag are against your reference stems (NumPy, not museval)."
        if scored
        else "No reference stems were given: nothing here measures separation accuracy."
    )
    return f"<table>{head}{''.join(rows)}</table><p><small>{note}</small></p>"


def write_page(run_dir: Path, report: dict[str, Any], tracks: list[dict[str, str]]) -> None:
    brief = {k: report[k] for k in ("input", "model", "performance") if k in report}
    page = (
        PAGE.replace("__TITLE__", html.escape(report["label"]))
        .replace("__NOTICE__", html.escape(research.NOTICE))
        .replace(
            "__SUBTITLE__",
            html.escape(f"{report['model']['id']} · {report['created_at']} · {report['mode']}"),
        )
        .replace(
            "__MODE__",
            "Reference stems were supplied: the table adds objective numbers to your listening."
            if report.get("against_references")
            else "Mix-only run: judgement here is by listening. The numbers below are levels "
            "and timings, not accuracy.",
        )
        .replace("__TABLE__", table(report))
        .replace("__RUN__", html.escape(json.dumps(brief, indent=1)))
        .replace("__TRACKS__", json.dumps(tracks))
    )
    (run_dir / "listen.html").write_text(page, encoding="utf-8")


# --- commands -------------------------------------------------------------------------------


def parse_refs(items: list[str]) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or name not in htdemucs.SOURCES or name in refs:
            raise Refused(f"--ref takes STEM=FILE once per stem, STEM in {htdemucs.SOURCES}")
        refs[name] = Path(path)
    return refs


def cmd_run(args: argparse.Namespace) -> int:
    mix_src = Path(args.mix).resolve()
    refs_src = parse_refs(args.ref)
    label = args.name or mix_src.stem
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "run"
    root = Path(args.out_root) if args.out_root else research.research_root()
    run_dir = root / f"{dt.datetime.now():%Y%m%d-%H%M%S}-{slug}"
    run_dir.mkdir(parents=True)
    (run_dir / "RESEARCH_ONLY.txt").write_text(research.NOTICE + "\n", encoding="utf-8")
    print(research.NOTICE, file=sys.stderr)
    try:
        media = f"{layout.MEDIA}/mix.wav"
        source = to_working_copy(mix_src, run_dir / media, args.resample)
        frames = source["working_frames"]
        ref_info: dict[str, Any] = {}
        for name, path in refs_src.items():
            dst = run_dir / "references" / f"reference.{name}.wav"
            ref_info[name] = to_working_copy(path.resolve(), dst, args.resample)
            if ref_info[name]["working_frames"] != frames:
                raise Refused(
                    f"reference {name} has {ref_info[name]['working_frames']} samples and the "
                    f"mix has {frames}; references must be exported with the same start and "
                    "length as the mix"
                )
    except Refused as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"Refused: {exc}", file=sys.stderr)
        return 2

    print(f"Separating {frames / SR:.1f} s on {args.backend}…", file=sys.stderr)
    snap = run_job(run_dir, media, frames, pcm_sha256(run_dir / media), args.backend)
    if snap["state"] != "succeeded":
        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"Separation {snap['state']}: {snap.get('error')}", file=sys.stderr)
        return 1
    result = snap["result"]

    stems: dict[str, Path] = {}
    (run_dir / "stems").mkdir()
    for stem in result["stems"]:
        target = run_dir / "stems" / f"{PREFIX}.{stem['stem']}.wav"
        shutil.move(str(run_dir / stem["path"]), target)
        stems[stem["stem"]] = target
    separation_job.cleanup(run_dir, result["run_id"])
    ledger = research.record_outputs(
        stems.values(), model_identity=result["model"]["identity"], run=run_dir.name
    )

    mix = stereo(run_dir / media)
    audio_s = frames / SR
    elapsed = result["metrics"]["elapsed_s"]
    report: dict[str, Any] = {
        "notice": research.NOTICE,
        "label": label,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "mix plus reference stems" if refs_src else "mix only (listening)",
        "input": source,
        "references": ref_info,
        "model": {
            **result["model"],
            "purpose": "research_eval",
            "license": htdemucs.LICENSE.to_json(),
            "segment_samples": result["report"]["segment_samples"],
            "overlap": result["report"]["overlap"],
            "segments": result["report"]["segments"],
        },
        "performance": {
            "audio_s": round(audio_s, 2),
            "separation_s": round(elapsed, 2),
            "real_time_factor": round(elapsed / audio_s, 3),  # below 1 is faster than real time
            "job_wall_s_including_worker_start": snap["wall_s"],
            "worker_peak_memory_mib_job_object": round(
                (snap.get("peak_worker_memory_bytes") or 0) / 2**20, 1
            ),
            **snap["watch"],
        },
        "resum_error_db": result["report"]["resum_error_db"],
        "descriptive": describe(mix, stems),
        "outputs_registered_as_research_only": [e["file"] for e in ledger],
    }
    if refs_src:
        refs = {n: stereo(run_dir / "references" / f"reference.{n}.wav") for n in refs_src}
        report["against_references"] = score(refs, stems, mix)
    (run_dir / "report.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")

    tracks = [{"label": "Original mix", "file": media}]
    tracks += [{"label": f"Stem: {n}", "file": f"stems/{p.name}"} for n, p in stems.items()]
    tracks += [
        {"label": f"Reference: {n}", "file": f"references/reference.{n}.wav"} for n in refs_src
    ]
    write_page(run_dir, report, tracks)
    shown = ("mode", "performance", "resum_error_db", "descriptive")
    summary = {"run_dir": str(run_dir), **{k: report[k] for k in shown}}
    summary["against_references"] = report.get("against_references")
    print(json.dumps(summary, indent=1, default=str))
    print(
        f'\nListen: uv run python tools/research_separation.py listen "{run_dir}"', file=sys.stderr
    )
    return 0


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with single byte ranges: browsers cannot seek audio without them."""

    def send_head(self) -> Any:
        header = self.headers.get("Range", "")
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
        path = Path(self.translate_path(self.path))
        if not match or not path.is_file() or not (match.group(1) or match.group(2)):
            return super().send_head()
        size = path.stat().st_size
        if match.group(1):
            first = int(match.group(1))
            last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
        else:  # "bytes=-N": the last N bytes
            first, last = max(0, size - int(match.group(2))), size - 1
        if first > last or first >= size:
            self.send_error(416, "Requested range not satisfiable")
            return None
        handle = path.open("rb")
        handle.seek(first)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        self._remaining = last - first + 1
        return handle

    def copyfile(self, source: Any, outputfile: Any) -> None:
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            super().copyfile(source, outputfile)
            return
        self._remaining = None
        while remaining > 0 and (chunk := source.read(min(BLOCK, remaining))):
            outputfile.write(chunk)
            remaining -= len(chunk)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        del format, args  # quiet: the page asks for many ranges


def cmd_listen(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    if not (run_dir / "listen.html").is_file():
        print("No listen.html in that folder", file=sys.stderr)
        return 2
    handler = functools.partial(RangeHandler, directory=str(run_dir))
    # Loopback only, on a free port: the recordings are served to this machine and no further.
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/listen.html"
    print(f"{url}\nCtrl+C stops the page server.", file=sys.stderr)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("mix")
    run.add_argument("--ref", action="append", default=[], metavar="STEM=FILE")
    run.add_argument("--backend", default="cpu", choices=["cpu", "directml"])
    run.add_argument("--resample", action="store_true")
    run.add_argument("--name")
    run.add_argument("--out-root")
    run.set_defaults(func=cmd_run)
    listen = sub.add_parser("listen")
    listen.add_argument("run_dir")
    listen.add_argument("--port", type=int, default=0)
    listen.add_argument("--no-browser", action="store_true")
    listen.set_defaults(func=cmd_listen)
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
