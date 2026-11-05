"""End-to-end smoke test against a real engine (`xsample smoke`).

Starts `xsample serve` on a free loopback port with a fresh token and throwaway data and
project folders (real projects and caches are never touched). It checks health, token, Host
and CSP enforcement, backend detection, a CPU probe (and a strict DirectML probe when a GPU is
detected, or required), project creation, import of a generated test signal with a non-ASCII
name through FFmpeg, analysis (reporting which recognisers and backends actually ran), export
and ffprobe of the export. Every check is recorded with its measured value; a failed check is
reported as failed.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import psutil
import soundfile as sf

from xsample.audio.ffmpeg import find_tool

Status = Literal["pass", "fail", "skip", "info"]
GpuMode = Literal["auto", "require", "off"]
TONE_SECONDS = 12.0
TONE_BPM = 120.0


@dataclass
class SmokeCheck:
    id: str
    status: Status
    detail: str
    value: Any = None


@dataclass
class SmokeReport:
    ok: bool = True
    checks: list[SmokeCheck] = field(default_factory=list)
    seconds: float = 0.0

    def add(self, id_: str, status: Status, detail: str, value: Any = None) -> None:
        self.checks.append(SmokeCheck(id_, status, detail, value))
        if status == "fail":
            self.ok = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "seconds": round(self.seconds, 1),
            "checks": [asdict(c) for c in self.checks],
        }


class _Client:
    def __init__(self, port: int, token: str) -> None:
        self.port, self.token = port, token

    def request(
        self,
        method: str,
        path: str,
        body: bytes | dict[str, Any] | None = None,
        *,
        auth: bool = True,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = {"Host": f"127.0.0.1:{self.port}"}
        if auth:
            h["Authorization"] = f"Bearer {self.token}"
        data: bytes | None = None
        if isinstance(body, dict):
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        elif body is not None:
            data = body
            h["Content-Type"] = "application/octet-stream"
        h.update(headers or {})
        try:
            conn.request(method, path, body=data, headers=h)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    def json(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        status, _, data = self.request(method, path, body)
        if status >= 400:
            raise RuntimeError(f"{method} {path} -> {status}: {data[:300]!r}")
        return json.loads(data) if data else None

    def wait_job(self, job_id: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job: dict[str, Any] = self.json("GET", f"/api/jobs/{job_id}")
            if job["state"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(0.3)
        raise TimeoutError(f"job {job_id} did not finish within {timeout:.0f} s")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _test_signal(path: Path) -> None:
    """Clicks at 120 BPM over an A minor triad: a known tempo for a quick sanity check."""
    rate = 44100
    t = np.arange(int(TONE_SECONDS * rate)) / rate
    chord = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.63, 329.63)) * 0.08
    clicks = np.zeros_like(t)
    for k in range(int(TONE_SECONDS * TONE_BPM / 60)):
        start = int(k * 60 / TONE_BPM * rate)
        n = min(len(t) - start, 2205)
        clicks[start : start + n] += np.exp(-np.arange(n) / 200.0) * (0.6 if k % 4 == 0 else 0.4)
    mono = (chord + clicks).astype(np.float32)
    sf.write(path, np.stack([mono, mono * 0.9], axis=1), rate, subtype="PCM_16")


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(psutil.Error):
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            with contextlib.suppress(psutil.Error):
                child.kill()
        parent.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)


@contextlib.contextmanager
def _engine(
    work: Path, models_from: Path | None
) -> Iterator[tuple[_Client, subprocess.Popen[bytes]]]:
    data, projects = work / "data", work / "projects"
    data.mkdir()
    projects.mkdir()
    if models_from is not None and models_from.is_dir():
        shutil.copytree(models_from, data / "models")
    port, token = _free_port(), secrets.token_urlsafe(32)
    env = {**os.environ, "XSAMPLE_TOKEN": token}
    env.pop("XSAMPLE_DATA_DIR", None)
    env.pop("XSAMPLE_PROJECTS_DIR", None)
    log = (work / "engine.log").open("wb")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "xsample.cli", "serve", "--port", str(port),
            "--data-dir", str(data), "--projects-dir", str(projects), "--log-level", "warning",
        ],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )  # fmt: skip
    client = _Client(port, token)
    try:
        deadline = time.monotonic() + 60
        while True:
            with contextlib.suppress(OSError):
                if client.request("GET", "/api/health", auth=False, timeout=2)[0] == 200:
                    break
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("engine did not start; see engine.log")
            time.sleep(0.3)
        yield client, proc
    finally:
        _kill_tree(proc)
        log.close()


def run(
    *,
    gpu: GpuMode = "auto",
    models_from: Path | None = None,
    keep: Path | None = None,
) -> SmokeReport:
    report = SmokeReport()
    began = time.monotonic()
    work = Path(tempfile.mkdtemp(prefix="xsample-smoke-"))
    try:
        with _engine(work, models_from) as (client, _proc):
            _checks(client, report, work, gpu, models_from is not None)
    except Exception as exc:  # the report must show where it stopped
        report.add("smoke.aborted", "fail", f"{type(exc).__name__}: {exc}")
        log = work / "engine.log"
        if log.exists():
            tail = log.read_text("utf-8", errors="replace")[-2000:]
            report.add("engine.log", "info", tail)
    finally:
        report.seconds = time.monotonic() - began
        if keep is not None:
            shutil.copytree(work, keep, dirs_exist_ok=True)
        shutil.rmtree(work, ignore_errors=True)
    return report


def _checks(client: _Client, report: SmokeReport, work: Path, gpu: GpuMode, models: bool) -> None:
    status, _, body = client.request("GET", "/api/health", auth=False)
    report.add(
        "api.health", "pass" if status == 200 else "fail", f"HTTP {status}", json.loads(body)
    )

    status, _, _ = client.request("GET", "/api/system", auth=False)
    report.add(
        "security.no_token", "pass" if status == 401 else "fail", f"HTTP {status} (want 401)"
    )
    status, _, _ = client.request(
        "GET", "/api/system", auth=False, headers={"Authorization": "Bearer wrong-token-0000000000"}
    )
    report.add(
        "security.wrong_token", "pass" if status == 401 else "fail", f"HTTP {status} (want 401)"
    )
    status, _, _ = client.request("GET", "/api/system", headers={"Host": "evil.example"})
    report.add(
        "security.foreign_host", "pass" if status in (400, 403, 421) else "fail", f"HTTP {status}"
    )
    status, _, _ = client.request("GET", "/api/system", headers={"Origin": "https://evil.example"})
    report.add(
        "security.foreign_origin", "pass" if status in (400, 403) else "fail", f"HTTP {status}"
    )
    status, headers, _ = client.request("GET", "/", auth=False)
    if status == 200:
        csp = headers.get("content-security-policy", "")
        report.add("ui.csp", "pass" if "default-src" in csp else "fail", csp[:120] or "missing")
    else:
        report.add("ui.csp", "skip", f"UI not served (HTTP {status}); run `npm run build` in ui/")

    deadline = time.monotonic() + 180
    system: dict[str, Any] = {}
    while time.monotonic() < deadline:
        system = client.json("GET", "/api/system")
        if system["detection"]["state"] in ("ready", "failed"):
            break
        time.sleep(0.5)
    det = system.get("detection", {}).get("state")
    report.add("backends.detection", "pass" if det == "ready" else "fail", str(det))
    report.add(
        "hardware.gpus", "info", ", ".join(g["name"] for g in system.get("gpus", [])) or "none"
    )
    backends = {b["id"]: b for b in system.get("backends", [])}
    report.add(
        "backends.states", "info", ", ".join(f"{k}: {v['state']}" for k, v in backends.items())
    )

    _probe(client, report, "cpu", required=True)
    dml = backends.get("directml", {}).get("state") == "available"
    if gpu == "off":
        report.add("probe.directml", "skip", "GPU checks disabled (--gpu off)")
    elif dml:
        _probe(client, report, "directml", required=True)
    else:
        report.add(
            "probe.directml",
            "fail" if gpu == "require" else "skip",
            "DirectML not available on this machine",
        )

    client.json("POST", "/api/projects", {"name": "Smoke test ä", "sample_rate": 48000})
    wav = work / "smoke tone ä.wav"
    _test_signal(wav)
    flac = work / "smoke tone ä.flac"
    subprocess.run(
        [find_tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", str(wav), str(flac)],
        check=True,
    )
    from urllib.parse import quote

    status, _, body = client.request(
        "POST", f"/api/project/import?filename={quote(flac.name)}", flac.read_bytes(), timeout=60
    )
    if status != 202:
        report.add("audio.import", "fail", f"HTTP {status}: {body[:200]!r}")
        return
    job = client.wait_job(json.loads(body)["id"], 120)
    project = client.json("GET", "/api/project")
    ok = job["state"] == "succeeded" and len(project["sources"]) == 1
    report.add(
        "audio.import",
        "pass" if ok else "fail",
        job["state"] + (f": {job['error']}" if job["error"] else ""),
    )
    if not ok:
        return
    source = project["sources"][0]["id"]

    client.json("POST", f"/api/project/sources/{source}/analysis", {"force": False})
    deadline = time.monotonic() + 300
    view: dict[str, Any] = {}
    while time.monotonic() < deadline:
        view = client.json("GET", f"/api/project/sources/{source}/analysis")
        if view["status"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    result = view.get("result")
    if view.get("status") != "ready" or result is None:
        report.add("analysis.run", "fail", f"{view.get('status')}: {view.get('error')}")
        return
    report.add("analysis.run", "pass", f"analyzer {view['analyzer_version']}")
    bpm = float(result["rhythm"]["bpm"])
    good = abs(bpm - TONE_BPM) / TONE_BPM < 0.04 or abs(bpm - TONE_BPM / 2) / (TONE_BPM / 2) < 0.04
    report.add(
        "analysis.tempo", "pass" if good else "fail", f"{bpm:.1f} BPM (signal {TONE_BPM:.0f})", bpm
    )
    tracker = result.get("beat_tracker") or {}
    chords = result.get("chord_recognizer") or {}
    report.add(
        "analysis.recognizers",
        "info",
        f"beats: {tracker.get('method')} on {tracker.get('backend')}; "
        f"chords: {chords.get('method')}; tags: "
        + (
            "unavailable"
            if (result.get("instruments") or {}).get("status") == "unavailable"
            else "model"
        ),
    )
    if not models:
        report.add(
            "analysis.cpu_dsp_fallback",
            "pass" if tracker.get("method") == "dsp" else "fail",
            "no models installed: DSP analyzers must run",
        )

    # A user correction and an edit, saved: the kept project then has corrections and history
    # (used by the migration acceptance test to check a restored project end to end).
    corrected = client.json(
        "PUT",
        f"/api/project/sources/{source}/analysis/corrections",
        {"key": {"tonic": 9, "mode": "minor"}},
    )
    key = ((corrected.get("effective") or {}).get("key") or {}).get("label", "")
    track = client.json("GET", "/api/project")["tracks"][0]["id"]
    client.json("PATCH", f"/api/project/tracks/{track}", {"name": "Smoke track"})
    client.json("POST", "/api/project/save")
    report.add(
        "project.edits",
        "pass" if key == "A minor" else "fail",
        f"effective key after correction: {key!r} (want 'A minor')",
    )

    export = {"kind": "selection", "start": 0, "end": 48000 * 5, "name": "smoke export"}
    status, _, body = client.request("POST", "/api/project/exports", {**export, "format": "wav"})
    if status != 202:
        report.add("audio.export", "fail", f"HTTP {status}: {body[:200]!r}")
        return
    job = client.wait_job(json.loads(body)["id"], 120)
    exports = client.json("GET", "/api/project")["exports"]
    if job["state"] != "succeeded" or not exports:
        report.add("audio.export", "fail", f"{job['state']}: {job['error']}")
        return
    from urllib.parse import quote as q

    status, _, data = client.request("GET", f"/api/project/exports/{q(exports[-1]['filename'])}")
    out = work / "export.wav"
    out.write_bytes(data)
    probe = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "json",
         str(out)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    try:
        duration = float(json.loads(probe.stdout)["format"]["duration"])
    except (ValueError, KeyError):
        duration = 0.0
    report.add(
        "audio.export",
        "pass" if status == 200 and abs(duration - 5.0) < 0.01 else "fail",
        f"HTTP {status}, ffprobe duration {duration:.3f} s (want 5.000)",
        duration,
    )
    client.request("POST", "/api/project/close")


def _probe(client: _Client, report: SmokeReport, backend: str, required: bool) -> None:
    job = client.json("POST", "/api/probes", {"backend": backend, "force": True})
    finished = client.wait_job(job["id"], 300)
    records = [r for r in client.json("GET", "/api/probes") if r["backend"] == backend]
    status = records[-1]["status"] if records else "missing"
    passed = finished["state"] == "succeeded" and status == "pass"
    detail = f"job {finished['state']}, probe {status}"
    if records and records[-1].get("device"):
        detail += f" on {records[-1]['device']}"
    if records and records[-1].get("detail"):
        detail += f" ({records[-1]['detail']})"
    report.add(f"probe.{backend}", "pass" if passed else ("fail" if required else "info"), detail)
