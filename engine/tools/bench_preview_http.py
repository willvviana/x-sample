"""Measure preview latency over HTTP: what the page waits for when Play is pressed.

Starts a real engine on a free loopback port with a temporary data directory, imports N float32
stereo files through the API (one track each), and times `GET /api/project/render` from request
to the last byte: the first request after the import (cold) and repeats (warm). It covers the
engine's mix, the 16-bit encode and the loopback transfer. The browser's audio decode is not
included. Not a pass/fail test; results go to the report file, never to Git.

    uv run python tools/bench_preview_http.py --report test-reports/preview_http_latency.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

RATE = 44100
TOKEN = "bench-token-not-secret-0123456789abcdef"  # noqa: S105  (local, temporary engine)
CASES = ((2, 60), (8, 60), (16, 60), (2, 120), (8, 120), (16, 120))
REPEATS = 3


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_file(path: Path, seconds: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    with sf.SoundFile(path, "w", RATE, 2, subtype="FLOAT") as out:
        for _ in range(seconds):
            out.write((rng.standard_normal((RATE, 2)) * 0.03).astype(np.float32))
    return path


def wait_job(client: httpx.Client, job_id: str) -> None:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in {"succeeded", "failed", "cancelled"}:
            if job["state"] != "succeeded":
                raise RuntimeError(f"import failed: {job}")
            return
        time.sleep(0.1)
    raise TimeoutError("import did not finish")


def run_case(client: httpx.Client, folder: Path, tracks: int, seconds: int) -> dict[str, object]:
    client.post("/api/project/close")
    r = client.post(
        "/api/projects", json={"name": f"bench {tracks}x{seconds}", "sample_rate": RATE}
    )
    r.raise_for_status()
    for n in range(tracks):
        wav = make_file(folder / f"t{n}.wav", seconds, n)
        r = client.post(
            "/api/project/import", params={"filename": wav.name}, content=wav.read_bytes()
        )
        r.raise_for_status()
        wait_job(client, r.json()["id"])
        wav.unlink()
    deadline = time.monotonic() + 60
    while len(client.get("/api/project").json()["clips"]) < tracks:
        if time.monotonic() > deadline:
            raise TimeoutError("imports were not applied")
        time.sleep(0.1)
    times: list[float] = []
    size = 0
    for _ in range(1 + REPEATS):
        t0 = time.perf_counter()
        r = client.get("/api/project/render", params={"start": 0, "end": seconds * RATE})
        r.raise_for_status()
        size = len(r.content)
        times.append(time.perf_counter() - t0)
    return {
        "tracks": tracks,
        "seconds": seconds,
        "cold_seconds": round(times[0], 3),
        "warm_seconds_best": round(min(times[1:]), 3),
        "warm_seconds_worst": round(max(times[1:]), 3),
        "preview_megabytes": round(size / 1e6, 1),
        "clipped_samples": int(r.headers.get("X-Preview-Clipped-Samples", "0")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report", type=Path, default=Path("test-reports/preview_http_latency.json")
    )
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="xsample-http-bench-"))
    port = free_port()
    env = {**os.environ, "XSAMPLE_TOKEN": TOKEN}
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "xsample.cli",
            "serve",
            "--port",
            str(port),
            "--data-dir",
            str(base / "data"),
            "--projects-dir",
            str(base / "projects"),
            "--log-level",
            "warning",
        ],
        env=env,
    )
    rows: list[dict[str, object]] = []
    try:
        url = f"http://127.0.0.1:{port}"
        headers = {"Authorization": f"Bearer {TOKEN}"}
        with httpx.Client(base_url=url, headers=headers, timeout=120.0) as client:
            deadline = time.monotonic() + 60
            while True:
                try:
                    if client.get("/api/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("the engine did not start")
                time.sleep(0.2)
            (base / "files").mkdir()
            for tracks, seconds in CASES:
                row = run_case(client, base / "files", tracks, seconds)
                rows.append(row)
                print(row, flush=True)
            client.post("/api/project/close")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(base, ignore_errors=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "machine": platform.processor(),
                "python": platform.python_version(),
                "measures": "request to last byte over loopback; browser decode not included",
                "rows": rows,
            },
            indent=2,
        ),
        "utf-8",
    )


if __name__ == "__main__":
    main()
