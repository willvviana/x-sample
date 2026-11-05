"""Read-only environment check (`xsample doctor`): tools, hardware, packages, folders, models.

Nothing is installed or changed. GPU facts come from the registry and DXGI (`win_gpu`), not
from an inference runtime: this process never imports onnxruntime, so a DirectML claim still
needs the probe that `xsample smoke` runs in a worker.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Literal

import psutil

Status = Literal["ok", "warn", "fail", "info"]
MIN_FREE_BYTES = 10 * 1024**3
FFMPEG_MIN_MAJOR = 6
REQUIRED_DECODERS = ("mp3", "flac", "vorbis", "aac", "pcm_s16le")
REQUIRED_FILTERS = ("aresample", "sine")


@dataclass
class Check:
    id: str
    status: Status
    detail: str


def _run(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _tool(name: str, version_args: list[str]) -> Check:
    path = shutil.which(name)
    if path is None:
        return Check(f"tool.{name}", "fail", "not found on PATH")
    first = (_run([path, *version_args]).strip().splitlines() or ["unknown version"])[0]
    return Check(f"tool.{name}", "ok", f"{first} ({path})")


def _ffmpeg() -> list[Check]:
    path = shutil.which("ffmpeg")
    if path is None or shutil.which("ffprobe") is None:
        return [Check("ffmpeg", "fail", "ffmpeg and ffprobe must be on PATH")]
    banner = (_run([path, "-hide_banner", "-version"]).splitlines() or [""])[0]
    match = re.search(r"version\D*(\d+)", banner)
    major = int(match.group(1)) if match else 0
    checks = [
        Check(
            "ffmpeg.version",
            "ok" if major >= FFMPEG_MIN_MAJOR else "warn",
            f"{banner or 'unknown'} (tested: 9.0.2 full build; minimum {FFMPEG_MIN_MAJOR})",
        )
    ]
    decoders = _run([path, "-hide_banner", "-decoders"])
    filters = _run([path, "-hide_banner", "-filters"])
    missing = [d for d in REQUIRED_DECODERS if not re.search(rf"\s{d}\s", decoders)]
    missing += [f for f in REQUIRED_FILTERS if not re.search(rf"\s{f}\s", filters)]
    checks.append(
        Check(
            "ffmpeg.features",
            "fail" if missing else "ok",
            "missing: " + ", ".join(missing)
            if missing
            else "required decoders and filters present",
        )
    )
    return checks


def _packages() -> list[Check]:
    checks = []
    try:
        version = metadata.version("onnxruntime-directml")
        checks.append(Check("package.onnxruntime-directml", "ok", version))
    except metadata.PackageNotFoundError:
        checks.append(Check("package.onnxruntime-directml", "fail", "not installed (uv sync)"))
    for clash in ("onnxruntime", "onnxruntime-gpu"):
        try:
            v = metadata.version(clash)
            checks.append(
                Check(f"package.{clash}", "fail", f"{v} installed next to onnxruntime-directml")
            )
        except metadata.PackageNotFoundError:
            pass
    return checks


def _gpus() -> list[Check]:
    if sys.platform != "win32":
        return [Check("gpu", "info", "GPU detection is implemented for Windows only")]
    from xsample.runtime import win_gpu

    checks = []
    try:
        for gpu in win_gpu.registry_gpus():
            vram = f"{gpu.vram_bytes / 1024**3:.1f} GiB" if gpu.vram_bytes else "VRAM unknown"
            checks.append(
                Check("gpu.adapter", "info", f"{gpu.name}, {vram}, driver {gpu.driver_version}")
            )
    except OSError as exc:
        checks.append(Check("gpu.adapter", "warn", f"registry query failed: {exc}"))
    try:
        hw = [a for a in win_gpu.dxgi_adapters() if not a.software]
        checks.append(
            Check("gpu.dxgi", "ok" if hw else "warn", f"{len(hw)} hardware DXGI adapter(s)")
        )
    except OSError as exc:
        checks.append(Check("gpu.dxgi", "warn", f"DXGI query failed: {exc}"))
    expected = os.environ.get("XSAMPLE_EXPECT_GPU")
    names = " | ".join(c.detail for c in checks if c.id == "gpu.adapter")
    if expected:
        found = expected.lower() in names.lower()
        checks.append(
            Check("gpu.expected", "ok" if found else "fail", f"XSAMPLE_EXPECT_GPU={expected!r}")
        )
    else:
        checks.append(
            Check(
                "gpu.expected",
                "info",
                "XSAMPLE_EXPECT_GPU not set; `-m gpu` tests default to 'RX 5700 XT'",
            )
        )
    return checks


def _folder(check_id: str, path: Path) -> list[Check]:
    checks = []
    if not path.exists():
        parent = next((p for p in path.parents if p.exists()), None)
        level: Status = "info" if parent is not None and os.access(parent, os.W_OK) else "fail"
        return [Check(check_id, level, f"{path} does not exist yet (created on first use)")]
    try:
        probe = path / ".xsample-write-test"
        probe.write_bytes(b"ok")
        probe.unlink()
        free = shutil.disk_usage(path).free
        checks.append(
            Check(
                check_id,
                "ok" if free >= MIN_FREE_BYTES else "warn",
                f"{path} writable, {free / 1024**3:.0f} GiB free",
            )
        )
    except OSError as exc:
        return [Check(check_id, "fail", f"{path}: {exc}")]
    onedrive = [os.environ.get(k) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
    resolved = str(path.resolve()).lower()
    if any(o and resolved.startswith(o.lower()) for o in onedrive) or "onedrive" in resolved:
        checks.append(
            Check(
                check_id + ".sync",
                "warn",
                "inside a OneDrive folder: sync can interfere with project locks and atomic "
                "saves; set XSAMPLE_PROJECTS_DIR/XSAMPLE_DATA_DIR to a local folder",
            )
        )
    return checks


def _models(data_dir: Path) -> list[Check]:
    from xsample.runtime.model_manifest import load_manifest, pin_problems, status

    manifest = load_manifest()
    problems = pin_problems(manifest)
    checks = [
        Check(
            "models.manifest",
            "fail" if problems else "ok",
            "; ".join(problems) or f"{len(manifest.models)} models, consistent with the pins",
        )
    ]
    for s in status(manifest, data_dir / "models"):
        level: Status = (
            "ok" if s.status.value == "ok" else ("info" if s.status.value == "missing" else "fail")
        )
        checks.append(Check(f"models.{s.id}", level, s.status.value))
    return checks


def run(data_dir: Path, projects_dir: Path) -> list[Check]:
    mem = psutil.virtual_memory().total
    checks = [
        Check("os", "info", platform.platform()),
        Check(
            "python", "ok" if sys.version_info[:2] == (3, 12) else "fail", sys.version.split()[0]
        ),
        Check("cpu", "info", f"{platform.processor() or 'unknown'}, {psutil.cpu_count()} threads"),
        Check("ram", "ok" if mem >= 15 * 1024**3 else "warn", f"{mem / 1024**3:.1f} GiB"),
        _tool("git", ["--version"]),
        _tool("uv", ["--version"]),
        _tool("node", ["--version"]),
        _tool("npm", ["--version"]),
    ]
    checks += _ffmpeg()
    checks += _packages()
    checks += _gpus()
    checks += _folder("folder.data", data_dir)
    checks += _folder("folder.projects", projects_dir)
    checks += _models(data_dir)
    return checks


def as_dicts(checks: list[Check]) -> list[dict[str, str]]:
    return [asdict(c) for c in checks]
