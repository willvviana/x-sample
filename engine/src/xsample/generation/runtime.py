"""Where the generative runtimes and their pinned model files live, and whether they are usable.

Nothing here is downloaded by the engine. `tools/install_generation.py` builds acestep.cpp from
a pinned commit and fetches the files below; the worker verifies every model file against
`PINNED` (the trust root) before it is used.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ACESTEP_COMMIT = "603e68284c34cebb8485dbb4b8cb2549f9cded56"
ACESTEP_REPO = "https://github.com/ServeurpersoCom/acestep.cpp"
ACESTEP_WEIGHTS = "https://huggingface.co/Serveurperso/ACE-Step-1.5-GGUF"
ACESTEP_LICENSE = "MIT (code and weights, as published on the repositories above)"

TEXT_ENCODER = "Qwen3-Embedding-0.6B-Q8_0.gguf"
LM = "acestep-5Hz-lm-1.7B-Q8_0.gguf"
DIT_TURBO = "acestep-v15-turbo-Q8_0.gguf"
DIT_BASE = "acestep-v15-base-Q8_0.gguf"
VAE = "vae-BF16.gguf"

# file -> (size in bytes, SHA-256); the LFS object ids published by the weights repository.
PINNED: dict[str, tuple[int, str]] = {
    TEXT_ENCODER: (784144960, "972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321"),
    LM: (1975837568, "726f99a82f050b32ebc5c5e36acaa9d7acd06bfe5e579a62b00e0d0d6d0b7ec6"),
    DIT_TURBO: (2549528000, "288f708a61cfc241013a98a62f98ba331f83fe34d0d3559acdd9b0f6a2f7cd6b"),
    DIT_BASE: (2549527936, "10329f321010cedc3571c24b6371d002ce49238f48be47def4a1c76bf27ee150"),
    VAE: (337420928, "0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8"),
}

FLUIDSYNTH_VERSION = "2.6.2"
FLUIDSYNTH_ZIP_SHA256 = "808295345d43c9c428f3fa87d29fbf97a9926f356df95559ff2689f3bd4072d7"
SOUNDFONT = "GeneralUser-GS.sf2"
SOUNDFONT_PINNED = (
    32319396,
    "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe",
)
SOUNDFONT_LICENSE = "GeneralUser GS License v2.0 (free for private and commercial music)"


class RuntimeMissing(Exception):
    """A runtime or model file is not installed, or does not match its pinned checksum."""


@dataclass(frozen=True)
class Paths:
    data_dir: Path

    @property
    def acestep_bin(self) -> Path:
        return self.data_dir / "runtimes" / "acestep.cpp" / "build" / "Release"

    @property
    def acestep_models(self) -> Path:
        return self.data_dir / "models" / "acestep-1.5"

    @property
    def fluidsynth(self) -> Path:
        name = f"fluidsynth-v{FLUIDSYNTH_VERSION}-win10-x64-cpp11"
        return (
            self.data_dir
            / "runtimes"
            / f"fluidsynth-{FLUIDSYNTH_VERSION}"
            / name
            / "bin"
            / "fluidsynth.exe"
        )

    @property
    def soundfont(self) -> Path:
        return self.data_dir / "models" / "generaluser-gs" / SOUNDFONT

    @property
    def timings(self) -> Path:
        return self.data_dir / "generation-timings.json"


def _size_problem(path: Path, size: int) -> str | None:
    try:
        actual = path.stat().st_size
    except OSError:
        return f"{path.name} is not installed"
    return None if actual == size else f"{path.name} has the wrong size"


def acestep_problem(paths: Paths, need_base: bool = False, need_lm: bool = False) -> str | None:
    """Cheap check (presence and size) for the API process; the worker checks the hashes."""
    for exe in ("ace-synth.exe", "ace-lm.exe"):
        if not (paths.acestep_bin / exe).is_file():
            return "The ACE-Step runtime (acestep.cpp) is not installed"
    names = [TEXT_ENCODER, VAE, DIT_TURBO]
    if need_base:
        names.append(DIT_BASE)
    if need_lm:
        names.append(LM)
    for name in names:
        problem = _size_problem(paths.acestep_models / name, PINNED[name][0])
        if problem:
            return f"ACE-Step model file: {problem}"
    return None


def arranger_problem(paths: Paths) -> str | None:
    if not paths.fluidsynth.is_file():
        return "FluidSynth is not installed"
    problem = _size_problem(paths.soundfont, SOUNDFONT_PINNED[0])
    return f"SoundFont: {problem}" if problem else None


def _sha256(path: Path, tick: Callable[[], None]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
            tick()
    return digest.hexdigest()


def verify_file(path: Path, pinned: tuple[int, str], tick: Callable[[], None]) -> None:
    """Check `path` against its pinned size and SHA-256.

    Hashing gigabytes on every job would dominate short generations, so a passed check is
    remembered next to the file, keyed by the file's size and modification time: a file that
    was replaced or edited is hashed again.
    """
    size, sha = pinned
    try:
        stat = path.stat()
    except OSError as exc:
        raise RuntimeMissing(f"{path.name} is not installed") from exc
    if stat.st_size != size:
        raise RuntimeMissing(f"{path.name} has the wrong size")
    stamp = path.with_name(path.name + ".verified.json")
    key = {"sha256": sha, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    try:
        if json.loads(stamp.read_text("utf-8")) == key:
            return
    except (OSError, ValueError):
        pass
    if _sha256(path, tick) != sha:
        raise RuntimeMissing(f"{path.name} does not match its pinned checksum")
    stamp.write_text(json.dumps(key), "utf-8")


def read_timings(paths: Paths) -> dict[str, Any]:
    try:
        data = json.loads(paths.timings.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record_timing(paths: Paths, key: str, audio_seconds: float, wall_seconds: float) -> None:
    """Remember the last measured run of each kind; estimates shown to the user come from it."""
    data = read_timings(paths)
    data[key] = {"audio_seconds": round(audio_seconds, 2), "wall_seconds": round(wall_seconds, 2)}
    # An estimate is a convenience; never fail a finished generation over it.
    with contextlib.suppress(OSError):
        paths.timings.write_text(json.dumps(data, indent=1), "utf-8")


# Measured on the reference machine (Ryzen 7 3700X, RX 5700 XT), 2026-11-15, before any run is
# recorded: (fixed seconds, seconds per second of audio).
DEFAULT_TIMINGS: dict[str, tuple[float, float]] = {
    "turbo:vulkan": (8.0, 0.5),
    "turbo:cpu": (10.0, 2.1),
    "base:vulkan": (15.0, 1.2),
    "base:cpu": (30.0, 12.0),
    "lm:vulkan": (4.0, 0.1),
    "lm:cpu": (8.0, 0.6),
    "arranger:cpu": (2.0, 0.05),
}


def estimate_seconds(paths: Paths, key: str, audio_seconds: float) -> float:
    measured = read_timings(paths).get(key)
    if isinstance(measured, dict) and measured.get("audio_seconds", 0) > 0:
        rate = float(measured["wall_seconds"]) / float(measured["audio_seconds"])
        # Load time does not scale with length; keep part of the measured run as fixed cost.
        fixed = min(float(measured["wall_seconds"]) * 0.3, DEFAULT_TIMINGS.get(key, (5.0, 1.0))[0])
        return round(fixed + rate * 0.8 * audio_seconds, 1)
    fixed, per_second = DEFAULT_TIMINGS.get(key, (10.0, 1.0))
    return round(fixed + per_second * audio_seconds, 1)
