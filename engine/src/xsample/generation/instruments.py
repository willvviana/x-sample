"""Instrument renderers (Phase 5B, ADR-0033): which engine plays a part, and if it is installed.

A composition part is rendered from MIDI (written by the performance layer or the composer) by
one of these renderers:

- `soundfont` — FluidSynth 2.6.2 + GeneralUser GS (the default and the fallback; always
  available where generation is installed).
- `salamander` — sfizz 1.2.3 (`sfizz_render`) + Salamander Grand Piano V3 (SFZ v2 + ARIA
  remap): 16 velocity layers, sampled hammer releases, string resonance and pedal noise.
  Optional: installed only by `tools/install_instruments.py` from approved archives, never
  required, never downloaded by the engine.

Selection is per instrument (`score["renderers"]`, e.g. {"piano": "salamander"}); when an
optional renderer is missing or fails its checks, the part falls back to `soundfont` and the
take's decisions say so. A project never depends on a renderer to reopen: takes are audio.

Files are verified against pins here (the trust root): sfizz by SHA-256 of each binary,
Salamander by the SHA-256 of a manifest listing every file's size and SHA-256 (made by the
install tool after checking each file against upstream's git blob ids).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SFIZZ_VERSION = "1.2.3"
SFIZZ_SOURCE = "https://github.com/sfztools/sfizz/releases/download/1.2.3/sfizz-1.2.3-win64.zip"
SFIZZ_LICENSE = "BSD-2-Clause (sfizz contributors); bundled libsndfile under LGPL-2.1"
SFIZZ_ZIP_PINNED = (8286178, "7431cbe9b7f2e71a9ff4b12fbbe82c766dbf75b1eedecca627e7506cb06a9fcc")
SFIZZ_PINNED: dict[str, tuple[int, str]] = {
    "sfizz_render.exe": (
        1874432,
        "655a7a0da623bedbe67687b2d9f6fc7d257406733160e1b3bca13a09d6e496fd",
    ),
    "sfizz.dll": (2055168, "aa4bfa4ad9a57cfbb3c832a50be14bfe5aeaf7a36ffcdf0178547abe8719e653"),
}

SALAMANDER_COMMIT = "3382bf9496bba2486f5ab0de55a264d1dfc38404"
SALAMANDER_COMMIT_TREE = SALAMANDER_COMMIT  # the trees API was queried by this commit
SALAMANDER_SOURCE = "https://github.com/sfzinstruments/SalamanderGrandPiano"
SALAMANDER_LICENSE = (
    "CC-BY 3.0 — Salamander Grand Piano V3 by Alexander Holm; SFZ remap by kinwie "
    "(sfzinstruments). Credit the author when the piano is published."
)
SALAMANDER_SFZ = "Salamander Grand Piano V3.sfz"
SALAMANDER_FILES = 668
SALAMANDER_BYTES = 748_451_483
SALAMANDER_MANIFEST_SHA256 = "01481c13012b061f85def916dbeb31d1d6cf52dcd757df1bed8d9dc438524359"
MANIFEST_NAME = "xsample-manifest.tsv"

RENDERERS = ("soundfont", "salamander")
# Which instruments each optional renderer can play.
PLAYS = {"salamander": frozenset({"piano"})}


def manifest_text(rows: list[list[object]]) -> str:
    """path<TAB>size<TAB>sha256 per line, sorted, LF endings: hashed as the pin."""
    return "".join(f"{p}\t{n}\t{h}\n" for p, n, h in sorted(rows, key=lambda r: str(r[0])))


@dataclass(frozen=True)
class InstrumentPaths:
    data_dir: Path

    @property
    def sfizz_dir(self) -> Path:
        return self.data_dir / "models" / f"sfizz-{SFIZZ_VERSION}"

    @property
    def sfizz_render(self) -> Path:
        return self.sfizz_dir / "sfizz_render.exe"

    @property
    def salamander_dir(self) -> Path:
        return self.data_dir / "models" / "salamander-grand-piano-v3"

    @property
    def salamander_sfz(self) -> Path:
        return self.salamander_dir / SALAMANDER_SFZ


def problem(paths: InstrumentPaths, renderer: str) -> str | None:
    """Cheap check (presence and size) for the API process; the worker checks the hashes."""
    if renderer == "soundfont":
        return None
    if renderer != "salamander":
        return f"Unknown instrument renderer '{renderer}'"
    for name, (size, _) in SFIZZ_PINNED.items():
        try:
            if (paths.sfizz_dir / name).stat().st_size != size:
                return f"sfizz: {name} has the wrong size"
        except OSError:
            return "sfizz is not installed"
    manifest = paths.salamander_dir / MANIFEST_NAME
    if not manifest.is_file() or not paths.salamander_sfz.is_file():
        return "Salamander Grand Piano is not installed"
    return None


def available(paths: InstrumentPaths) -> dict[str, bool]:
    return {r: problem(paths, r) is None for r in RENDERERS}


def _sha256(path: Path, tick: Callable[[], None]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
            tick()
    return digest.hexdigest()


def _stamp(path: Path) -> list[int]:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def verify(paths: InstrumentPaths, renderer: str, tick: Callable[[], None]) -> None:
    """Hash-check an optional renderer's files against the pins (raises ValueError).

    Hashing 700 MB on every job would dominate short renders, so a passed check is remembered
    next to the files by each file's size and modification time; any change re-hashes it."""
    if renderer != "salamander":
        return
    for name, (size, digest) in SFIZZ_PINNED.items():
        path = paths.sfizz_dir / name
        if path.stat().st_size != size or _sha256(path, tick) != digest:
            raise ValueError(f"sfizz: {name} does not match its pinned checksum")
    root = paths.salamander_dir
    text = (root / MANIFEST_NAME).read_text("utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != SALAMANDER_MANIFEST_SHA256:
        raise ValueError("Salamander Grand Piano: the file list is not the pinned one")
    cache = root / ".xsample-verified.json"
    seen: dict[str, list[int]] = {}
    with contextlib.suppress(OSError, ValueError):
        seen = json.loads(cache.read_text("utf-8"))
    checked: dict[str, list[int]] = {}
    for line in text.splitlines():
        rel, size_s, digest = line.split("\t")
        path = root / rel
        stamp = _stamp(path)
        if stamp[0] != int(size_s):
            raise ValueError(f"Salamander Grand Piano: {rel} has the wrong size")
        if seen.get(rel) != stamp and _sha256(path, tick) != digest:
            raise ValueError(f"Salamander Grand Piano: {rel} does not match its checksum")
        checked[rel] = stamp
    with contextlib.suppress(OSError):
        cache.write_text(json.dumps(checked), "utf-8")


def choose(slug: str, wanted: dict[str, str], paths: InstrumentPaths) -> tuple[str, str | None]:
    """The renderer for one part and, when the wanted one cannot be used, why."""
    renderer = wanted.get(slug, "soundfont")
    if renderer == "soundfont":
        return "soundfont", None
    if slug not in PLAYS.get(renderer, frozenset()):
        return "soundfont", f"{renderer} has no {slug}"
    why = problem(paths, renderer)
    return (renderer, None) if why is None else ("soundfont", why)
